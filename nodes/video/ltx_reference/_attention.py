"""LTX AV video-token prefixing, adapted from ChrisColeTech's ltx_reference.py.

Upstream: https://github.com/ChrisColeTech/ComfyUI-GGUF-Loader/blob/109a281b1a49570cb708f8543efea6383baba40a/nodes/ltx_reference.py
Licensed under Apache-2.0. See LICENSE in this directory.
This adaptation uses ComfyUI model patches and per-forward arguments, and
extends only the video stream's timestep embeddings.
"""

from __future__ import annotations

from copy import copy
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F

REFERENCE = "ts_ltx_video_reference"
PREFIX = "ts_ltx_video_reference_prefix"


class Reference(NamedTuple):
    latent: torch.Tensor
    position_mode: str
    zero_ref_timesteps: bool


class Prefix(NamedTuple):
    length: int
    target_length: int


def _process_input(original, diffusion, x, keyframe_idxs, denoise_mask, **kwargs):
    tokens, coords, additional = original(x, keyframe_idxs, denoise_mask, **kwargs)
    reference = kwargs.get(REFERENCE)
    if reference is None:
        return tokens, coords, additional

    from comfy.ldm.lightricks.symmetric_patchifier import latent_to_pixel_coords

    video = tokens[0]
    latent = reference.latent.to(video)
    height, width = additional["orig_shape"][-2:]
    if latent.shape[-2:] != (height, width):
        # Context windows can present a smaller spatial grid than target_latent.
        frames = latent[0].movedim(1, 0)
        frames = F.interpolate(frames, (height, width), mode="bilinear", align_corners=False)
        latent = frames.movedim(0, 1).unsqueeze(0).contiguous()
    raw, positions = diffusion.patchifier.patchify(latent)
    positions = latent_to_pixel_coords(
        positions, diffusion.vae_scale_factors, causal_fix=diffusion.causal_temporal_positioning,
    )
    if reference.position_mode == "prefix_continuous":
        positions = positions.clone()
        positions[:, 0] -= positions[:, 0, :, 1].amax()
    projected = diffusion.patchify_proj(raw).expand(video.shape[0], -1, -1)
    positions = positions.expand(video.shape[0], -1, -1, -1)
    additional[PREFIX] = Prefix(projected.shape[1], video.shape[1])
    return [torch.cat((projected, video), dim=1), tokens[1]], [
        torch.cat((positions.to(coords[0]), coords[0]), dim=2), coords[1],
    ], additional


def _extend_rows(rows, count, zero):
    leading = rows[:, :1].expand(-1, count, -1)
    return torch.cat((torch.zeros_like(leading) if zero else leading, rows), dim=1)


def _resize_embedding(embedding, prefix, *, trim=False, zero=False):
    from comfy.ldm.lightricks.av_model import CompressedTimestep

    expected = prefix.target_length + prefix.length if trim else prefix.target_length
    if isinstance(embedding, CompressedTimestep):
        patches = embedding.patches_per_frame
        if embedding.num_frames * patches != expected:
            if embedding.num_frames == 1 and patches == 1 and not zero:
                return embedding
            raise ValueError("[TS LTX Reference] Video timestep does not match the token grid.")
        count, extra = divmod(prefix.length, patches)
        if extra:
            raise ValueError("[TS LTX Reference] Reference does not cover a whole spatial grid.")
        result = copy(embedding)
        result.data = (
            embedding.data[:, count:].contiguous()
            if trim else _extend_rows(embedding.data, count, zero)
        )
        result.num_frames = result.data.shape[1]
        return result
    if isinstance(embedding, torch.Tensor) and embedding.ndim == 3:
        if embedding.shape[1] == expected:
            return embedding[:, prefix.length:] if trim else _extend_rows(embedding, prefix.length, zero)
        if embedding.shape[1] == 1 and not zero:
            return embedding
    raise ValueError("[TS LTX Reference] Unsupported video timestep layout.")


def _prepare_timestep(original, _diffusion, timestep, batch_size, hidden_dtype, **kwargs):
    modulation, embeddings, prompt = original(timestep, batch_size, hidden_dtype, **kwargs)
    prefix = kwargs.get(PREFIX)
    if prefix is None:
        return modulation, embeddings, prompt

    zero = kwargs[REFERENCE].zero_ref_timesteps
    video, audio, cross, video_prompt, audio_prompt = modulation
    if cross:
        # Cross-attention slots 1 and 2 are on the video grid. Audio lengths
        # can coincidentally match the video length, so don't infer by shape.
        cross = [
            cross[0],
            _resize_embedding(cross[1], prefix, zero=zero),
            _resize_embedding(cross[2], prefix, zero=zero),
            cross[3],
        ]
    return [
        _resize_embedding(video, prefix, zero=zero), audio, cross, video_prompt, audio_prompt,
    ], [_resize_embedding(embeddings[0], prefix, zero=zero), embeddings[1]], prompt


def _process_output(original, _diffusion, x, embedded_timestep, keyframe_idxs, **kwargs):
    prefix = kwargs.get(PREFIX)
    if prefix is not None:
        # Trim before native output scatters video tokens through grid_mask.
        x = [x[0][:, prefix.length:], x[1]]
        embedded_timestep = [
            _resize_embedding(embedded_timestep[0], prefix, trim=True), embedded_timestep[1],
        ]
    return original(x, embedded_timestep, keyframe_idxs, **kwargs)


def with_reference(model, reference):
    """Attach method patches, tensors and options to one ModelPatcher clone."""
    patcher = model.clone()
    options = patcher.model_options.setdefault("transformer_options", {})
    if reference is None:
        options.pop(REFERENCE, None)
        return patcher

    options[REFERENCE] = reference
    diffusion = patcher.get_model_object("diffusion_model")
    for name, implementation in (
        ("_process_input", _process_input),
        ("_prepare_timestep", _prepare_timestep),
        ("_process_output", _process_output),
    ):
        path = f"diffusion_model.{name}"
        original = patcher.get_model_object(path)
        if isinstance(original, partial) and original.func is implementation:
            original = original.args[0]
        patcher.add_object_patch(path, partial(implementation, original, diffusion))
    return patcher
