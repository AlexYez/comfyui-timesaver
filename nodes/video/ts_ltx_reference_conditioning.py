"""LTX AV reference-image conditioning on a single model branch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_api.v0_0_2 import IO

from .ltx_reference._attention import Reference, with_reference


class TS_LTX_ReferenceConditioning(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="TS_LTX_ReferenceConditioning",
            display_name="TS LTX Reference Conditioning",
            category="TS/Video",
            description=(
                "Use an image as a visual reference throughout LTX 2.5 sampling. "
                "Connect the MODEL output to the guider of the pass you want to condition. "
                "Pair it with first-frame conditioning when the video should start on a particular image."
            ),
            inputs=[
                IO.Model.Input("model"),
                IO.Vae.Input("vae", tooltip="LTX video VAE used to encode the reference."),
                IO.Image.Input("image", tooltip="Reference image, or a batch to take a short frame window from."),
                IO.Latent.Input(
                    "target_latent", optional=True,
                    tooltip="Use the latent entering the sampler, including a joint AV latent, to match its spatial size.",
                ),
                IO.Float.Input(
                    "strength", default=1.0, min=0.0, max=2.0, step=0.05,
                    tooltip="Scale the encoded reference. Zero disables this reference.",
                ),
                IO.Combo.Input(
                    "position_mode", options=["reference", "prefix_continuous"], default="reference",
                    tooltip="Place reference tokens at the start position or immediately before the clip.",
                ),
                IO.Int.Input("start_frame", default=0, min=0, max=240, advanced=True),
                IO.Int.Input("num_frames", default=1, min=1, max=25, advanced=True),
                IO.Boolean.Input(
                    "zero_ref_timesteps", default=False, advanced=True,
                    tooltip="Zero the reference timestep embeddings. Off lets the reference inherit the opening timestep.",
                ),
            ],
            outputs=[IO.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls, model, vae, image, target_latent=None, strength=1.0,
        position_mode="reference", start_frame=0, num_frames=1, zero_ref_timesteps=False,
    ) -> IO.NodeOutput:
        if strength == 0:
            return IO.NodeOutput(with_reference(model, None))

        from comfy.ldm.lightricks.av_model import LTXAVModel

        if not isinstance(model.get_model_object("diffusion_model"), LTXAVModel):
            raise ValueError("[TS LTX Reference] Connect an LTX audio-video model.")
        factors = getattr(vae, "downscale_index_formula", None)
        if not isinstance(factors, (tuple, list)) or len(factors) != 3:
            raise ValueError("[TS LTX Reference] Connect the LTX video VAE, not the audio VAE.")
        if image.ndim != 4 or image.shape[0] == 0 or min(image.shape[1:3]) == 0 or image.shape[-1] < 3:
            raise ValueError("[TS LTX Reference] The reference must contain at least one RGB frame.")

        _, height_factor, width_factor = factors
        start = min(start_frame, image.shape[0] - 1)
        pixels = image[start:start + num_frames, :, :, :3].movedim(-1, 1)
        height, width = pixels.shape[-2:]
        if target_latent is not None:
            sample = target_latent["samples"]
            if getattr(sample, "is_nested", False):
                sample = sample.unbind()[0]
            if sample.ndim != 5:
                raise ValueError("[TS LTX Reference] Target latent must contain 5D LTX video samples.")
            size = (sample.shape[-2] * height_factor, sample.shape[-1] * width_factor)
            if pixels.shape[-2:] != size:
                pixels = F.interpolate(pixels, size, mode="bilinear", align_corners=False, antialias=True)
        else:
            pad = (0, -width % width_factor, 0, -height % height_factor)
            if any(pad):
                pixels = F.pad(pixels, pad, mode="replicate")

        encoded = vae.encode(pixels.movedim(1, -1).contiguous())
        if not isinstance(encoded, torch.Tensor) or encoded.ndim != 5 or encoded.shape[:2] != (1, 128):
            raise ValueError("[TS LTX Reference] Video VAE must return one 128-channel LTX latent.")
        latent = model.model.process_latent_in(encoded)
        reference = Reference(latent * strength, position_mode, zero_ref_timesteps)
        return IO.NodeOutput(with_reference(model, reference))


NODE_CLASS_MAPPINGS = {"TS_LTX_ReferenceConditioning": TS_LTX_ReferenceConditioning}
NODE_DISPLAY_NAME_MAPPINGS = {"TS_LTX_ReferenceConditioning": "TS LTX Reference Conditioning"}
