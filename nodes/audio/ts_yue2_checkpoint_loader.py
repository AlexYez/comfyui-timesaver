"""Load single-file YuE2 checkpoints with the depth of both checkpoint towers."""

from __future__ import annotations

import re
from pathlib import Path

from comfy_api.v0_0_2 import IO

EMBEDDED = "Embedded VAE"
CHAIN = "U1 + D256"


def _tower_depth(weights, prefix: str) -> int:
    layer = re.compile(re.escape(prefix) + r"model\.layers\.(\d+)\.")
    indices = {int(match[1]) for key in weights if (match := layer.match(key))}
    if not indices or indices != set(range(len(indices))):
        raise ValueError(f"YuE2 requires contiguous layers in {prefix}")
    return len(indices)


def _load_checkpoint(path: str):
    import comfy.model_detection as detection
    import comfy.model_management as mm
    import comfy.model_patcher as patching
    import comfy.sd as sd
    import comfy.storage
    import comfy.text_encoders.hunyuan_video as text_detection
    import comfy.utils as utils
    import torch
    from comfy.supported_models import YuE2
    from comfy.supported_models_base import ClipTarget
    from comfy.text_encoders import yue2

    weights, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
    prefix = detection.unet_prefix_from_state_dict(weights)
    weights, metadata = utils.convert_old_quants(weights, prefix, metadata=metadata)
    config = detection.model_config_from_unet(weights, prefix, metadata=metadata)
    if not isinstance(config, YuE2):
        raise ValueError("Select an all-in-one YuE2 checkpoint in ComfyUI safetensors format.")
    text_prefix = config.text_encoder_key_prefix[0]
    sound_depth = _tower_depth(weights, prefix)
    score_depth = _tower_depth(weights, text_prefix)
    if sound_depth != score_depth:
        raise ValueError(f"YuE2 sound and score depth must match, got {sound_depth} and {score_depth}.")
    tokenizer_key = "yue2_tokenizer_json"
    if text_prefix + tokenizer_key not in weights and tokenizer_key not in (metadata or {}):
        raise ValueError("The YuE2 checkpoint does not contain its tokenizer.")
    if not any(key.startswith(tuple(config.vae_key_prefix)) for key in weights):
        raise ValueError("The YuE2 checkpoint does not contain its audio VAE.")

    # The sound model consumes the score tower's per-layer K/V cache.
    # Pass depth on both paths without patching ComfyUI's shared detector.
    config.unet_config["config"] = {
        **config.unet_config.get("config", {}),
        "num_hidden_layers": sound_depth,
    }
    quantized = config.quant_config is not None
    load_device = mm.get_torch_device()
    dtype = mm.unet_dtype(
        model_params=utils.calculate_parameters(weights, prefix),
        supported_dtypes=config.supported_inference_dtypes,
        weight_dtype=None if quantized else utils.weight_dtype(weights, prefix),
    )
    cast = mm.unet_manual_cast(None if quantized else dtype, load_device, config.supported_inference_dtypes)
    config.set_inference_dtype(dtype, cast, device=load_device)
    model = config.get_model(weights, prefix, device=torch.device("cpu"))
    patcher = patching.CoreModelPatcher(
        model, load_device=load_device, offload_device=mm.unet_offload_device(),
        fast_disk=comfy.storage.state_dict_fast_disk(weights),
    )
    model.load_model_weights(weights, prefix, assign=patcher.is_dynamic())

    detected_text = text_detection.llama_detect(weights, text_prefix)

    class ScoreTower(yue2.YuE2TEModel):
        def __init__(self, device="cpu", dtype=None, model_options=None):
            dtype = mm.pick_weight_dtype(detected_text.get("dtype_llama"), dtype, device)
            options = dict(model_options or {})
            quantization = detected_text.get("llama_quantization_metadata")
            if quantization is not None:
                options["quantization_metadata"] = quantization
            super().__init__(device=device, dtype=dtype, model_options=options,
                             config={"num_hidden_layers": score_depth})

    vae_weights = utils.state_dict_prefix_replace(
        weights, {key: "" for key in config.vae_key_prefix}, filter_keys=True)
    vae = sd.VAE(sd=config.process_vae_state_dict(vae_weights), metadata=metadata)
    vae.throw_exception_if_invalid()
    clip_weights = config.process_clip_state_dict(weights)
    tokenizer_data = {**clip_weights, **{key: value for key, value in (metadata or {}).items()
                                       if key.endswith("_tokenizer_json")}}
    clip = sd.CLIP(
        ClipTarget(yue2.YuE2Tokenizer, ScoreTower),
        tokenizer_data=tokenizer_data,
        parameters=utils.calculate_parameters(clip_weights),
        state_dict=clip_weights,
    )
    if (model.diffusion_model.config.num_hidden_layers != sound_depth
            or clip.cond_stage_model.config.num_hidden_layers != score_depth):
        raise RuntimeError("ComfyUI did not build both YuE2 towers at the checkpoint depth.")
    return patcher, clip, vae


class TS_YuE2CheckpointLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        import folder_paths

        checkpoints = [
            name for name in folder_paths.get_filename_list("checkpoints")
            if Path(name).suffix.lower() == ".safetensors"
        ]
        checkpoints.sort(key=lambda name: ("yue2" not in name.lower(), name.lower()))
        return IO.Schema(
            node_id="TS_YuE2CheckpointLoader",
            display_name="TS YuE2 Checkpoint Loader",
            category="TS/Audio",
            description="Load a YuE2 checkpoint with its score model, sound model and embedded audio VAE. "
                        "Reads layer counts from the file, including the 38-layer YuE2-RS-FTW-4.6B.",
            inputs=[IO.Combo.Input("ckpt_name", options=checkpoints,
                                   tooltip="Put the ComfyUI BF16 or INT8 ConvRot safetensors in models/checkpoints. "
                                           "Use the all-in-one file with tokenizer and VAE."),
                    IO.Combo.Input("decoder", options=[EMBEDDED, CHAIN], default=EMBEDDED, optional=True,
                                   tooltip="Embedded VAE uses the checkpoint. For U1 + D256 put both Ruach Studio "
                                           "safetensors in models/vae/yue2/. Keep VAE Decode Audio connected. "
                                           "Decoding runs in FP32 at 48 kHz stereo.")],
            outputs=[IO.Model.Output(), IO.Clip.Output(), IO.Vae.Output()],
        )

    @classmethod
    def execute(cls, ckpt_name, decoder=EMBEDDED):
        import folder_paths

        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        if decoder in (None, EMBEDDED):
            return IO.NodeOutput(*_load_checkpoint(path))
        if decoder != CHAIN:
            raise ValueError(f"Unknown YuE2 decoder: {decoder}")
        from ._yue2_decoder import ChainVAE, decoder_paths

        paths = decoder_paths()
        model, clip, embedded = _load_checkpoint(path)
        return IO.NodeOutput(model, clip, ChainVAE(embedded, paths))


NODE_CLASS_MAPPINGS = {"TS_YuE2CheckpointLoader": TS_YuE2CheckpointLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"TS_YuE2CheckpointLoader": "TS YuE2 Checkpoint Loader"}
