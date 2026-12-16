"""Ruach Studio YuE2-VAE-RS 256 integration for ComfyUI's audio VAE sockets."""

from pathlib import Path

U1 = "YuE2-VAE-RS-U1_v1_165K.safetensors"
D256 = "YuE2-VAE-RS-D256_v1_60K.safetensors"


def decoder_paths():
    import folder_paths

    files = folder_paths.get_filename_list("vae")
    paths = []
    for name in (U1, D256):
        matches = [item for item in files if Path(item).name.casefold() == name.casefold()]
        if not matches:
            raise FileNotFoundError(f"Missing {name}. Put both U1 and D256 in models/vae/yue2/ and refresh ComfyUI.")
        preferred = [item for item in matches if Path(item).as_posix().casefold() == f"yue2/{name}".casefold()]
        if not preferred and len(matches) > 1:
            raise ValueError(f"Multiple copies of {name}. Put the preferred copy in models/vae/yue2/.")
        paths.append(folder_paths.get_full_path_or_raise("vae", (preferred or matches)[0]))
    return paths


class ChainVAE:
    """Keep the original encoder. The external decoder has no matching encoder."""

    audio_sample_rate = audio_sample_rate_output = 48000
    upscale_ratio = 1920
    latent_channels = 64
    output_channels = 2
    latent_dim = 1

    def __init__(self, embedded, paths):
        import comfy.model_management as mm
        from comfy.model_patcher import ModelPatcher
        from torch import nn

        from ._yue2_rs.yue2_vae_rs256 import load_chain

        self.embedded = embedded
        self.device = mm.vae_device()
        # ModelPatcher owns a writable .device. Chain256 exposes a read-only property.
        container = nn.Module()
        container.chain = load_chain(*paths, device="cpu").eval()
        self.patcher = ModelPatcher(container, load_device=self.device, offload_device=mm.vae_offload_device())

    def __getattr__(self, name):
        return getattr(self.embedded, name)

    def decode(self, samples_in, vae_options=None):
        return self.decode_tiled(samples_in)

    def decode_tiled(self, samples, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
        import comfy.model_management as mm
        import torch

        from ._yue2_rs.yue2_vae_rs import KITCHEN_CORE

        if samples.ndim != 3 or samples.shape[1] != self.latent_channels or min(samples.shape) < 1:
            raise ValueError(f"U1 + D256 expects YuE2 audio [batch, 64, frames], got {tuple(samples.shape)}")
        core = max(1, min(int(tile_x or KITCHEN_CORE), KITCHEN_CORE))
        chain = self.patcher.model.chain
        # The decoder needs at least the receptive field on each side of the core.
        halo = max(chain.d256.body_halo(core), int(overlap or 0) // 2)
        frames = min(samples.shape[-1], core + 2 * halo)
        mm.throw_exception_if_processing_interrupted()
        mm.load_models_gpu([self.patcher], memory_required=frames * 1024**2 * 3, force_full_load=True)
        waveforms = []

        def check_cancel(done, total):
            mm.throw_exception_if_processing_interrupted()

        with torch.inference_mode(), torch.autocast(self.device.type, enabled=False):
            for item in samples.split(1):
                mm.throw_exception_if_processing_interrupted()
                audio = chain.decode_tiled(
                    item,
                    core_frames=core,
                    halo_frames=halo,
                    output_device=mm.intermediate_device(),
                    on_progress=check_cancel,
                )
                if audio.shape != (1, 2, samples.shape[-1] * self.upscale_ratio) or not torch.isfinite(audio).all():
                    raise RuntimeError("YuE2 U1 + D256 returned invalid audio.")
                waveforms.append(audio)
        # ComfyUI's vae_decode_audio moves the last dimension to the channel axis.
        return torch.cat(waveforms, dim=0).movedim(1, -1)
