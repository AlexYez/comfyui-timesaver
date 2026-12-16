"""Ruach Studio YuE2-VAE-RS x3 components used by Chain256.
Timesaver modification: omitted standalone loaders, conversion helpers and CLI.
See ORIGIN.txt for the pinned upstream and license.
"""

import math
from contextlib import contextmanager

import torch
from torch import nn

__version__ = "1.0.0"

SAMPLE_RATE = 48000
HOP = 1920  # audio samples per latent frame
LATENT_DIM = 64
AUDIO_CHANNELS = 2
STRIDES = (6, 5, 4, 4, 2, 2)  # the decoder's six upsampling blocks, in order
WIDTHS = (2048, 1024, 512, 256, 128, 64, 64)
UNIT_DILATIONS = (1, 3, 9)  # each block's residual units, Standard's and the new ones alike

# The only layouts this module accepts. x3: three new units at the latent rate (2048 wide, dilations 1, 3, 9) and three more units in each
# of the six blocks at the block's own width. Anything else (other counts, a hidden width other than the stream's) is refused.
CONFIGS = {
    "standard": {"pre": 0, "pre_mult": 1.0, "pre_dil": [], "extra": [0] * 6, "mult": [1.0] * 6},
    "x3": {"pre": 3, "pre_mult": 1.0, "pre_dil": [1, 3, 9], "extra": [3] * 6, "mult": [1.0] * 6},
}

# The kitchen's tiling (Ruach Studio's lab/trainer/vae.py tiled_decode): 750 frames (30 s) kept per tile, 16 frames of context each side.
KITCHEN_CORE, KITCHEN_HALO = 750, 16


class DecoderError(ValueError):
    """the file is not a decoder this module can run as it was trained"""


# ---------------------------------------------------------------- the network (weight norm folded at load, snake constants precomputed)


class Snake(nn.Module):
    """SnakeBeta with log-scale parameters: x + 1/(exp(beta) + 1e-9) * sin(exp(alpha) * x)^2"""

    def __init__(self, ch):
        super().__init__()
        self.register_buffer("a", torch.ones(1, ch, 1))
        self.register_buffer("inv_b", torch.ones(1, ch, 1))

    def set(self, alpha, beta):
        a = alpha.unsqueeze(0).unsqueeze(-1).exp()
        b = beta.unsqueeze(0).unsqueeze(-1).exp()
        self.a = a
        self.inv_b = 1.0 / (b + 1e-9)

    def forward(self, x):
        return x + self.inv_b * torch.sin(x * self.a).pow(2)


class ResUnit(nn.Module):
    def __init__(self, ch, dilation, hidden):
        super().__init__()
        self.snake1 = Snake(ch)
        self.conv1 = nn.Conv1d(ch, hidden, 7, dilation=dilation, padding=(dilation * 6) // 2)
        self.snake2 = Snake(hidden)
        self.conv2 = nn.Conv1d(hidden, ch, 1)

    def forward(self, x):
        return x + self.conv2(self.snake2(self.conv1(self.snake1(x))))


class Block(nn.Module):
    def __init__(self, cin, cout, stride, extra, mult):
        super().__init__()
        self.snake1 = Snake(cin)
        self.conv_t1 = nn.ConvTranspose1d(
            cin, cout, 2 * stride, stride=stride, padding=math.ceil(stride / 2), output_padding=stride % 2
        )
        units = [ResUnit(cout, d, cout) for d in UNIT_DILATIONS]
        units += [ResUnit(cout, UNIT_DILATIONS[i % 3], int(round(cout * mult))) for i in range(extra)]
        self.units = nn.ModuleList(units)

    def forward(self, x):
        x = self.conv_t1(self.snake1(x))
        for u in self.units:
            x = u(x)
        return x


class YuE2VAERSDecoder(nn.Module):
    """The grown decoder. Build it with load_decoder(); its weights are plain (weight norm already applied) and float32."""

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        c = self.config
        self.conv1 = nn.Conv1d(LATENT_DIM, WIDTHS[0], 7, padding=3)
        pd = c.get("pre_dil") or [1, 3, 9]
        self.pre = nn.ModuleList(
            [
                ResUnit(WIDTHS[0], pd[i % len(pd)], int(round(WIDTHS[0] * c.get("pre_mult", 1.0))))
                for i in range(c["pre"])
            ]
        )
        self.blocks = nn.ModuleList(
            [Block(WIDTHS[i], WIDTHS[i + 1], STRIDES[i], c["extra"][i], c["mult"][i]) for i in range(6)]
        )
        self.snake1 = Snake(WIDTHS[-1])
        self.conv2 = nn.Conv1d(WIDTHS[-1], AUDIO_CHANNELS, 7, padding=3, bias=False)
        self.metadata = {}
        self.requires_grad_(False)
        self.eval()

    # ------------------------------------------------------------ the forward pass

    def forward(self, z):
        x = self.conv1(z)
        for u in self.pre:
            x = u(x)
        for b in self.blocks:
            x = b(x)
        return self.conv2(self.snake1(x))

    # ------------------------------------------------------------ m-a-p's YuE2VAE decode API

    @property
    def decoder_device(self):
        return self.conv1.weight.device

    def _latent(self, latent):
        latent = torch.as_tensor(latent)
        if latent.ndim == 2:
            latent = latent[None]
        if latent.ndim != 3 or latent.shape[1] != LATENT_DIM or latent.shape[0] < 1 or latent.shape[-1] < 1:
            raise ValueError(
                f"expected nonempty latents [B, {LATENT_DIM}, T] (or [{LATENT_DIM}, T]), got {tuple(latent.shape)}"
            )
        if not torch.isfinite(latent).all():
            raise ValueError("the latents contain non-finite values")
        if self.conv1.weight.dtype != torch.float32:
            raise DecoderError("the decoder's weights must stay float32")
        return latent

    @torch.inference_mode()
    def decode(self, latent):
        """the whole latent in one pass: float32 [B, 2, 1920*T], unclipped. Memory grows with T; use decode_tiled for songs."""
        latent = self._latent(latent)
        with exact_f32(self.decoder_device):
            return self(latent.to(device=self.decoder_device, dtype=torch.float32))

    def natural_output_length(self, frames):
        if int(frames) < 1:
            raise ValueError("frames must be positive")
        # 1920*T: the stride-5 block's transposed conv has output_padding 1, as in Ruach Studio's trainer and ComfyUI's Oobleck.
        # m-a-p's modeling_vae.py leaves it out and returns 1920*T - 64: the same audio, its last few milliseconds computed without
        # that one extra sample (the decoders were trained with it).
        return HOP * int(frames)

    def required_halo(self, core_frames=None):
        """latent frames of context each side that make a tiled decode equal to the whole-latent decode"""
        core = KITCHEN_CORE if core_frames is None else int(core_frames)
        lo, hi = 0, core * HOP - 1  # the core's output samples; walk back to the latent frames they depend on
        for op in reversed(list(_ops(self))):
            lo, hi = op(lo, hi)
        return max(0, -lo, hi - core + 1)

    @torch.inference_mode()
    def decode_tiled(
        self,
        latent,
        core_frames=KITCHEN_CORE,
        halo_frames=None,
        output_device="cpu",
        on_progress=None,
        allow_short_halo=False,
    ):
        """Tiles of core_frames decoded with halo_frames of context each side, the cores kept, no crossfade.

        halo_frames None = required_halo(): the result equals decode() up to float rounding. A shorter halo is refused unless
        allow_short_halo=True; core 750 with halo 16 is how Ruach Studio's kitchen decoded every published comparison (see INTEGRATION.md)."""
        latent = self._latent(latent)
        required = self.required_halo()
        halo = required if halo_frames is None else int(halo_frames)
        if halo < required and not allow_short_halo:
            raise ValueError(
                f"halo_frames must be at least {required} for this decoder (or pass allow_short_halo=True)"
            )
        core = int(core_frames)
        if core < 1:
            raise ValueError("core_frames must be a positive integer")
        frames = latent.shape[-1]
        total = self.natural_output_length(frames)
        audio = torch.empty((latent.shape[0], AUDIO_CHANNELS, total), dtype=torch.float32, device=output_device)
        if frames <= core + 2 * halo:  # the kitchen decodes a short latent whole
            audio.copy_(self.decode(latent).to(output_device))
            if on_progress is not None:
                on_progress(1, 1)
            return audio
        tiles = (frames + core - 1) // core
        for i, s in enumerate(range(0, frames, core)):
            e = min(s + core, frames)
            lo, hi = max(0, s - halo), min(frames, e + halo)
            y = self.decode(latent[..., lo:hi])
            a, b = s * HOP, min(e * HOP, total)
            c0 = (s - lo) * HOP
            audio[..., a:b].copy_(y[..., c0 : c0 + b - a].to(output_device))
            del y
            if on_progress is not None:
                on_progress(i + 1, tiles)
        return audio

    def decode_kitchen(self, latent, output_device="cpu"):
        """exactly the kitchen's decode: core 750, halo 16"""
        return self.decode_tiled(latent, KITCHEN_CORE, KITCHEN_HALO, output_device=output_device, allow_short_halo=True)

    def decode_audio(self, latent, chunked=True, **kwargs):
        return self.decode_tiled(latent, **kwargs) if chunked else self.decode(latent)

    # ------------------------------------------------------------ helpers

@contextmanager
def exact_f32(device):
    """TF32 off for the decode (PyTorch lets cuDNN convolutions run in TF32 by default on Ampere and newer), restored after"""
    if torch.device(device).type != "cuda":
        yield
        return
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


# ---------------------------------------------------------------- receptive field (for required_halo), m-a-p's interval rule


def _conv_back(m):
    k, s, p, d = m.kernel_size[0], m.stride[0], m.padding[0], m.dilation[0]
    if isinstance(m, nn.ConvTranspose1d):
        return lambda lo, hi: (-(-(lo + p - d * (k - 1)) // s), (hi + p) // s)
    return lambda lo, hi: (lo * s - p, hi * s - p + d * (k - 1))


def _unit_back(u):
    inner = [_conv_back(u.conv1), _conv_back(u.conv2)]

    def f(lo, hi):
        a, b = lo, hi
        for op in reversed(inner):
            a, b = op(a, b)
        return min(a, lo), max(b, hi)

    return f


def _ops(dec):
    yield _conv_back(dec.conv1)
    for u in dec.pre:
        yield _unit_back(u)
    for b in dec.blocks:
        yield _conv_back(b.conv_t1)
        for u in b.units:
            yield _unit_back(u)
    yield _conv_back(dec.conv2)


# ---------------------------------------------------------------- loading

_LEAF = {
    "weight_g": "g",
    "weight_v": "v",
    "parametrizations.weight.original0": "g",
    "parametrizations.weight.original1": "v",
    "bias": "bias",
    "alpha": "alpha",
    "beta": "beta",
}


def _split(name):
    for leaf, short in _LEAF.items():
        if name.endswith("." + leaf):
            return name[: -len(leaf) - 1], short
    raise DecoderError(f"unexpected tensor {name}")


def _fill(dec, raw, path):
    groups = {}
    for name, t in raw.items():
        mod, leaf = _split(name)
        groups.setdefault(mod, {})[leaf] = t
    modules = dict(dec.named_modules())
    wanted = {n for n, m in modules.items() if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d, Snake))}
    missing, stray = sorted(wanted - set(groups)), sorted(set(groups) - wanted)
    if missing or stray:
        raise DecoderError(
            f"{path}: tensors do not match the layout (missing {missing[:4]}{'…' if len(missing) > 4 else ''}, "
            f"unexpected {stray[:4]}{'…' if len(stray) > 4 else ''})"
        )
    with torch.no_grad():
        for mod, t in groups.items():
            m = modules[mod]
            if isinstance(m, Snake):
                for leaf in ("alpha", "beta"):
                    if leaf not in t or t[leaf].shape != (m.a.shape[1],):
                        raise DecoderError(
                            f"{path}: {mod}.{leaf} has shape {tuple(t[leaf].shape) if leaf in t else None}, "
                            f"expected ({m.a.shape[1]},): a decoder of another width"
                        )
                m.set(t["alpha"], t["beta"])
                continue
            if "g" not in t or "v" not in t:
                raise DecoderError(
                    f"{path}: {mod} lacks its weight-norm pair (weight_g/weight_v or parametrizations original0/original1)"
                )
            if t["v"].shape != m.weight.shape or t["g"].shape != (m.weight.shape[0], 1, 1):
                raise DecoderError(
                    f"{path}: {mod} weight {tuple(t['v'].shape)} / g {tuple(t['g'].shape)}, expected {tuple(m.weight.shape)}: "
                    "a decoder of another width"
                )
            m.weight.copy_(torch._weight_norm(t["v"], t["g"], 0))
            if m.bias is not None:
                if "bias" not in t or t["bias"].shape != m.bias.shape:
                    raise DecoderError(f"{path}: {mod}.bias missing or of another shape")
                m.bias.copy_(t["bias"])
            elif "bias" in t:
                raise DecoderError(f"{path}: {mod} has a bias the layout does not")
