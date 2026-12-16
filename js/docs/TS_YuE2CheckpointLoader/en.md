# TS YuE2 Checkpoint Loader

Loads the model, score encoder and embedded audio VAE from a single YuE2 checkpoint. It reads both layer counts from the file and supports YuE2-RS-FTW-4.6B with all 38 layers in each tower.

Put the author's ComfyUI BF16 or INT8 ConvRot safetensors under `ComfyUI/models/checkpoints/yue2/` and select it. Send **CLIP** to **YuE2 Generate ABC** and **YuE2 Generate Music**, **MODEL** to the sampler and **VAE** to **VAE Decode Audio**. For a cover, send the output of **SheetSage2 Audio to ABC** to **YuE2 Generate Music** with the same score mode. [Model files and instructions](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B).

## Decoder selection

**Embedded VAE** uses the checkpoint VAE and remains the default for existing workflows.

**U1 + D256** uses the external Ruach Studio decoder. Download both files from [VAE-RS](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/tree/main/VAE-RS) to `ComfyUI/models/vae/yue2/`.

- `YuE2-VAE-RS-U1_v1_165K.safetensors`
- `YuE2-VAE-RS-D256_v1_60K.safetensors`

Refresh models. Connect **VAE** to **VAE Decode Audio** or **VAE Decode Audio (Tiled)** in either mode. U1 and D256 use FP32 and output 48 kHz stereo. Encoding uses the original checkpoint encoder.

The [v2](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B_v2/tree/main/comfyui) filenames match v1. Keep both versions by placing v2 in `models/checkpoints/yue2/v2/`.
