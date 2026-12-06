# TS YuE2 Checkpoint Loader

Loads the model, score encoder and embedded audio VAE from a single YuE2 checkpoint. It reads both layer counts from the file and supports YuE2-RS-FTW-4.6B with all 38 layers in each tower.

Put the author's ComfyUI BF16 or INT8 ConvRot safetensors under `ComfyUI/models/checkpoints/yue2/` and select it. Send **CLIP** to **YuE2 Generate ABC** and **YuE2 Generate Music**, **MODEL** to the sampler and **VAE** to **VAE Decode Audio**. For a cover, send the output of **SheetSage2 Audio to ABC** to **YuE2 Generate Music** with the same score mode. [Model files and instructions](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B).
