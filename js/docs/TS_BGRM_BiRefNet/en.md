# TS Remove Background

Removes the background from images or frame sequences. Outputs an image with a transparent or solid background, a foreground mask, and an RGB mask preview.

Select `BiRefNet V2 DIS5K` in the `model` menu. This option requires a ComfyUI core with native BiRefNet V2 support. On first run, the node downloads `birefnet_v2_dis5k_bf16.safetensors` to `models/background_removal`. You can also place the file there manually. Existing BiRefNet variants continue to use `models/BiRefNet`. [Comfy-Org weights](https://huggingface.co/Comfy-Org/BiRefNet-v2) · [Native V2 support](https://github.com/Comfy-Org/ComfyUI/pull/18240)

V2 processes one frame at a time at 1024 × 1024 by default and returns masks at the source frame size. It uses BF16 on supported devices or FP32. Blur, boundary offset, inversion, and temporal smoothing are applied to the segmentation mask.

---

Full node reference: [README](https://github.com/AlexYez/comfyui-timesaver#-node-reference)
