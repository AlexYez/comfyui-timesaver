# TS LTX Reference Conditioning

Give LTX 2.5 a visual reference throughout sampling. The output is a model with the reference attached. Use your existing LTX video VAE.

Connect the model, video VAE and reference image. Feed `target_latent` from the video or combined audio/video latent entering the pass you want to condition. Wire the `model` output to that pass's guider. Use ordinary first-frame conditioning if the video should open on a specific image.

Start with the reference on the first pass. To guide the upscale pass as well, use a separate instance with the original image, the original model branch, and the upscaled latent. If the opening looks abrupt after upscale, lower `strength` in the upscale pass's `LTXVImgToVideoInplace` and compare the opening and face likeness again. This control sets the first-frame anchor. The `strength` on this node scales the visual reference for the entire pass.

- **strength** scales the encoded reference. Start at **1.0**. Set **0** to disable it.
- **position_mode** places the reference at the opening position (`reference`) or immediately before the clip (`prefix_continuous`).
- **start_frame** and **num_frames** select a window from a frame batch. For a still, leave them at **0** and **1**.
- **zero_ref_timesteps** zeros the reference timestep embeddings. Leave it off for ordinary LTX 2.5 use.

Reference tokens are added and removed inside the model, keeping the sampler's latent length and audio path intact. Use `LTXV Crop Guides` for any separate guides that append frames to the latent.
