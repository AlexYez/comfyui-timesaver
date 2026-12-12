# TS Video Saver

Use `video/%width%x%height%/clip` in **filename_prefix** to group results by the first output frame’s dimensions. Concurrent saves receive distinct numbers. Audio follows the actual frame count. For unsupported channel layouts, extra channels contribute equally to the left and right mix.

Use **ProRes / MOV → 4444** or **4444 XQ** for transparent video. **EXR** sequences also retain alpha. MP4 and ProRes 422 profiles write opaque video.

Writes frames to a video file and plays the result in the node. Format and quality are named in words — **MP4 / H.264** with draft…lossless, **MP4 / H.265** — about half the size at the same quality, with an optional 10-bit — or **MOV / ProRes** with the usual Proxy…4444 XQ profiles — not in encoder flags. Audio is muxed **in the same pass, into the same file**: no temporary WAV, no second ffmpeg run, no `-audio` duplicate on disk.

**Encoding shows its progress on the node**, the way sampling does: a long clip takes minutes, and a silent node during that time looks stuck.

**Encoding runs on the ComfyUI server** and continues while the browser is unfocused or another workflow is open. When you return to the workflow, the node restores its completed result from that tab's execution state: the player, filename and download link update without another run.

The player remembers the volume and mute settings. For H.264 it opens the saved MP4 directly. For H.265, ProRes and EXR, `preview = auto` shows a temporary H.264 copy up to 1280 pixels wide. Fine detail can look different in this copy. For video files, Download retrieves the original. If your browser can play your H.265 file, select `preview = off` before saving to play the original MP4 in the node.

**An EXR sequence** is the fourth format: one scene-linear float32 (or 16-bit half) file per frame, in its own folder, written from the `hdr_image` socket without touching the range. That socket exists because the ordinary `images` input is clamped to 0..1 long before the saver sees it. There is no compression option — this encoder does not offer one. The sequence carries no audio; a small H.264 proxy is written in the same pass so the node still has something to play.

**A video input works two ways.** A clip backed by a file streams from disk, so re-saving an hour-long take never builds a tensor. A video assembled in memory — what Create Video and similar nodes produce — is read from its components instead. Either way its **own sound track comes along**: connect the audio input only when you want to replace it, because a connected input always wins.

**Playback never competes with a run.** Video in the node is decoded by the same graphics card ComfyUI computes on, so every media node here pauses itself the moment a run starts — and again when the node scrolls off screen or the tab goes to the background. Nothing resumes on its own; that call is yours. The saved clip plays once rather than looping forever, and the repeat button is where it always was.

**Use when:** you want the finished clip on disk, in a format an editor will actually accept — or the HDR master as frames a compositor will accept.

---

Full node reference: [README](https://github.com/AlexYez/comfyui-timesaver#-node-reference)
