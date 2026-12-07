# TS Audio Loader

**Full screen.** The top-right button opens the waveform in the pack's shared fullscreen editor. Drag to select a range, adjust zoom and press Space to listen. Esc or the close button returns the panel to the node, preserving the crop and zoom.

Load Audio and Record are on the left above the waveform. **Fit** shows the entire waveform and keeps your selection. **Reset Crop** selects the entire file. In narrow nodes, Load Audio, Record and Reset Crop appear as icons with tooltips.

The audio loader you'd build yourself if you had time. Loads audio from any media (mp3/wav/mp4/mov/…), shows a real waveform, lets you crop visually by dragging on the waveform, and can even record from the microphone right inside the node. Outputs the `AUDIO` waveform, a whole-second `duration` int and an exact `duration_seconds` float.

Transport buttons, left to right: rewind to the start of the loop (the left edge of the selection, or the file start when nothing is selected), play/pause, loop.

**Batch over a folder of sound.** The `path` socket takes a path on a wire — from TS Batch Source in `Files in folder` mode (`file_types` = `Audio`, or `Videos` to take the sound of clips), one file per job. When connected it wins over the file picked in the node, and the crop is **not applied** — it was set on another file. The node shows that the file comes from the wire.

**Use when:** preparing voiceovers, music beds, or any audio that needs trimming before processing.

**Warning:** `duration` rounds UP to a whole second. That is fine for display, but if a frame count is computed from it the clip ends up almost a second longer than the speech. Where the length matters, take `duration_seconds` — it reports exactly `samples / sample_rate`.

---

Full node reference: [README](https://github.com/AlexYez/comfyui-timesaver#-node-reference)
