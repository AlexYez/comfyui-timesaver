# TS Song Creator

The lyrics and the style in one editor, and two ordinary strings on the way out — exactly what song models (**YuE 2**, **ACE-Step**) ask for.

**Section tags by button.** `[verse]`, `[chorus]`, `[bridge]` and the rest go in with a click and always land on their own line, which is how the model knows where a part begins. The list comes from the preset, so a model that reads different tags is a data change, not a code change.

**Word stress.** Double-click a word, place the caret inside it, or point to it, then use **А́**, **Alt+A** or the context menu. The current spelling is highlighted. **Without stress** clears the accent from that word.

**Final style.** The model receives the text in this field. Write your own description or pick a template from the library and edit it. A new style card replaces the previous description and keeps your selected language and voice.

**Style and voice library.** Choose a direction or search all directions by name, instrument or tag. The library collapses after you pick a style or voice. You can also close it with **×**, by clicking the active trigger again, by clicking outside, or by pressing **Esc**.

**Language and voice.** Select the song language beside the direction filter. Use the **Vocal** tab to replace the suggested voice, pick a duet or choir, or select an instrumental performance. The template starts with language, genre and voice and then describes instrumentation, feel and tempo.

**Full screen.** For long lyrics: the same fields across the whole window with the style library beside them. The content moves into the overlay and back, so the selection and the undo history survive opening it.

**YuE2 covers.** Enter the lyrics in the editor. SheetSage2 uses the reference excerpt to build the score. [YuE2-RS-FTW author guidance](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B#best-inference-practices)

Presets are plain JSON in `nodes/text/song_presets/`, one file per model.

**Use when:** any song you hand to YuE or ACE-Step — especially a Russian one, where without stress marks the model sings the words with the wrong syllable stressed.

---

Full node reference: [README](https://github.com/AlexYez/comfyui-timesaver#-node-reference)
