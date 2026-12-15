# TS Style Prompt Selector

Visual style picker: a library of **157 styles** with thumbnail previews, grouped into 15 categories that run from cave painting and Byzantine mosaic through the twentieth-century avant-garde and film noir to pixel art and vaporwave. Pick one — get the matching `STRING`.

Each entry is a **pure style modifier** — medium, technique, palette and texture, with no subject of its own — and ends with a comma and a space. That is deliberate: the output is meant to be **prepended** to your own prompt (a `Concatenate` node with this node in `string_a` and your prompt in `string_b`), so the two halves read as one sentence:

```text
style   ukiyo-e woodblock print style, bold black keyblock outlines, visible paper grain,
yours   portrait of an old fisherman
result  ukiyo-e woodblock print style, bold black keyblock outlines, visible paper grain, portrait of an old fisherman
```

Names, categories and descriptions are bilingual and follow the ComfyUI interface language (English / Russian).

**Use when:** stylising a generation without rewriting the same "in the style of …" phrase, or browsing for a look you cannot name yet.

## My styles

Open the fullscreen library. Click **＋ Add** or select a card and click **Edit**. Drop a local image onto a card and save to change its preview. Stars and the **My styles** filter identify personal entries. The editor appends a comma and space to the modifier.

Editing a built-in creates a personal override with the same ID across workflows. **Restore built-in** removes that override. New styles have stable IDs and can be renamed. Press **↻** after manual file edits.

The default location is `ComfyUI/user/default/timesaver/styles/`. When moving workflows, copy `custom_styles.json` and `img/` as well. With `--multi-user`, the server shares one library under `__timesaver/timesaver/styles/` in the user directory.

**If you edited the old catalog**, back up `nodes/styles/` outside the pack before updating. First access migrates surviving changes to the v4 catalog. To import a backup, place `styles.json` and `img/` in a `legacy/` subfolder next to `custom_styles.json` and click **Import → From legacy folder**. Existing personal IDs are skipped. Overwritten files require a backup.

## ZIP transfer

Choose **Export** and select the current style or **All my styles**. Send the ZIP alongside your workflow to include prompts, translations, categories and referenced previews.

Choose **Import** and select a ZIP or drop it on the library. Review matching IDs and confirm. Matches are skipped by default. Choose **Replace in personal library** to restore overrides of built-in styles. **Keep both** creates copies with new IDs. Your choice applies to all matches. Maximum 128 MiB per archive and 4096 styles.

---

Full node reference: [README](https://github.com/AlexYez/comfyui-timesaver#-node-reference)
