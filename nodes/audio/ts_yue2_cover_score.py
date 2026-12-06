"""Prepare full SheetSage2 scores for vocal and instrumental YuE2 covers."""

import re
from types import FunctionType

from comfy_api.v0_0_2 import IO


_VOICE_STYLE = re.compile(
    r"\b(?:vocals?|voices?|sing(?:er|ers|ing)?|humm(?:ing|ed)|choirs?|chants?|duet|"
    r"falsetto|spoken word)\b"
    r"|\b(?:soprano|mezzo|alto|tenor|baritone)\b(?![- ](?:sax|flute|clarinet|horn|clef))",
    re.IGNORECASE,
)


def _instrumental_style(style):
    parts = (part.strip() for part in re.split(r"[,\n]", style))
    music = [part for part in parts if part and part.lower() != "instrumental" and not _VOICE_STYLE.search(part)]
    return ", ".join(["Instrumental", *music, "lead melody played by instruments", "no singing or humming"])


def _move_vocal_to_instruments(score):
    import numpy as np

    vocal = score.voice_arrs["Vocal"]
    instruments = score.voice_arrs["Ins"]
    use_vocal = vocal != 0
    combined = np.where(use_vocal, vocal, instruments)
    previous_source = np.r_[False, use_vocal[:-1]]
    # Odd values mark note onsets in ComfyUI's SheetSage grid.
    # An interrupted instrumental note needs a fresh onset when it resumes.
    switch = (combined != 0) & (use_vocal != previous_source)
    combined[switch] |= 1
    score.voice_arrs = {"Vocal": np.zeros_like(vocal), "Ins": combined}
    return score


def _rebuilt_score(events, duration):
    from comfy.audio_encoders import sheetsage2_abc as abc

    # ComfyUI's builder ends by calling score_to_abc. Intercept that last call
    # in a private namespace so concurrent native transcriptions use their usual
    # renderer. The native beat grid, chord spelling and quantization stay shared.
    build = abc.events_to_abc
    if "score_to_abc" not in build.__code__.co_names:
        raise RuntimeError("The installed SheetSage2 score builder is incompatible with TS YuE2 Cover Score.")
    rebuild = FunctionType(build.__code__, {**build.__globals__, "score_to_abc": lambda score: score},
                           argdefs=build.__defaults__)
    score = rebuild(events, duration, melody_only=False)
    if not isinstance(score, abc.RebuiltAbcScore):
        raise RuntimeError("The installed SheetSage2 did not return a reconstructed score.")
    return score


def _instrumental_scores(encoder, waveform, rate):
    import comfy.audio
    import comfy.model_management as mm
    from comfy.audio_encoders import sheetsage2_abc as abc

    mono = comfy.audio.resample(waveform.float().mean(dim=1), rate, encoder.model_sample_rate)
    mm.load_model_gpu(encoder.patcher)
    scores = []
    for item in mono:
        events = encoder.model.transcribe(item[None].to(encoder.load_device))
        score = _rebuilt_score(events, item.shape[-1] / encoder.model_sample_rate)
        scores.append(abc.score_to_abc(_move_vocal_to_instruments(score)))
    return scores


class TS_YuE2CoverScore(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TS_YuE2CoverScore",
            display_name="TS YuE2 Cover Score",
            category="TS/Audio",
            description="Transcribe a full ABC score with SheetSage2. Optionally play the vocal lead on instruments.",
            inputs=[
                IO.String.Input("style", default="", multiline=True, force_input=True),
                IO.String.Input("lyrics", default="", multiline=True, force_input=True),
                IO.AudioEncoder.Input("audio_encoder", tooltip="SheetSage2 audio encoder."),
                IO.Audio.Input("audio", tooltip="Reference audio or the selected excerpt."),
                IO.Boolean.Input("instrumental", default=False, display_name="Instrumental cover",
                                 tooltip="Move the vocal notes to the instrument voice at the same times. "
                                         "Preserve chords and mute the vocal voice. Clear sung lyrics for this pass."),
            ],
            outputs=[
                IO.String.Output(display_name="style"),
                IO.String.Output(display_name="lyrics"),
                IO.String.Output(display_name="abc", is_output_list=True),
            ],
        )

    @classmethod
    def execute(cls, style, lyrics, audio_encoder, audio, instrumental=False):
        from comfy.audio_encoders.audio_encoders import SheetSage2AudioEncoder

        if not isinstance(audio_encoder, SheetSage2AudioEncoder):
            raise TypeError("Connect the SheetSage2 audio encoder to TS YuE2 Cover Score.")
        waveform, rate = audio["waveform"], int(audio["sample_rate"])
        if waveform.ndim != 3 or min(waveform.shape) == 0 or rate <= 0:
            raise ValueError("Choose a non-empty reference excerpt in TS Audio Loader.")
        if instrumental:
            scores = _instrumental_scores(audio_encoder, waveform, rate)
            return IO.NodeOutput(_instrumental_style(style), "[instrumental]", scores)
        scores = audio_encoder.generate_abc(waveform, rate, melody_only=False)
        return IO.NodeOutput(style, lyrics, scores)


NODE_CLASS_MAPPINGS = {"TS_YuE2CoverScore": TS_YuE2CoverScore}
NODE_DISPLAY_NAME_MAPPINGS = {"TS_YuE2CoverScore": "TS YuE2 Cover Score"}
