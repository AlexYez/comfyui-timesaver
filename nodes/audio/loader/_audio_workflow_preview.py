"""Waveform PNGs with ComfyUI's standard workflow metadata."""

import json
import re

import torch.nn.functional as F
from PIL import Image, ImageDraw, PngImagePlugin


_DEFAULT_COLOR = "#52b8e8"
_WIDTH, _HEIGHT = 1280, 320
_MARGIN = 32
_BARS = 304


def _waveform_color(workflow, node_id):
    if not isinstance(workflow, dict) or node_id is None:
        return _DEFAULT_COLOR
    subgraphs = (workflow.get("definitions") or {}).get("subgraphs") or []
    definitions = {str(graph["id"]): graph for graph in subgraphs
                   if isinstance(graph, dict) and "id" in graph}
    graph = workflow
    path = str(node_id).split(":")
    for index, part in enumerate(path):
        node = next((node for node in (graph.get("nodes") or [])
                     if isinstance(node, dict) and str(node.get("id")) == part), None)
        if node is None:
            return _DEFAULT_COLOR
        if index < len(path) - 1:
            graph = definitions.get(str(node.get("type")), {})
    color = (node.get("properties") or {}).get("waveform_color")
    return color if isinstance(color, str) and re.fullmatch(r"#[\da-fA-F]{6}", color, re.ASCII) else _DEFAULT_COLOR


def preview_settings(hidden, disable_metadata):
    extra = getattr(hidden, "extra_pnginfo", None) or {}
    color = _waveform_color(extra.get("workflow"), getattr(hidden, "unique_id", None))
    if disable_metadata:
        return color, None
    metadata = PngImagePlugin.PngInfo()
    prompt = getattr(hidden, "prompt", None)
    if prompt is not None:
        metadata.add_text("prompt", json.dumps(prompt))
    for key, value in extra.items():
        metadata.add_text(key, json.dumps(value))
    return color, metadata


def save_preview(destination, track, color, metadata):
    # Pool channels independently so out-of-phase stereo still has a waveform.
    count = min(_BARS, track.shape[-1])
    peaks = F.adaptive_max_pool1d(track.abs(), count).amax(dim=0).nan_to_num().clamp(0, 1).tolist()
    image = Image.new("RGB", (_WIDTH, _HEIGHT), "#151b24")
    draw = ImageDraw.Draw(image)
    center = _HEIGHT // 2
    draw.line((_MARGIN, center, _WIDTH - _MARGIN, center), fill="#334253")
    spacing = (_WIDTH - 2 * _MARGIN) / count
    for index, peak in enumerate(peaks):
        if peak == 0:
            continue
        x = _MARGIN + index * spacing
        height = max(1, round(peak * (center - _MARGIN)))
        draw.rectangle((round(x), center - height, round(x + spacing * 0.62), center + height), fill=color)
    image.save(destination, format="PNG", pnginfo=metadata, compress_level=4)
