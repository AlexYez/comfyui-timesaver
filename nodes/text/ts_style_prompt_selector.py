import asyncio
import json
import logging
from pathlib import Path

import folder_paths
from aiohttp import web
from comfy_api.v0_0_2 import IO

from .._shared import make_route_registrars, resolve_prompt_server
from . import _style_library as lib
from . import _style_zip as bundles

logger = logging.getLogger("TimesaverVFX_Pack")
_NO_STYLE_OPTION = "None"
_LOG_PREFIX = "[TS Style Prompt Selector]"


def _warn_route(message: str) -> None:
    logger.warning("%s %s", _LOG_PREFIX, message)


_PROMPT_SERVER = resolve_prompt_server(_warn_route)
_register_get, _register_post = make_route_registrars(_PROMPT_SERVER, _warn_route)


def _find_pack_root():
    # This file lives at ``<pack>/nodes/text/ts_style_prompt_selector.py``, so
    # the pack root is parents[2] — robust regardless of what the clone folder
    # is named (a hardcoded "comfyui-timesaver" scan silently missed a renamed
    # clone, and the old ``.parent`` fallback pointed at nodes/text/, where the
    # styles folder does not exist).
    pack_root = Path(__file__).resolve().parents[2]
    if pack_root.is_dir():
        return pack_root
    # Legacy fallback: scan ComfyUI's registered custom_nodes for the pack.
    try:
        for base in folder_paths.get_folder_paths("custom_nodes"):
            candidate = Path(base) / "comfyui-timesaver"
            if candidate.is_dir():
                return candidate
    except Exception as exc:
        logger.warning("%s Failed to resolve pack root: %s", _LOG_PREFIX, exc)
    return Path(__file__).resolve().parent


def _styles_dir():
    pack_root = _find_pack_root()
    preferred = Path(pack_root) / "nodes" / "styles"
    if preferred.is_dir():
        return preferred
    return Path(pack_root) / "styles"


def _styles_json_path():
    return _styles_dir() / "styles.json"


def _personal():
    # Execution has no HTTP request. Multi-user servers use a separate shared
    # library, never the default profile's private files.
    from comfy.cli_args import args

    profile = "__timesaver" if args.multi_user else "default"
    return Path(folder_paths.get_user_directory()) / profile / "timesaver" / "styles"


def _as_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _load_styles():
    styles_path = _styles_json_path()
    if not styles_path.exists():
        logger.error("%s Styles file not found: %s", _LOG_PREFIX, styles_path)
        return []
    try:
        with styles_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        styles = data.get("styles", [])
        if not isinstance(styles, list):
            logger.error("%s Invalid styles format in %s", _LOG_PREFIX, styles_path)
            return []

        normalized = []
        for style in styles:
            if not isinstance(style, dict):
                continue

            item = {
                "id": _as_text(style.get("id")).strip(),
                "name": _as_text(style.get("name")).strip(),
                # Russian name and the category pair drive the frontend's
                # locale-aware labels and the category filter.
                "name_ru": _as_text(style.get("name_ru")).strip(),
                "category": _as_text(style.get("category")).strip(),
                "category_ru": _as_text(style.get("category_ru")).strip(),
                "prompt": _as_text(style.get("prompt")),
                # Descriptions follow the same convention as the name/category
                # pair: the bare key is English, the `_ru` suffix is Russian.
                "description": _as_text(style.get("description")),
                "description_ru": _as_text(style.get("description_ru")),
                "preview": _as_text(style.get("preview")).strip(),
            }
            if not item["id"] and not item["name"]:
                continue
            normalized.append(item)
        return normalized
    except Exception as exc:
        logger.error("%s Failed to load styles: %s", _LOG_PREFIX, exc)
        return []


def _catalog(previews=True):
    base = _load_styles()
    try:
        return lib.library(base, _personal(), _styles_json_path(), previews)
    except Exception as exc:
        logger.error("%s Cannot read personal styles: %s", _LOG_PREFIX, exc)
        return {"styles": base, "error": True}


@_register_get("/ts_styles")
async def ts_styles_list(request):
    return web.json_response(await asyncio.to_thread(_catalog), headers={"Cache-Control": "no-store"})


@_register_get("/ts_styles/preview")
async def ts_styles_preview(request):
    root = _personal() if request.query.get("custom") == "1" else _styles_dir()
    path = lib.image_path(root, request.query.get("path"))
    if not path:
        return web.Response(status=404)
    return web.FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})


@_register_post("/ts_styles/custom")
async def ts_styles_change(request):
    try:
        if request.content_type != "application/json" or (request.content_length or 0) > 24 * 1024**2:
            raise ValueError("Invalid request")
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Invalid request")
        result = await asyncio.to_thread(lambda: lib.change(_load_styles(), _personal(), payload))
        return web.json_response(result)
    except Exception as exc:
        logger.warning("%s Save failed: %s", _LOG_PREFIX, exc)
        return web.json_response(
            {"error": str(exc) if isinstance(exc, ValueError) else "Cannot read or write style files"}, status=400
        )


@_register_post("/ts_styles/zip")
async def ts_styles_zip(request):
    try:
        mode = request.query.get("mode")
        revision = request.query.get("revision")
        if mode == "export":
            key = request.query.get("id")
            raw = await asyncio.to_thread(
                lambda: bundles.export_zip(_catalog(), _personal(), _styles_dir(), key, revision)
            )
            return web.Response(
                body=raw,
                content_type="application/zip",
                headers={
                    "Content-Disposition": 'attachment; filename="timesaver-styles.zip"',
                    "Cache-Control": "no-store",
                },
            )
        if request.content_type != "application/zip" or not 0 < (request.content_length or 0) <= bundles.MAX_BYTES:
            raise ValueError("Expected ZIP up to 128 MiB")
        raw = await request.read()
        result = await asyncio.to_thread(lambda: bundles.import_zip(_load_styles(), _personal(), raw, revision, mode))
        return web.json_response(result)
    except Exception as exc:
        logger.warning("%s ZIP failed: %s", _LOG_PREFIX, exc)
        return web.json_response(
            {"error": str(exc) if isinstance(exc, ValueError) else "Invalid or unreadable ZIP"}, status=400
        )


class TS_StylePromptSelector(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="TS_StylePromptSelector",
            display_name="TS Style Prompt Selector",
            category="TS/Text",
            essentials_category="Text",
            description="Pick an art style from the built-in and personal libraries and output its prompt modifier.",
            inputs=[
                IO.String.Input(
                    "style_id",
                    default="",
                    tooltip="Id or name of the style to load. The prompt text itself comes from the combined library.",
                ),
            ],
            outputs=[
                IO.String.Output(
                    display_name="prompt",
                    tooltip="Prompt text of the selected style, or a blank space when no style is chosen.",
                )
            ],
        )

    @classmethod
    def validate_inputs(cls, style_id):
        if style_id is None:
            return True
        if isinstance(style_id, str):
            return True
        return "style_id must be STRING."

    @classmethod
    def fingerprint_inputs(cls, style_id):
        value = _as_text(style_id).strip()
        match = lib.lookup(_catalog(False)["styles"], value)
        return (value, match.get("prompt") if match else None)

    @classmethod
    def execute(cls, style_id) -> IO.NodeOutput:
        selected_id = _as_text(style_id).strip()
        if not selected_id or selected_id == _NO_STYLE_OPTION:
            return IO.NodeOutput(" ")

        found = lib.lookup(_catalog(False)["styles"], selected_id)
        prompt = (found or {}).get("prompt", "")

        if not found:
            logger.warning("%s Style not found: %s", _LOG_PREFIX, selected_id)
        elif not prompt:
            # The style exists but carries no prompt text — a library problem,
            # not a missing selection. Saying "not found" sent people looking
            # for a broken workflow instead of a broken entry.
            logger.warning("%s Style '%s' has an empty prompt.", _LOG_PREFIX, selected_id)
        return IO.NodeOutput(prompt or "")


NODE_CLASS_MAPPINGS = {
    "TS_StylePromptSelector": TS_StylePromptSelector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TS_StylePromptSelector": "TS Style Prompt Selector",
}
