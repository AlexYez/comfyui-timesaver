"""Portable style bundles. Archive paths are never used as filesystem destinations."""

import io
import json
import re
import uuid
import zipfile

from PIL import Image

from . import _style_library as lib

MAX_BYTES = 128 * 1024**2
MAX_IMAGE = 16 * 1024**2
MAX_JSON = 8 * 1024**2
MAX_ROWS = 4096
IMAGE_NAME = re.compile(r"img/[a-zA-Z0-9_-]+\.(?:png|webp|jpe?g|avif)", re.I)


def _image_name(raw):
    if len(raw) > MAX_IMAGE:
        raise ValueError("Preview exceeds 16 MiB")
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in {"JPEG", "PNG", "WEBP", "AVIF"} or im.width * im.height > 32_000_000:
            raise ValueError("Invalid preview format or size")
        ext = im.format.lower()
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
    return f"img/{lib.digest(raw)}.{ext}"


def _row(source):
    if not isinstance(source, dict):
        raise ValueError("Invalid style entry")
    row = {k: source[k] for k in ("id", *lib.FIELDS) if k in source}
    if any(not isinstance(v, str) or len(v) > 32768 for v in row.values()):
        raise ValueError("Invalid style field")
    key = row.get("id", "")
    if not key or key.strip() != key or key == "None":
        raise ValueError("Missing or invalid style ID")
    if not row.get("prompt", "").strip():
        raise ValueError(f"Missing prompt for {key[:80]}")
    return row


def export_zip(catalog, root, builtin, key, revision):
    if not revision or catalog.get("revision") != revision:
        raise ValueError("Library changed. Refresh first.")
    styles = [s for s in catalog["styles"] if (s["id"] == key if key else s.get("custom"))]
    if not styles or len(styles) > MAX_ROWS:
        raise ValueError("Select between 1 and 4096 styles")
    output = io.BytesIO()
    rows = []
    written = set()
    total = 0
    with zipfile.ZipFile(output, "w") as archive:
        for style in styles:
            row = _row(style)
            if row.get("preview"):
                path = lib.image_path(root if style.get("personal_preview") else builtin, row["preview"])
                if not path or path.stat().st_size > MAX_IMAGE:
                    raise ValueError(f"Missing or oversized preview: {row['id']}")
                raw = path.read_bytes()
                name = _image_name(raw)
                row["preview"] = name
                if name not in written:
                    total += len(raw)
                    if total > MAX_BYTES:
                        raise ValueError("Archive exceeds 128 MiB")
                    archive.writestr(name, raw)
                    written.add(name)
            rows.append(row)
        manifest = json.dumps({"version": 1, "styles": rows}, ensure_ascii=False, indent=2).encode()
        if len(manifest) > MAX_JSON or total + len(manifest) > MAX_BYTES:
            raise ValueError("Style library too large")
        archive.writestr(lib.FILE, manifest, compress_type=zipfile.ZIP_DEFLATED)
    if output.tell() > MAX_BYTES:
        raise ValueError("Archive exceeds 128 MiB")
    return output.getvalue()


def _read_bundle(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("Archive exceeds 128 MiB")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = set()
        total = 0
        if len(archive.filelist) > MAX_ROWS + 2:
            raise ValueError("Too many files")
        for entry in archive.infolist():
            name = entry.filename
            total += entry.file_size
            if (
                name in names
                or name != entry.orig_filename
                or total > MAX_BYTES
                or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or entry.flag_bits & 1
                or entry.file_size > (MAX_JSON if name == lib.FILE else MAX_IMAGE)
                or (name not in {lib.FILE, "img/"} and not IMAGE_NAME.fullmatch(name))
            ):
                raise ValueError("Invalid ZIP contents")
            names.add(name)
        if lib.FILE not in names:
            raise ValueError("Missing custom_styles.json")
        data = json.loads(archive.read(lib.FILE).decode("utf-8-sig"))
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("styles"), list):
            raise ValueError("Unsupported style library")
        if not 1 <= len(data["styles"]) <= MAX_ROWS:
            raise ValueError("Invalid style count")
        rows, images, mapped, ids = [], {}, {}, set()
        for source in data["styles"]:
            row = _row(source)
            if row["id"] in ids:
                raise ValueError("Duplicate style ID")
            ids.add(row["id"])
            name = row.get("preview")
            if name:
                if name not in names or not IMAGE_NAME.fullmatch(name):
                    raise ValueError("Missing preview")
                if name not in mapped:
                    content = archive.read(name)
                    mapped[name] = _image_name(content)
                    images[mapped[name]] = content
                row["preview"] = mapped[name]
            rows.append(row)
        return rows, images


def import_zip(base, root, raw, revision, mode):
    if mode not in {"inspect", "replace", "skip", "copy"}:
        raise ValueError("Unknown import mode")
    incoming, images = _read_bundle(raw)
    with lib.LOCK:
        data, rev = lib.read_custom(root)
        if not revision or rev != revision or rev == "new":
            raise ValueError("Library changed. Refresh first.")
        rows = data["styles"]
        positions = {row["id"]: i for i, row in enumerate(rows)}
        known = set(positions) | {s["id"] for s in base}
        conflicts = [s.get("name") or s["id"] for s in incoming if s["id"] in known]
        if mode == "inspect":
            return {"total": len(incoming), "conflicts": conflicts}
        used = set()
        count = 0
        for row in incoming:
            key = row["id"]
            if key in known:
                if mode == "skip":
                    continue
                if mode == "copy":
                    key = row["id"] = "custom-" + uuid.uuid4().hex
                    for field in ("name", "name_ru"):
                        if row.get(field):
                            row[field] = row[field][:32764] + " (2)"
            if key in positions:
                rows[positions[key]] = row
            else:
                rows.append(row)
            if row.get("preview"):
                used.add(row["preview"])
            count += 1
        if count:
            for name in used:
                path = root / name
                if not path.exists():
                    lib.atomic(path, images[name])
                elif path.read_bytes() != images[name]:
                    raise ValueError("Local preview differs from its checksum")
            lib.write_custom(root, data, revision)
        return {"count": count, "skipped": len(incoming) - count}
