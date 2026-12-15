"""Personal style overlay. Keep published files read-only, including during migration."""

import base64
import hashlib
import io
import json
import os
import tempfile
import threading
import uuid
from pathlib import Path

from PIL import Image, ImageOps

LOCK = threading.RLock()
FIELDS = ("name", "name_ru", "category", "category_ru", "description", "description_ru", "prompt", "preview")
FILE = "custom_styles.json"
EMPTY = {"version": 1, "styles": []}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def signature(row):
    return digest(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())[:24]


def atomic(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        except Exception:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def image_path(root, relative):
    if not isinstance(relative, str) or not relative or ":" in relative:
        return None
    try:
        path = (root / relative.replace("\\", "/")).resolve()
        if (
            path.is_relative_to(root.resolve())
            and path.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg", ".avif"}
            and path.is_file()
        ):
            return path
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def thumbnail(root, raw):
    if len(raw) > 16 * 1024**2:
        raise ValueError("Image exceeds 16 MiB")
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > 32_000_000:
            raise ValueError("Image exceeds 32 MP")
        im.thumbnail((768, 768))
        buf = io.BytesIO()
        ImageOps.exif_transpose(im).convert("RGBA").save(buf, "WEBP", quality=92)
    data = buf.getvalue()
    rel = f"img/{digest(data)}.webp"
    if not (root / rel).exists():
        atomic(root / rel, data)
    return rel


def read_custom(root):
    path = root / FILE
    if not path.exists():
        return dict(EMPTY, styles=[]), "new"
    raw = path.read_bytes()
    obj = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(obj, dict) or not isinstance(obj.get("styles"), list):
        raise ValueError("Expected a styles array")
    ids = set()
    for row in obj["styles"]:
        if not isinstance(row, dict) or any(not isinstance(row[k], str) for k in (*FIELDS, "id") if k in row):
            raise ValueError("Expected a style with text fields")
        key = row.get("id", "")
        if not key.strip() or key != key.strip() or key == "None" or key in ids:
            raise ValueError("Missing or duplicate style ID")
        ids.add(key)
    return obj, digest(raw)


def write_custom(root, data, revision):
    if read_custom(root)[1] != revision:
        raise ValueError("Library changed. Refresh first.")
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    atomic(root / FILE, raw)


def merge(base, rows, root, previews=True):
    positions = {s["id"]: i for i, s in enumerate(base) if s["id"]}
    result = list(base)
    for row in rows:
        key = row["id"]
        original = base[positions[key]] if key in positions else None
        item = {**(original or {}), **{k: row[k] for k in FIELDS if k in row}}
        item.update(id=key, custom=True, override=bool(original), original_name=(original or {}).get("name", ""))
        if previews:
            path = image_path(root, row.get("preview"))
            if path:
                item.update(personal_preview=True, stamp=str(path.stat().st_mtime_ns))
            else:
                item["preview"] = (original or {}).get("preview", "")
        if original:
            result[positions[key]] = item
        else:
            result.append(item)
    return result


def lookup(styles, value):
    if not value or value == "None":
        return None
    for field in ("id", "original_name", "name"):
        for item in styles:
            if value == item.get(field):
                return item
    return None


def migrate(source, root, rows):
    """Import only differences from the frozen v4 catalog, never replace personal entries."""
    catalog = json.loads((source / "styles.json").read_text(encoding="utf-8-sig"))
    baseline = json.loads(Path(__file__).with_name("_styles_v4.json").read_text(encoding="utf-8"))
    seen = {s["id"] for s in rows}
    count = 0
    if not isinstance(catalog, dict) or not isinstance(catalog.get("styles"), list):
        raise ValueError("Invalid legacy catalog")
    for row in catalog["styles"]:
        if not isinstance(row, dict):
            raise ValueError("Invalid legacy style")
        key = str(row.get("id") or "").strip() or "legacy-" + signature(row)
        if key in seen or key == "None":
            continue
        old, icon = baseline.get(key, (None, None))
        image = image_path(source, row.get("preview"))
        if image and image.stat().st_size > 16 * 1024**2:
            raise ValueError(f"Preview exceeds 16 MiB: {key}")
        raw = image.read_bytes() if image else None
        changed_icon = raw and digest(raw)[:24] != icon
        if signature(row) == old and not changed_icon:
            continue
        item = {k: str(row[k]) for k in FIELDS if k in row and k != "preview"}
        item["id"] = key
        if raw and changed_icon:
            # Preserve the original pixels and encoding during legacy migration.
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            rel = f"img/legacy-{digest(raw)}{image.suffix.lower()}"
            if not (root / rel).exists():
                atomic(root / rel, raw)
            item["preview"] = rel
        rows.append(item)
        seen.add(key)
        count += 1
    return count


def library(base, root, source, previews=True):
    with LOCK:
        (root / "img").mkdir(parents=True, exist_ok=True)
        data, rev = read_custom(root)
        if rev == "new":
            # Never mistake a future release for manual edits to v4.
            if source.is_file() and json.loads(source.read_text(encoding="utf-8-sig")).get("version") == 4:
                migrate(source.parent, root, data["styles"])
            write_custom(root, data, rev)
            data, rev = read_custom(root)
        return {"styles": merge(base, data["styles"], root, previews), "revision": rev}


def change(base, root, payload):
    with LOCK:
        data, rev = read_custom(root)
        if rev != payload.get("revision") or rev == "new":
            raise ValueError("Library changed. Refresh first.")
        rows = data["styles"]
        key = payload.get("id", "")
        previous = next((s for s in rows if s["id"] == key), None)
        original = next((s for s in base if s["id"] == key), None)
        action = payload.get("action")
        result = {}
        if action == "import":
            result["count"] = migrate(root / "legacy", root, rows)
        elif action == "remove" and previous:
            rows.remove(previous)
            result["selected"] = key if original else ""
        elif action == "save":
            fields = payload.get("fields")
            if not isinstance(fields, dict) or (key and not previous and not original):
                raise ValueError("Invalid style")
            item = dict(previous or {})
            item["id"] = key or "custom-" + uuid.uuid4().hex
            for field in FIELDS[:-1]:
                value = fields.get(field, "")
                if not isinstance(value, str) or len(value) > 32768:
                    raise ValueError("Invalid text field")
                item[field] = value.strip()
            if not item["name"] or not item["prompt"].rstrip(", "):
                raise ValueError("Name and prompt required")
            item["prompt"] = item["prompt"].rstrip(", ") + ", "
            if payload.get("image"):
                item["preview"] = thumbnail(root, base64.b64decode(payload["image"], validate=True))
            if previous:
                rows[rows.index(previous)] = item
            else:
                rows.append(item)
            result["selected"] = item["id"]
        else:
            raise ValueError("Invalid action")
        write_custom(root, data, rev)
        return result
