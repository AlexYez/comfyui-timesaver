"""Маленькая копия исходника для плеера в теле ноды.

Зачем она нужна. Браузер умеет ровно четыре видеокодека — H.264, VP8, VP9, AV1.
ProRes, DNxHD, MPEG-2, HEVC он не декодирует: звук из такого файла играет, а на
месте картинки чёрный прямоугольник. Сами кадры нода при этом читает прекрасно —
ломается только предпросмотр, потому что маршрут ``/view`` отдаёт файл как есть.

⚠️ Копия строится ТОЛЬКО по прямой просьбе человека. Это один полный проход
ffmpeg по всему ролику: на часовом 4K ProRes он идёт минутами, и запускать такое
молча, потому что кто-то выбрал файл, нельзя. Зато уже построенную копию
подхватывают сразу, без кнопки.

Готовая копия лежит рядом с пробами и лентами кадров в ``.cache/ts_video`` и
подметается тем же сроком (``_probe._sweep_cache_once``): ключ — путь вместе с
размером и временем правки, поэтому перезапись исходника тем же именем честно
даёт новую копию.

Такая же копия есть у TS Video Saver (``_encode.write_proxy``), но там на входе
кадры уже в памяти, а здесь — файл на диске, и гонять его через Python незачем:
один вызов ffmpeg дешевле и не держит ролик в памяти.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from ..._ffmpeg import require_ffmpeg
from ._common import LOG_PREFIX, cache_dir, file_identity, safe_log_path

logger = logging.getLogger("comfyui_timesaver.ts_video.proxy")

#: Длинная сторона копии. Предпросмотру больше не нужно, а каждый лишний пиксель
#: — это время полного прохода по ролику.
MAX_LONG_SIDE = 1280

#: Кодеки, которые браузер проигрывает сам. Всё остальное просит копию.
BROWSER_CODECS = frozenset({"h264", "vp8", "vp9", "av1"})

_SUFFIX = ".proxy.mp4"

#: Идёт ли сейчас сборка и насколько далеко зашла: ключ файла -> состояние.
#: Живёт в модуле, а не на классе ноды — V3 запрещает писать в атрибуты класса.
_jobs: dict[str, dict] = {}
_errors: dict[str, str] = {}
_MAX_ERRORS = 64
_PROGRESS_TIMEOUT = 300
_STDERR_LIMIT = 16384


def browser_playable(codec: str | None) -> bool:
    """Проиграет ли браузер этот кодек своими силами."""
    return str(codec or "").lower() in BROWSER_CODECS


def proxy_file(source: str | os.PathLike[str]) -> Path:
    """Куда ляжет копия для этого исходника."""
    return cache_dir() / f"{file_identity(source)}{_SUFFIX}"


def status(source: str | os.PathLike[str]) -> dict:
    """Что сейчас с копией: есть, строится, нет или не получилось."""
    key = file_identity(source)
    target = proxy_file(source)
    job = _jobs.get(key)
    if job is not None and job.get("state") == "building":
        return {"state": "building", "progress": float(job.get("progress", 0.0))}
    if target.is_file() and target.stat().st_size > 0:
        return {"state": "ready", "progress": 1.0}
    if key in _errors:
        return {"state": "failed", "progress": 0.0, "error": _errors[key]}
    return {"state": "absent", "progress": 0.0}


def _command(ffmpeg: str, source: str, target: str) -> list[str]:
    """Один проход: уменьшить длинную сторону, сжать в H.264, звук в AAC.

    ⚠️ Масштаб выражением, а не числами: материал приходит и альбомный, и
    портретный, и «ширина 1280» на вертикальном ролике значит совсем не то же
    самое. Длинная сторона ограничивается и округляется вниз до чётной.
    Короткая пересчитывается пропорционально и приводится к ближайшему чётному.
    """
    long_side = str(MAX_LONG_SIDE)
    wide = f"max(2,2*trunc(min({long_side},iw)/2))"
    tall = f"max(2,2*trunc(min({long_side},ih)/2))"
    scale = (f"scale='if(gte(iw,ih),{wide},max(2,2*round(({tall})*iw/ih/2)))'"
             f":'if(gte(iw,ih),max(2,2*round(({wide})*ih/iw/2)),{tall})'")
    return [
        ffmpeg, "-y", "-nostdin",
        "-i", source,
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", scale,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        # Индекс в начало: иначе браузер ради перемотки тянет весь файл.
        "-movflags", "+faststart",
        "-progress", "pipe:1", "-nostats", "-loglevel", "error",
        # ⚠️ Контейнер НАЗЫВАЕТСЯ ЯВНО: пишем во временный файл с суффиксом
        # `.tmp`, и по расширению ffmpeg мультиплексор не угадывает — отвечает
        # «Invalid argument» и не пишет ничего.
        "-f", "mp4",
        target,
    ]


async def _stderr_tail(stream):
    tail = bytearray()
    while chunk := await stream.read(8192):
        tail.extend(chunk)
        del tail[:-_STDERR_LIMIT]
    return tail.decode("utf-8", "replace").strip()


async def _run(source: str, target: Path, duration: float, job: dict) -> None:
    """Собрать копию, обновляя прогресс по ходу дела."""
    ffmpeg = require_ffmpeg()
    target.parent.mkdir(parents=True, exist_ok=True)
    # ⚠️ Пишем во временный файл и переименовываем: параллельный читатель не
    # должен увидеть половину ролика и решить, что копия готова.
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")

    process = await asyncio.create_subprocess_exec(
        *_command(ffmpeg, source, str(tmp)),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    diagnostics = asyncio.create_task(_stderr_tail(process.stderr))
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _PROGRESS_TIMEOUT
        last_time = None
        while raw := await asyncio.wait_for(process.stdout.readline(), deadline - loop.time()):
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("out_time_us="):
                continue
            try:
                seconds = int(line.split("=", 1)[1]) / 1_000_000.0
            except ValueError:
                continue
            if last_time is None or seconds > last_time:
                last_time = seconds
                deadline = loop.time() + _PROGRESS_TIMEOUT
            if duration > 0:
                job["progress"] = max(0.0, min(0.999, seconds / duration))
        await asyncio.wait_for(process.wait(), _PROGRESS_TIMEOUT)
        details = await diagnostics
        if process.returncode != 0:
            raise RuntimeError(details.splitlines()[-1] if details else
                               f"ffmpeg exited with {process.returncode}")
        os.replace(tmp, target)
        job["progress"] = 1.0
    except asyncio.TimeoutError as error:
        raise RuntimeError("FFmpeg stopped reporting progress.") from error
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            # Drain buffered progress too, otherwise wait() can hang after cancellation.
            await process.stdout.read()
            await process.wait()
        await asyncio.gather(diagnostics, return_exceptions=True)
        try:
            tmp.unlink()
        except OSError:
            pass


async def build(source: str, duration: float) -> dict:
    """Запустить сборку копии, если её ещё нет и она не строится.

    Возвращает текущее состояние — тот же словарь, что и ``status``.
    """
    key = file_identity(source)
    current = status(source)
    if current["state"] in ("ready", "building"):
        return current

    target = proxy_file(source)
    _errors.pop(key, None)
    job: dict = {"state": "building", "progress": 0.0}
    _jobs[key] = job

    async def worker() -> None:
        try:
            await _run(source, target, float(duration), job)
            logger.info("%s preview copy ready for %s", LOG_PREFIX, safe_log_path(source))
        except Exception as error:          # noqa: BLE001 - причина уходит в интерфейс
            _errors[key] = str(error)
            if len(_errors) > _MAX_ERRORS:
                _errors.pop(next(iter(_errors)))
            logger.warning("%s preview copy failed for %s: %s",
                           LOG_PREFIX, safe_log_path(source), error)

    def finished(task):
        if _jobs.get(key) is job:
            _jobs.pop(key)
        job.pop("task", None)

    task = asyncio.create_task(worker())
    job["task"] = task
    task.add_done_callback(finished)
    return {"state": "building", "progress": 0.0}
