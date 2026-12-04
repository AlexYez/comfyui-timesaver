"""TS Compare — шторка «до и после» для картинок и для видео.

Принимает две стороны, `IMAGE` каждая: одиночный кадр или пачку. Что делать
дальше, решает содержимое, и решения тут два разных, потому что материал разный.

**Пара одиночных кадров — две PNG.** Сравнивают обычно детали: резкость,
артефакты, кожу после ретуши. Прогнать такое через H.264 значило бы уничтожить
ровно то, на что человек смотрит.

**Хотя бы одна пачка — ОДИН файл, где A лежит над B.** Не два файла и не два
плеера, и это не экономия ради экономии:

* два `<video>` расходятся на кадр-два на быстром движении, и сравнение начинает
  тихо врать — отказ, которого не видно;
* браузер декодирует видео ТОЙ ЖЕ картой, на которой считает ComfyUI, и второй
  декодер бьёт туда же, куда била жалоба, ради которой в 12.5.0 появился сторож
  воспроизведения.

Сложенные в один кадр стороны рассинхронизироваться не могут физически, и
декодер работает один. Цена — обе стороны приводятся к одному размеру, но
сравнению это и так необходимо: иначе шторка не совпадает сама с собой.

⚠️ Превью видео СЖАТОЕ (H.264, черновое качество, ширина до 1280). Это плеер в
ноде, а не мастер: судить по нему о шуме и градиентах нельзя. Для одиночных
кадров такого ограничения нет — там PNG.
"""

from __future__ import annotations

import logging
import time

from comfy_api.v0_0_2 import IO

from .._shared import raise_if_interrupted
from ..image._alpha import checker_preview
# ⚠️ Зависимость от media НАМЕРЕННАЯ и односторонняя: сборка кадров в файл живёт
# там, второй копии кодировщика в паке быть не должно. Обратной зависимости
# (media -> utils) нет и заводить её нельзя.
from ..video.media._encode import downscale_frames, write_proxy

logger = logging.getLogger("comfyui_timesaver.ts_compare")
LOG_PREFIX = "[TS Compare]"

PREVIEW_UI_KEY = "ts_compare"
#: Ширина превью. Столько же берёт прокси сейвера — плееру в ноде больше незачем.
MAX_WIDTH = 1280


class TS_Compare(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="TS_Compare",
            display_name="TS Compare",
            category="TS/Utils",
            description=(
                "Compare two images or two clips behind a wipe. Stills are kept as PNG; "
                "batches are assembled into a single file with one side above the other, "
                "so the two halves cannot drift apart and only one decoder runs."
            ),
            inputs=[
                IO.Image.Input(
                    "image_a",
                    optional=True,
                    tooltip="Optional original, shown on the left. With B disconnected, previews A alone.",
                ),
                IO.Image.Input(
                    "image_b",
                    optional=True,
                    tooltip=(
                        "Optional result, shown on the right and resized to A for comparison. "
                        "Connect only B for text-to-image or text-to-video."
                    ),
                ),
                IO.Float.Input(
                    "fps",
                    default=24.0, min=1.0, max=240.0, step=0.01,
                    tooltip="Playback rate for the assembled clip. Ignored for a pair of stills.",
                ),
                IO.String.Input(
                    "label_a",
                    default="before",
                    tooltip="Caption on the left half.",
                ),
                IO.String.Input(
                    "label_b",
                    default="after",
                    tooltip="Caption on the right half.",
                ),
            ],
            outputs=[],
            # Выходов нет, но выполниться нода обязана — иначе сравнивать нечего.
            is_output_node=True,
            search_aliases=["compare", "before after", "wipe", "сравнение", "шторка"],
        )

    # ------------------------------------------------------------------ кадры
    @classmethod
    def _frame_uint8(cls, images, index: int):
        """Один кадр IMAGE -> RGB/RGBA uint8, не трогая вход.

        ⚠️ Строго ПО КАДРУ, не всей пачкой. Раньше зажим, умножение и
        округление шли по всему тензору в полном разрешении — три копии
        float32 ДО уменьшения до 1280. На 241 кадре 4K (выход DLSS) это около
        24 ГБ на копию, и память кончалась раньше, чем начиналась сборка.
        Теперь в памяти живёт одна вещественная копия одного кадра.

        Арифметика та же, что была у пачки (float32, clip -> *255 -> rint),
        поэтому результат совпадает бит в бит: это стережёт
        ``tests/test_compare.py::test_streaming_matches_the_old_whole_batch_path``.
        """
        import numpy as np

        # ⚠️ .float(): кадр bfloat16 numpy не понимает вовсе, а float16 считал
        # бы округление в половинной точности. У float32 это та же память.
        frame = images[index].detach().to("cpu").float().numpy()[..., :4]
        if frame.shape[-1] == 1:
            frame = np.repeat(frame, 3, axis=-1)  # gray: PIL has no H×W×1 mode
        # Первая операция создаёт новый массив, дальше — на месте: вход
        # делит память с `frame` и трогать его нельзя.
        buffer = np.clip(frame, 0.0, 1.0)
        buffer *= 255.0
        np.rint(buffer, out=buffer)
        return np.ascontiguousarray(buffer.astype(np.uint8))

    @classmethod
    def _side_frame(cls, images, index: int, width: int, height: int):
        """Кадр стороны, готовый к шторке: в байтах и уже в размере превью."""
        return cls._resize(cls._frame_uint8(images, index), width, height)

    @classmethod
    def _resize(cls, frame, width: int, height: int):
        """Привести кадр к чужому размеру. Растяжением, не вписыванием.

        ⚠️ Именно растяжением: стороны сравнения — это один и тот же кадр в двух
        обработках, а не два разных снимка. Поля по краям сдвинули бы картинку
        относительно второй половины, и шторка перестала бы совпадать.
        """
        import numpy as np
        from PIL import Image

        if frame.shape[1] == width and frame.shape[0] == height:
            return frame
        resized = Image.fromarray(frame).resize((width, height), Image.LANCZOS)
        return np.ascontiguousarray(np.asarray(resized))

    @staticmethod
    def _held_index(index: int, length: int) -> int:
        """Номер кадра стороны при общей длине: короткая держит последний кадр."""
        return min(index, max(0, length - 1))

    # ---------------------------------------------------------------- выдача
    @classmethod
    def _temp_target(cls, suffix: str):
        import folder_paths

        from pathlib import Path

        base = Path(folder_paths.get_temp_directory())
        base.mkdir(parents=True, exist_ok=True)
        stamp = f"{time.time_ns():020d}"
        return base / f"ts_compare_{stamp}{suffix}"

    @classmethod
    def _progress(cls, total: int):
        """Полоса ComfyUI на время сборки.

        ⚠️ Нода выходная и считает внутри прогона, поэтому штатная полоса здесь
        работает — в отличие от кнопки загрузчика, где её вообще нет к чему
        прицепить. Сборка сотни кадров занимает секунды, и без полосы нода
        выглядит зависшей.

        Кадры готовятся по одному внутри цикла записи, поэтому шаг полосы —
        это подготовка кадра (байты + уменьшение) вместе с его кодированием, а
        не одно кодирование, как было, пока пачка переводилась в байты заранее.
        """
        try:
            import comfy.utils  # noqa: PLC0415

            bar = comfy.utils.ProgressBar(max(1, int(total)))
        except Exception:                   # noqa: BLE001 - нет сервера, нет полосы
            return None

        def report(written: int) -> None:
            try:
                bar.update_absolute(int(written), max(1, int(total)))
            except Exception:               # noqa: BLE001 - интерфейс не роняет сборку
                pass

        return report

    @classmethod
    def _save_png(cls, frame, suffix: str) -> str:
        from PIL import Image

        target = cls._temp_target(f"_{suffix}.png")
        Image.fromarray(frame).save(target, format="PNG", compress_level=4)
        return target.name

    @classmethod
    def execute(
        cls,
        image_a=None,
        image_b=None,
        fps: float = 24.0,
        label_a: str = "before",
        label_b: str = "after",
    ) -> IO.NodeOutput:
        import numpy as np

        sides = {key: value for key, value in (("a", image_a), ("b", image_b)) if value is not None}
        if not sides:
            return IO.NodeOutput(ui={PREVIEW_UI_KEY: [{"mode": "empty"}]})
        for key, value in sides.items():
            if value.ndim != 4 or int(value.shape[0]) < 1:
                raise ValueError(f"{LOG_PREFIX} 'image_{key}' must be a batch shaped [B,H,W,C].")

        # ⚠️ Размер берём из формы тензора, а кадры готовим по одному прямо по
        # ходу записи (см. _frame_uint8): пачка целиком в памяти не
        # разворачивается ни в байты, ни во float.
        first = next(iter(sides.values()))
        height, width = map(int, first.shape[1:3])
        count = max(int(images.shape[0]) for images in sides.values())

        # Ширина превью: уменьшаем ДО складывания, иначе в файл уедет двойная
        # высота полного разрешения.
        scale = min(1.0, MAX_WIDTH / float(width))
        view_w = max(2, int(round(width * scale)) - (int(round(width * scale)) % 2))
        view_h = max(2, int(round(height * scale)) - (int(round(height * scale)) % 2))

        still = count == 1
        payload = {
            "mode": "image" if still else "video",
            "label_a": str(label_a or "before"),
            "label_b": str(label_b or "after"),
            "width": view_w,
            "height": view_h,
            "type": "temp",
            "subfolder": "",
        }

        if len(sides) == 1:
            payload["single_side"] = next(iter(sides))

        if still:
            # ⚠️ PNG, а не кадр видео: сравнивают детали, а H.264 уничтожил бы
            # ровно то, на что человек смотрит.
            report = cls._progress(len(sides))
            for step, (key, images) in enumerate(sides.items(), start=1):
                raise_if_interrupted()
                payload[f"filename_{key}"] = cls._save_png(cls._side_frame(images, 0, view_w, view_h), key)
                if report is not None:
                    report(step)
            # ⚠️ «x», а не «×»: в cp1251 знака умножения нет, и на русской
            # Windows с выводом не в консоль эта строка роняла поток очереди
            # ComfyUI целиком (замерено 28.09.2026, tests/test_log_encoding.py).
            logger.info("%s %d still(s) %dx%d.", LOG_PREFIX, len(sides), view_w, view_h)
        else:
            if len(sides) == 2 and image_a.shape[0] != image_b.shape[0]:
                logger.info(
                    "%s sides are %d and %d frames; the shorter holds its last frame.",
                    LOG_PREFIX, image_a.shape[0], image_b.shape[0],
                )
            # ⚠️ Полоса заводится ДО первого кадра: подготовка кадров идёт
            # внутри того же цикла, что и запись, и полоса покрывает обе.
            report = cls._progress(count)
            if report is not None:
                report(0)

            def side(images, length, held):
                """Кадр стороны по общему номеру; придержанный не готовится заново.

                ``held`` — ячейка ``[номер, кадр]``: когда короткая сторона
                держит последний кадр, его не переводят в байты и не
                уменьшают по разу на каждый кадр длинной стороны.
                """
                def frame_at(index):
                    wanted = cls._held_index(index, length)
                    if held[0] != wanted:
                        held[0] = wanted
                        held[1] = checker_preview(cls._side_frame(images, wanted, view_w, view_h))
                    return held[1]
                return frame_at

            readers = [side(images, len(images), [None, None]) for images in sides.values()]

            def stacked():
                for index in range(count):
                    # Cancel слышен на каждом кадре: ProgressBar прерывание не
                    # бросает, он только рисует (см. nodes/_shared.py).
                    raise_if_interrupted()
                    frames = [read(index) for read in readers]
                    yield frames[0] if len(frames) == 1 else np.concatenate(frames, axis=0)

            target = cls._temp_target(".mp4")
            write_proxy(
                downscale_frames(stacked(), max_width=view_w),
                path=target,
                fps=float(fps),
                frame_count=count,
                on_frame=report,
            )
            payload["filename"] = target.name
            payload["frames"] = count
            payload["fps"] = float(fps)
            logger.info("%s %d frame(s), %dx%d per side.",
                        LOG_PREFIX, count, view_w, view_h)

        return IO.NodeOutput(ui={PREVIEW_UI_KEY: [payload]})


NODE_CLASS_MAPPINGS = {"TS_Compare": TS_Compare}
NODE_DISPLAY_NAME_MAPPINGS = {"TS_Compare": "TS Compare"}
