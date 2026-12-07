# TS Remove Background

Удаляет фон на изображениях и последовательностях кадров. Возвращает изображение с прозрачным или цветным фоном, маску переднего плана и её RGB-превью.

Выберите `BiRefNet V2 DIS5K` в поле `model`. Нужна версия ComfyUI со штатной поддержкой BiRefNet V2. При первом запуске нода скачает `birefnet_v2_dis5k_bf16.safetensors` в `models/background_removal`. Туда же можно положить файл вручную. Ранее выбранные модели BiRefNet по-прежнему используют `models/BiRefNet`. [Веса Comfy-Org](https://huggingface.co/Comfy-Org/BiRefNet-v2) · [Поддержка V2 в ядре](https://github.com/Comfy-Org/ComfyUI/pull/18240)

V2 обрабатывает кадры по одному. Рабочий размер по умолчанию — 1024 × 1024, готовая маска имеет размер исходного кадра. Для V2 доступны BF16 на поддерживаемом устройстве и FP32. Размытие, сдвиг границы, инверсия и сглаживание маски по времени применяются после сегментации.

---

Полный справочник нод: [README](https://github.com/AlexYez/comfyui-timesaver/blob/master/README.ru.md)
