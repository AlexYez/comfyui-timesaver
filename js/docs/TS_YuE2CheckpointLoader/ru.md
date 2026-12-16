# TS YuE2 Checkpoint Loader

Загружает модель, энкодер партитуры и встроенный аудио-VAE из одного файла YuE2. Глубина обеих частей определяется по весам. У YuE2-RS-FTW-4.6B загружаются все 38 слоёв каждой части.

Положите ComfyUI-версию BF16 или INT8 ConvRot в `ComfyUI/models/checkpoints/yue2/` и выберите её в ноде. Подключите **CLIP** к **YuE2 Generate ABC** и **YuE2 Generate Music**, **MODEL** к сэмплеру, **VAE** к **VAE Decode Audio**. Для кавера подайте в **YuE2 Generate Music** партитуру из **SheetSage2 Audio to ABC** и выберите в обеих нодах одинаковый режим партитуры. [Файлы модели и инструкция автора](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B).

## Выбор декодера

**Embedded VAE** использует встроенный VAE чекпоинта. Этот режим сохраняется при открытии старых workflow.

**U1 + D256** подключает внешний декодер Ruach Studio. Скачайте из [VAE-RS](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/tree/main/VAE-RS) оба файла и положите в `ComfyUI/models/vae/yue2/`.

- `YuE2-VAE-RS-U1_v1_165K.safetensors`
- `YuE2-VAE-RS-D256_v1_60K.safetensors`

Обновите список моделей. Выход **VAE** подключается к **VAE Decode Audio** или **VAE Decode Audio (Tiled)** в обоих режимах. U1 и D256 работают в FP32, 48 кГц, стерео. Кодирование остаётся встроенным.

У [v2](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B_v2/tree/main/comfyui) имена файлов совпадают с v1. Чтобы сохранить обе версии, поместите новую в `models/checkpoints/yue2/v2/`.
