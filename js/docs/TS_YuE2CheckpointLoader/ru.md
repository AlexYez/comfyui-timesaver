# TS YuE2 Checkpoint Loader

Загружает модель, энкодер партитуры и встроенный аудио-VAE из одного файла YuE2. Глубина обеих частей определяется по весам. У YuE2-RS-FTW-4.6B загружаются все 38 слоёв каждой части.

Положите ComfyUI-версию BF16 или INT8 ConvRot в `ComfyUI/models/checkpoints/yue2/` и выберите её в ноде. Подключите **CLIP** к **YuE2 Generate ABC** и **YuE2 Generate Music**, **MODEL** к сэмплеру, **VAE** к **VAE Decode Audio**. Для кавера подайте в **YuE2 Generate Music** партитуру из **SheetSage2 Audio to ABC** и выберите в обеих нодах одинаковый режим партитуры. [Файлы модели и инструкция автора](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B).
