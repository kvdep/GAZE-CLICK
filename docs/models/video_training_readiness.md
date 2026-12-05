# Готовность видеомоделей для обучения

## Содержание

1. [Что включено](#что-включено)
2. [Значение тиров](#значение-тиров)
3. [Текущая готовность](#текущая-готовность)
4. [Проверка локальных весов](#проверка-локальных-весов)
5. [Первичные источники](#первичные-источники)
6. [Карта файлов](#карта-файлов)

## Что включено

`video_model_registry.csv` читается из выгрузки Google Sheet. В нём 18 строк, где поле `input` содержит «видео». В реестре сохранены точное название, номер строки и описание входа из таблицы. `DV-Gaze` не включён в видеореестр: таблица задаёт два вида одного момента, без временной последовательности.

Для каждой из 18 моделей `video_training_tiers.csv` содержит три строки: Tier 0, Tier 1 и Tier 2. Ноутбук строит отдельную главу для каждого имени из реестра. Доступность тира и место весов указаны по фактической проверке локальных файлов и указанных источников. Публикация кода или checkpoint в интернете не означает, что он скачан, совместим с текущими входами или прошёл прямой forward pass.

## Значение тиров

- **Tier 0** — архитектура со случайными весами.
- **Tier 1** — архитектура с pretrained backbone и задачной головой, обучаемой на выбранной разметке.
- **Tier 2** — авторские веса задачи; PEFT/LoRA добавляется только после проверки совместимости слоя и checkpoint.

Статус «доступен в ноутбуке» ставится только при наличии исполняемого builder и прямого прохода модели. На текущий момент это EyeNet-GRU и ST-Gaze. В остальных строках ноутбук показывает найденную архитектуру/веса и точную причину, по которой этот тир не запускается в общем trainer.

## Текущая готовность

| Группа | Модели | Ограничение для текущего trainer |
| --- | --- | --- |
| Реальный builder Tier 0/1/2 | EyeNet-GRU; ST-Gaze | Их входы, веса, четыре независимых потока, размеры PEFT и forward проверяются notebook-ом. Общее обучение выключено по умолчанию. |
| Видео-направление взгляда, отдельный адаптер нужен | ST-Gaze + SCPT; HDU_CS / EVE_SCPT; Gaze360; EyeTAG; DGAGaze; STAGE; MCGaze; FE-NET; STTDN; Differential Gaze PRECOG | Не использовать общую реализацию, пока не проверены авторская сигнатура, формат меток, checkpoint и соответствующий временной протокол. Для каждой есть отдельные причины в tier CSV. |
| Публикация есть, сенсор или цель отличаются | GazeShift; EMC-Gaze; GLC; ARGaze; EyeNet + GazeRefineNet | GazeShift рассчитан на near-eye IR VR; EMC-Gaze — на landmarks и PoG после калибровки; GLC и ARGaze используют egocentric scene video; GazeRefineNet требует видео экрана и предсказывает PoG. Эти входы/выходы не заменяют RGB-кропы и 3D направление взгляда текущей задачи. |
| Видеострока таблицы, temporal network не подтверждён | OpenFace 3.0 | Официальный интерфейс описывает face crop → gaze yaw/pitch по кадру. Обработка последовательности покадрово возможна, но временная связь между 16 кадрами официальной архитектурой не подтверждена. |

Google Sheet указывает веса для многих моделей. На локальном диске нельзя считать скачанными весами ссылку на репозиторий или поле `weight_location`. В текущем `mvp/models/weights` присутствуют EVE EyeNet и GazeRefineNet, а из временных моделей — ST-Gaze checkpoint. Локальной папки с общими ImageNet backbone-файлами нет; EyeNet Tier 1 загружает ResNet-18 через TorchVision в `mvp/models/weights/backbones`; ST-Gaze Tier 1 использует author-code ResNet-18 и кэш TorchVision в `mvp/models/torch_cache`. Файлы появляются только при выборе соответствующего тира. EMC-Gaze не использует image backbone: его признаки строятся из FaceMesh landmarks.

Исходный код ST-Gaze подключён как git submodule `mvp/third_party/st_gaze` на официальном GitLab. В новом clone его нужно инициализировать командой `git submodule update --init mvp/third_party/st_gaze`. Файлы весов `.pt` и `.pth` исключены проектным `.gitignore` и в закрытый GitHub-репозиторий не добавляются; Tier 2 использует локальные checkpoint-файлы, существующие в этой рабочей копии.

## Проверка локальных весов

Список файлов получен обходом `mvp/models/weights` и `mvp/third_party`. Ноутбук дополнительно печатает точный путь и SHA-256 весов выбранной модели. Для Tier 2 EyeNet-GRU это `mvp/models/weights/eve/eve_eyenet_GRU.pt`; для ST-Gaze — `mvp/third_party/st_gaze/weights/efficientnet_b3/best.pth`. Веса других строк из Google Drive/Hugging Face не скачивались во время проверки этого ноутбука.

## Первичные источники

- [ST-Gaze, WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Personnic_Learning_Spatio-temporal_Feature_Representations_for_Video-based_Gaze_Estimation_WACV_2026_paper.pdf): авторы используют ST-Gaze как backbone для SCPT; это отдельный downstream person-specific adaptation.
- [GazeShift, официальный код](https://github.com/gazeshift3/gazeshift): near-eye IR VR input и VRGaze.
- [DGAGaze, официальный код](https://github.com/bobo5349016-stack/DGAGaze): авторские архитектура и trainer.
- [OpenFace 3.0, официальный README](https://github.com/CMU-MultiComp-Lab/OpenFace-3.0): gaze yaw/pitch выдаются для crop лица.
- [GLC, официальный код](https://github.com/BolinLai/GLC): egocentric gaze target localization и опубликованные EGTEA/Ego4D веса.
- [STAGE, официальный код](https://github.com/jswati31/stage): отдельные temporal model и Gaussian Process personalization steps.
- [EVE_SCPT, официальный код и веса](https://github.com/bjj9/EVE_SCPT): EyeNet и person-specific transform для протокола EVE.
- [EVE, официальный код](https://github.com/swook/EVE): EyeNet и GazeRefineNet.

Эти источники подтверждают опубликованные архитектуры, код и адреса файлов. Они не подтверждают скачивание или загрузку каждой модели в этом проекте.

## Карта файлов

- `docs/models/video_training_readiness.md`, строки 1–10 — заголовок и содержание; строки 12–16 — состав реестра; строки 18–24 — значение тиров; строки 26–38 — готовность моделей и сведения о локальных весах/submodule; строки 39–42 — проверка файлов весов; строки 43–54 — первичные источники и пределы подтверждения; строки 56–65 — карта файлов.
- `docs/models/video_model_registry.csv`, строки 1–19 — 18 video-input моделей с номерами строк Google Sheet, входом, временной схемой и источником.
- `docs/models/video_training_tiers.csv`, строки 1–55 — три тира для каждой из 18 моделей.
- `docs/models/video_training_notebook.md` — карта секций notebook и связанного кода.
- `mvp/notebooks/video_gaze_peft_training.ipynb` — полный визуальный/временной pipeline, входы всех источников, 18 глав моделей и общие кодовые ячейки обучения для подключённых builders.
- `mvp/notebooks/eve_data_audit.ipynb` — синхронизация EVE, просмотр сохранённой случайной отброшенной пары, сведения об исходных видео и геометрии.
- `scripts/audit_video_model_registry.py` — read-only export Google Sheet и запись только локального `video_model_registry.csv`; скрипт останавливается, если в таблице появляется новая video-input модель, отсутствующая в registry.
- `.gitmodules:1–3` и `mvp/third_party/st_gaze` — зафиксированный исходный код ST-Gaze; checkpoint-файлы исключены из git.
