# Карта ноутбука обучения видеомоделей

## Содержание

1. [Что выполняет ноутбук](#что-выполняет-ноутбук)
2. [Требования пользователя](#требования-пользователя)
3. [Ячейки ноутбука](#ячейки-ноутбука)
4. [Подача данных и распределение](#подача-данных-и-распределение)
5. [Модели и веса](#модели-и-веса)
6. [Файлы с реализацией](#файлы-с-реализацией)
7. [Выполненная проверка](#выполненная-проверка)
8. [Карта файлов](#карта-файлов)

## Что выполняет ноутбук

`mvp/notebooks/training/video_gaze_peft_training.ipynb` показывает тренировочный конвейер от архивов и таблиц метаданных до видеокропов, целевых углов, батчей, PEFT (`VideoTemporalAdapter`, `CrossViewFusionAdapter`), forward pass, обучения и экспорта предсказаний. По умолчанию `RUN_TRAINING=False`: notebook строит данные и модель, выполняет forward pass, но меняет веса только при явном включении. Чтобы провести настоящее обучение, нужно установить `RUN_TRAINING=True` и запустить обучающую и validation ячейки.

EVE, SYNTHETIC_OWN video, SYNTHETIC_OWN still, MPIIFaceGaze, ColumbiaGaze, Gaze360 и RT-GENE загружаются своими Dataset/adapters. Фото — это `T=1` и один вид с двумя кропами глаз; видео — `T=32` и четыре кропа (две камеры × два глаза). Они не объединяются в один tensor batch с разным числом потоков. Источник выбирается по отдельной квоте optimizer steps.

## Требования пользователя

В ноутбуке отражены следующие прямые требования:

- «Фото и SYNTHETIC_OWN в этот тренер пока не подключены» — «должны быть».
- «там не только eve должен быть».
- «Я хочу подробно, сколько чего из какого датасета в каком соотношении какие аугментации - всё всё».
- «Я хочу в ноутбуке видеть ВСЕ модели из таблицы которые принимают на вход видео. Для каждой может быть до трёх тиров - обучение с нуля (тир 0), дообучение с backbone (тир 1), дообучение с авторскими весами (тир 2). Выделяй каждую модель главами».
- «у нас на инференсе будет mediapipe», вместе с просьбой измерять скорость и качество кропов.
- «везде тычат T=32 batch_size=64», и требование не навязывать GRU архитектурам с другим временным блоком.
- Итоговая комбинация лаборатории аугментаций должна показывать видео и сохранять тот же preset, который читает trainer.

## Ячейки ноутбука

| Номера ячеек | Содержание |
| --- | --- |
| 0–3 | Вводный раздел, настройки, `T=32`, `stride=16`, эффективный batch, доли источников и субъектные split правила. |
| 4–22 | Матрица из 18 видео-моделей, по одной главе на модель; в каждой перечислены Tier 0, 1 и 2 и конкретное состояние весов/архитектуры. |
| 23 | Соглашение о визуальном направлении, преобразование углов в вектор и ограничения поправки κ. |
| 24–28 | Проверка путей, ZIP EVE, схемы метаданных, колонок и типов. |
| 29–34 | Участники и окна SYNTHETIC_OWN, разница raw EVE webcam и `*_eyes.mp4`, загрузка только EVE через `make_eve_dataset`, свойства видео и HDF5 разметка. |
| 35–38 | Параметры ручного augmentation preset, полные Dataset/DataLoader, количество окон, метки и формы тензоров каждого источника. |
| 39–40 | Проверка `eye center → target ray → screen pixel` по GT-центрам и покадровой позе экрана из MetaHuman camera keys. |
| 41–45 | Бенчмарк MediaPipe, визуализация кадров каждого датасета, отдельная разметка MediaPipe, кропы ДО и ПОСЛЕ перспективной нормализации `W`, а также заполнение, размер, разрешение и видео `StereoRingBuffer`. |
| 46–47 | Видео EVE и SYNTHETIC_OWN до/после текущих аугментаций. |
| 48–50 | Исполняемые builders EyeNet-GRU/ST-Gaze, checkpoint hash, все параметры и LoRA формы; инференс на `T=32`, четыре потока. |
| 51–54 | Опциональный вызов общего mixed-source trainer, оценка validation/test и запись `test_evaluated_window_indices.json`. |
| 55–58 | Дедупликация test-предсказаний по центральному контексту окна, запись `evaluation_complete.json`, программная верификация и опциональная публикация в Google Sheets (`PUBLISH_TO_GOOGLE_SHEETS=False`). |
| 59–62 | Итоговый список файлов запуска, статистика MediaPipe по EVE и отдельная секция Tier 2 full test inference. |

## Подача данных и распределение

Стартовый `SOURCE_MIX` задаёт долю optimizer steps по **6 активным источникам**: EVE — 35%, видео SYNTHETIC_OWN — 35%, статические SYNTHETIC_OWN — 10%, MPIIFaceGaze — 7.5%, RT-GENE — 7.5%, ColumbiaGaze — 5% (`Gaze360` исключён из-за средней дистанции до камеры ~2 м). При `TRAIN_STEPS_PER_EPOCH = 80` это 28, 28, 8, 6, 6 и 4 optimizer steps. Один optimizer step накапливает `GRAD_ACCUMULATION = 16` микробатчей по `MICRO_BATCH_SIZE = 8`: `8 × 16 = 128` последовательностей в эффективном batch.

| Источник | Train | Val | Test | Субъекты (train/val/test) | Статус и разбиение |
| --- | ---: | ---: | ---: | --- | --- |
| EVE | 80 939 (из 1 382 826 пар) | 9 339 (из 159 100 пар) | — | 39 / 5 / 0 | Активен; `T=32`, 4 потока; папки EVE (`train*`/`val*`) |
| SYNTHETIC_OWN video | 5 580 (93 000 шаг-2 пар) | 930 (15 500 шаг-2 пар) | 930 (15 500 шаг-2 пар) | 6 / 1 / 1 | Активен (единственный video test); `T=32, step=2`; `vivian` в train, 7 остальных 5/1/1 (`seed=42`) |
| SYNTHETIC_OWN still | 2 400 | 1 200 (`val_session_holdout`) | — | 1 / 0 (same `vivian`) / 0 | Train активен; `val_session_holdout` исключён из независимого val |
| MPIIFaceGaze | 30 498 | 2 904 | 4 265 | 12 / 1 / 2 | Train+val активны; 80/10/10 по субъектам (`seed=42`) |
| ColumbiaGaze | 4 620 | 525 | 735 | 44 / 5 / 7 | Train+val активны; 80/10/10 по субъектам (`seed=42`) |
| RT-GENE | 85 133 | 11 947 | 17 478 | 12 / 1 / 2 | Train+val активны; 80/10/10 по субъектам (`seed=42`) |
| **Gaze360** | 0 (исключён) | 0 (исключён) | 0 (исключён) | 410 в сыром архиве (`172 259` кадров) | **Исключён**: дистанция ~2 м, недостаточное разрешение глаз |

Числа этой таблицы вычисляются кодом и экспортируются в `full_dataset_summary.csv`, `full_dataset_totals.json`, `eve_split_summary.csv`, `source_tensor_shapes.csv`, `photo_dataset_inventory.csv`, `synthetic_own_video_inventory.csv` и `eve_recording_inventory.csv` в папке `RUN_DIR`.

Модель получает перспективно-нормализованные RGB-кропы `128×128` (`PERSPECTIVE_NORMALIZATION = True` через матрицу `W` виртуальной камеры и поворот углов `R_norm`); MediaPipe head pose — отдельный input EyeNet. ST-Gaze также получает перспективно-нормализованный face crop `128×128`. Маска сохраняется для диагностики видимости глаза.

## Модели и веса

Реестр создаётся чтением Google Sheet и включает 18 строк, где в поле `input` написано «видео». `DV-Gaze` не попадает в реестр: в таблице он получает два вида одного момента, без временного входа. Для каждой включённой модели глава ноутбука показывает три тира; статусы и пути взяты из `docs/models/video_training_tiers.csv`.

Два настоящих model builders подключены и проверяются полным forward: EyeNet-GRU и ST-Gaze. Только их архитектуры реализованы в текущих файлах проекта. Остальные строки — реестр-карточки с конкретным статусом: из них не создаются случайные приближения. Некоторые опубликованные веса работают для другого сенсора или цели: например, GazeShift обучен для near-eye IR VR, EMC-Gaze выводит screen PoG после калибровки, GLC и ARGaze работают с видео сцены от первого лица. Их нельзя использовать как валидные Tier 2 для RGB eye-crop модели с 3D gaze target.

Локально подключены EyeNet-GRU Tier 2 (`mvp/models/weights/eve/eve_eyenet_GRU.pt`) и ST-Gaze Tier 2 (`mvp/third_party/st_gaze/weights/efficientnet_b3/best.pth`). Для Tier 1 EyeNet и ST-Gaze вызывают TorchVision/авторский backbone loader; файлы загружаются по фактическому выбору этого тира. В матрице для прочих моделей отделены локальные файлы от внешних ссылок и от отсутствующих/неприменимых backbone weights.

Аугментации загружаются из `mvp/gaze_pipeline/augmentation_preset.json`. Последняя ячейка `mvp/notebooks/prepare_data/aug/old/video_augmentation_lab.ipynb` показывает итоговое видео и сохраняет именно этот preset. В обучении применяется максимум `2` операции на клип; параметры и enabled/p выводятся до загрузки Dataset. Val/test создаются с `augmentation_configs=None`.

## Файлы с реализацией

| Файл и строки | Что делает код |
| --- | --- |
| `mvp/gaze_pipeline/vision.py:22–85` | Строит квадратный кроп каждого глаза с бровью и возвращает RGB-кроп, маску и долю видимости. |
| `mvp/gaze_pipeline/vision.py:88–111` | Строит квадратный кроп лица. |
| `mvp/gaze_pipeline/vision.py:118–198` | Переводит rotation matrix MediaPipe в углы головы (`head_angles_rad`, `head_rotation_cv`). |
| `mvp/gaze_pipeline/perspective_normalization.py` | Перспективная нормализация виртуальной камеры `W` (`Zhang et al. / EVE`). |
| `mvp/gaze_pipeline/ring_buffer.py` | Кольцевой буфер `StereoRingBuffer(T=32, S=4)` для стереоинференса в реальном времени. |
| `mvp/gaze_pipeline/cross_view_adapter.py` | Конфигурируемый `CrossViewFusionAdapter` (`before_temporal`, `after_temporal`, `after_gru`, `before_and_after_gru`, `mlp`/`attention`). |
| `mvp/gaze_pipeline/video_export.py` | Экспорт кликабельных видео `H.264 / yuv420p` (`+faststart`) для Jupyter/VS Code. |
| `mvp/gaze_pipeline/eve_video_training.py` | Определяет `EyeNet`, `LowRankAdapter`, интеграцию `CrossViewFusionAdapter`, Tier 0/1/2 builder, `EVESequence` и угловую функцию потерь. |
| `mvp/gaze_pipeline/multisource_video_data.py` | Адаптеры `SYNTHETIC_OWN_VIDEO`, `SYNTHETIC_OWN_STILL`, `MPIIFaceGaze`, `ColumbiaGaze`, `RT-GENE`. |
| `mvp/gaze_pipeline/st_gaze_training.py` | Обёртка ST-Gaze, LoRA и Tier 0/1/2 builder. |
| `mvp/gaze_pipeline/train_eve_peft.py` | Смешанный trainer, `build_source_schedule`, оценка и сбор `evaluated_indices`. |
| `mvp/gaze_pipeline/augmentation_selection.py` | Выбор и применение до $N$ аугментаций + пресет. |
| `mvp/gaze_pipeline/geometry.py` | DLT-триангуляция и пересечение луча с экраном в мм/пикселях. |

## Выполненная проверка

Ноутбук выполнен целиком с `RUN_TRAINING=False`; все 84 ячейки завершились без исключений. Он вывел входные и целевые формы, списки участников, полную сводку активного датасета (`full_dataset_summary.csv`, `full_dataset_totals.json`), H.264 видео `StereoRingBuffer` и аугментаций, `1:1` код модулей обучения (раздел 16), SHA-256 checkpoint и выходы forward. Веса не обновлялись.

## Карта файлов

- `docs/models/video_training_notebook.md`, строки 1–122 — структура ноутбука и карта реализации.
- `mvp/notebooks/training/video_gaze_peft_training.ipynb`, 84 ячейки — интерактивный pipeline с сохранёнными outputs, визуализацией MediaPipe/`W`, H.264 видео `StereoRingBuffer` и кодом `1:1` модулей обучения.
- `mvp/notebooks/training/cross_view_fusion_adapter_experiments.ipynb` — эксперименты с расположением и размером `CrossViewFusionAdapter` + код `1:1` `cross_view_adapter.py` и `eve_video_training.py`.
- `mvp/notebooks/inference/realtime_ring_buffer_inference.ipynb` — `1:1` модули инференса и H.264 демо `StereoRingBuffer`.
- `docs/models/video_model_registry.csv`, 18 строк моделей — сверенные строки Google Sheet.
- `docs/models/video_training_tiers.csv`, 54 строк данных — состояния Tier 0/1/2.
- `mvp/TESTS/test_video_training_notebook.py` — сверяет главы/тиры всех моделей, все источники, общий preset и `DATA/eve/eve_data_audit.ipynb`.
- `mvp/TESTS/test_notebook_py_1to1.py` — проверяет `1:1` наличие всех модулей `mvp/gaze_pipeline/*.py` в отсортированных ноутбуках.
