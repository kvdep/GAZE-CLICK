# Видеоэнкодеры и PEFT-адаптеры для Tier 1

## Оглавление

1. [Требование и границы результата](#1-требование-и-границы-результата)
2. [Видеовход](#2-видеовход)
3. [YOLO26 как визуальный энкодер](#3-yolo26-как-визуальный-энкодер)
4. [Структура адаптеров](#4-структура-адаптеров)
5. [Другие backbone-кандидаты](#5-другие-backbone-кандидаты)
6. [Проверка VRAM и скорости](#6-проверка-vram-и-скорости)
7. [Обучение, чекпоинты и метрики](#7-обучение-чекпоинты-и-метрики)
8. [Карта кода](#8-карта-кода)
9. [Источники](#9-источники)

## 1. Требование и границы результата

Порядок, заданный пользователем: «Backbone выбирай сначала yolo26n (26 существует, проверяй), потом yolo26s, потом resnet последний самый крутой который влезает». Дополнительные кандидаты: «ConvNeXt-Tiny, MobileNetV3-Large, ShuffleNetV2 - попробуй эти».

Tier 1 означает: веса визуального энкодера предварительно обучены; проектный видеоадаптер, временной блок и gaze-голова обучаются на метках направления взгляда. Для EyeNet-GRU сейчас подключены все перечисленные кандидаты. Для ST-Gaze Tier 1 используется нативный ResNet-энкодер автора и адаптеры на выходах eye/face-энкодеров. YOLO26 и torchvision-кандидаты ещё не подключены к внутреннему eye/face интерфейсу ST-Gaze.

Измерение формы, времени или VRAM подтверждает только выполнимость прямого/обратного прохода при заданном входе. Оно само по себе не подтверждает точность gaze-модели. Точность определяется отдельным обучением и оценкой на независимом subject split.

## 2. Видеовход

Обучающий и оценочный тензор имеет форму `B×T×S×C×H×W`, где `B=2`, `T=32`, `S=4`, `C=3`, `H=W=128`. `S=4` — левый/правый глаз для левой/правой камеры. Эффективный batch в обучении — `MICRO_BATCH_SIZE × GRAD_ACCUMULATION = 2 × 32 = 64`; одновременно в GPU находятся только два клипа.

Каждый кадр проходит тот же MediaPipe FaceLandmarker и квадратный кроп глаза вместе с бровью. Модель получает кропы; маска и landmarks участвуют в геометрии кропа и контроля видимости, но не подменяют target. Метка остаётся визуальным направлением взгляда `pitch/yaw`, заданным конкретным источником.

Для EyeNet-GRU каждый глаз/вид камеры кодируется отдельно. Пространственный адаптер применяется к признакам кадра; временной адаптер обрабатывает каждую последовательность отдельно и использует левое causal padding. Затем признаки передаются в исходную GRU-голову EyeNet.

## 3. YOLO26 как визуальный энкодер

YOLO26 — детектор с отдельной task head. В gaze-модели используется замороженная YOLO26n или YOLO26s до детекционной головы: pre-head feature maps P3, P4 и P5. Головка Detect не обучается и её выходы bbox/class не используются как gaze-метки. Захват выполняет hook на входе Detect.

При входе `128×128` измеренные каналы feature maps:

| Backbone | P3, stride 8 | P4, stride 16 | P5, stride 32 |
| --- | --- | --- | --- |
| YOLO26n | 64×16×16 | 128×8×8 | 256×4×4 |
| YOLO26s | 128×16×16 | 256×8×8 | 512×4×4 |

На каждой карте стоит отдельный `ConvResidualAdapter2D`; затем adaptive average pooling и отдельная проекция приводят каждую шкалу к 128 признакам. Три проекции конкатенируются и проходят через fusion `Linear(384,128) + LayerNorm`. Так сохраняется информация о трёх масштабах до выдачи одного признака кадра.

Модели YOLO26 и документация установки доступны в [официальной документации Ultralytics](https://docs.ultralytics.com/models/yolo26) и [официальной инструкции установки](https://docs.ultralytics.com/quickstart). Локально используется установленный пакет `ultralytics 8.4.228`; веса лежат в `mvp/models/weights/backbones/yolo26n.pt` и `yolo26s.pt`.

## 4. Структура адаптеров (`adapter_mode="v2"`)

### Пространственный адаптер и `SpatialGridProjection`

Предобученный backbone остаётся **100% замороженным** (`eval()`, `requires_grad=False`). Для сохранения 2D-координат радужки и век вместо одного глобального `AdaptiveAvgPool2d(1)` в `adapter_mode="v2"` применяется:
1. Более широкий `ConvResidualAdapter2D(channels, bottleneck_channels=max(channels, 64))`:
   `A(x) = x + W_up(GELU(DWConv3×3(GELU(GN(W_down(GN(x)))))))` с zero-init на `W_up`.
2. [`SpatialGridProjection`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_backbones.py#L79-L96): `AdaptiveAvgPool2d((2, 2))` (4 квадранта × $C$) + `AdaptiveMaxPool2d(1)` ($1 \times C$) $\to$ вектор $5C \to \text{Linear}(5C, H) \to \text{LayerNorm} \to \text{GELU} \to \text{Linear}(H, 128)$.
3. Для YOLO26 (`P3/P4/P5`) объединение 3 масштабов идёт через 2-слойный fusion MLP `Linear(384, 384) → LayerNorm → GELU → Linear(384, 128) → LayerNorm`.

Режим `adapter_mode="v1"` сохранён для строгой загрузки прежних чекпоинтов в `--eval-only-run-dir`.

### Временной и frame-адаптер

После выдачи 128-D признаков энкодером применяется `VideoTemporalAdapter` с `feature_dim=128`, `hidden_dim=512` (в `v2`; `256` в `v1`), `temporal_kernel=3`. Frame-ветвь — `LayerNorm → Linear(128,512) → GELU → Linear(512,128)`. Temporal-ветвь — depthwise `Conv1d(kernel=3)` с левым causal padding и pointwise `Conv1d(128,128)`. Последний слой обеих residual-ветвей инициализируется нулём.

Для ST-Gaze адаптеры стоят после выхода `eye_encoder` (`128` каналов) и `face_encoder` (`32` канала), перед авторскими ECA, spatial attention, GRU и gaze-головой. Обе исходные свёрточные ветви заморожены; временные и gaze-модули ST-Gaze обучаются.

## 5. Другие backbone-кандидаты

Для EyeNet-GRU Tier 1 применяются официальные torchvision ImageNet checkpoints:

| Кандидат | Признак после backbone | Обработка в проекте |
| --- | --- | --- |
| ResNet-18/34/50/101/152 | глобальная карта последнего residual stage | spatial adapter → `SpatialGridProjection` (2×2 avg + max) → 128 |
| ConvNeXt-Tiny | карта последнего feature stage | spatial adapter → `SpatialGridProjection` (2×2 avg + max) → 128 |
| MobileNetV3-Large | карта последнего feature stage | spatial adapter → `SpatialGridProjection` (2×2 avg + max) → 128 |
| ShuffleNetV2 x1.0 | карта `conv5` | spatial adapter → `SpatialGridProjection` (2×2 avg + max) → 128 |

Предобученная часть каждого backbone заморожена и находится в `eval()`; обучаются spatial adapter, projection, temporal adapter и gaze-часть EyeNet-GRU. Вход `[-1,1]` преобразуется в `[0,1]` и нормализуется ImageNet mean/std.

## 6. Проверка VRAM и скорости

Скрипт `mvp/benchmarks/benchmark_video_backbones.py` для каждого кандидата исполняет полный EyeNet-GRU проход на `B=2,T=32,S=4,H=W=128`, а затем optimizer step с gaze-loss и backward. Результаты формируются кодом и сохраняются в `tier1_backbone_benchmark.csv` и `tier1_backbone_training_benchmark.csv`.

## 7. Обучение, чекпоинты и метрики

Источник-микс задаёт строго равные доли optimizer steps по 4 независимым по субъектам датасетам (`DEFAULT_SOURCE_MIX`):
- `EVE`: `25%` (`train01..train39` train, `val01..val03` val, `val04..val05` test);
- `SYNTHETIC_OWN_VIDEO`: `25%` (`6` train / `1` val / `1` test, `seed=42`);
- `MPIIFACEGAZE`: `25%` (subject-split 80/10/10, `seed=42`);
- `COLUMBIAGAZE`: `25%` (subject-split 80/10/10, `seed=42`).

`GAZE360`, `RTGENE` и `SYNTHETIC_OWN_STILL` полностью исключены. Аугментации (`augmentation_preset.json`) применяются синхронно к кропам глаз и лиц на `train` после чтения кэша `DATA/TRAINING_CACHE`; `val` и `test` идут без аугментаций.

Внутри каждого источника `train` использует `SubjectBalancedStatefulSampler` (равномерный round-robin по субъектам), а `val` и `test` стратифицируются по субъектам через `_select_subject_balanced_indices`, чтобы каждая проверка Early Stopping (`--eval-every-steps 100 --early-stopping-patience 8 --early-stopping-min-steps 600 --early-stopping-val-batches 40`) и планировщик `ReduceLROnPlateau` получали несмещённую оценку по всем валидационным субъектам.

Тестовая оценка (`evaluate_compiled_test_suite`) прогоняет все 4 отложенных тестовых набора, формирует равный срез `test_compiled_balanced.csv` (`25%` на источник, `test:COMPILED_BALANCED`), записывает SHA-256 манифест `evaluation_complete.json` (`version=2`) и публикует метрики в Google Sheets через `google_sheets_sync.py`.

Чекпоинт тренера и независимый `checkpoint_watchdog.py` по настенным часам раз в `900` секунд (15 реальных минут) атомарно сохраняют состояние модели, optimizer, RNG, sampler и CSV offset с SHA-256 receipt.

## 8. Карта кода

Номера строк ниже относятся к состоянию после этого изменения.

| Файл и строки | Назначение |
| --- | --- |
| `mvp/gaze_pipeline/video_backbones.py:1` | пространственный и временной адаптеры, torchvision/YOLO26 энкодеры, веса и pre-head feature maps |
| `mvp/gaze_pipeline/eve_video_training.py:27–152` | EyeNet-GRU, Tier 0/1/2 builders и gaze-loss |
| `mvp/gaze_pipeline/eve_video_training.py:154–370` | EVE последовательности, двухкамерные targets, MediaPipe crop validity, состояние per-recording RNG/счётчиков для resume |
| `mvp/gaze_pipeline/multisource_video_data.py:1–457` | SYNTHETIC_OWN видео и фото-адаптеры, метки, маски и пропуск нераспознанных лиц в статичных фото |
| `mvp/gaze_pipeline/st_gaze_training.py:1–172` | ST-Gaze: авторские веса, замороженные eye/face encoders и PEFT адаптеры |
| `mvp/gaze_pipeline/vision.py:22–163` | квадратный crop глаза/брови, маска и типизированный случай, когда FaceLandmarker не может сформировать кадр |
| `mvp/gaze_pipeline/train_eve_peft.py:95–204` | единая смешанная функция обучения, лог MediaPipe-пропусков и callback optimizer-step чекпоинтов |
| `mvp/gaze_pipeline/training_checkpoint.py:16–240` | sampler, loader/dataset RNG, audit state, CSV-offset, атомарное сохранение и resume |
| `mvp/gaze_pipeline/training_metrics.py:1–53` | code-generated angular-error summary из prediction CSV |
| `mvp/gaze_pipeline/deduplicate_video_predictions.py:1–195` | точное восстановление test-window membership и выбор одного центрального предсказания на кадр и поток |
| `mvp/gaze_pipeline/checkpoint_watchdog.py:1–192` | независимые wall-clock recovery snapshots и SHA-256 receipt для последнего завершённого trainer checkpoint |
| `mvp/gaze_pipeline/video_backbones.py:1–238` | пространственные/временные адаптеры, torchvision и YOLO26 encoders |
| `mvp/benchmarks/benchmark_video_backbones.py:1–177` | воспроизводимый forward/backward VRAM и latency benchmark |
| `mvp/notebooks/video_gaze_peft_training.ipynb`, cells 1, 32, 38, 46, 49, 51, 53 | входы, EVE raw video, backbones/адаптеры, resumable training, val/test CSV и EVE MediaPipe miss-rate summary |
| `mvp/TESTS/test_video_backbones.py:1–85` | адаптеры, causal-свойство, формы YOLO26 feature maps, EyeNet Tier 1 |
| `mvp/TESTS/test_training_checkpoint.py:1–249` | sampler, dataset RNG и точное продолжение с следующего optimizer step |
| `mvp/TESTS/test_eve_video_training.py:153–213` | пропуск MediaPipe на одном кадре инвалидирует только два таргета этой камеры |
| `mvp/TESTS/test_photo_gaze_face_miss.py:1–121` | лицо не найдено в фото: нулевые crops, невалидные gaze labels, сохранённые target и image metadata; тренер пишет ID в журнал |
| `mvp/TESTS/test_deduplicate_video_predictions.py:1–65` | проверка выбора наиболее центрального окна и отказа при несовпадении числа окон и строк CSV |
| `mvp/TESTS/test_checkpoint_watchdog.py:1–92` | проверка атомарной побайтной копии и таймера с интервалом 900 секунд |

## 9. Источники

- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26).
- [Ultralytics: установка](https://docs.ultralytics.com/quickstart).
- [Ultralytics: архитектура backbone/neck/head](https://docs.ultralytics.com/guides/yolo-architecture).
- [Torchvision pretrained model weights](https://docs.pytorch.org/vision/stable/models.html).
- [ST-Adapter, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a92e9165b22d4456fc6d87236e04c266-Abstract.html). Это источник по адаптерам для видео-задач; его проценты параметров не трактуются как гарантия точности gaze-модели.
