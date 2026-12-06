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

## 4. Структура адаптеров

### Пространственный адаптер

Для карты `x ∈ R^(B×C×H×W)` остаточная ветвь имеет вид:

`A(x) = x + W_up(GELU(DWConv3×3(GELU(GN(W_down(GN(x)))))))`.

`W_down` — `1×1 Conv2d C→r`; `DWConv3×3` — depthwise-свёртка; `W_up` — `1×1 Conv2d r→C`. Для ResNet-выходов используется `r=C/2`; итоговый ResNet-выход имеет `C=2048`, то есть bottleneck `r=1024`. Для P3/P4/P5 YOLO26 применяется такой же относительный размер bottleneck. Вес и bias последнего `W_up` инициализируются нулями: на старте адаптер пропускает признаки без изменения, а дальше обучается по gaze-loss.

### Временной и frame-адаптер

После выдачи 128-D признаков энкодером применяется `VideoTemporalAdapter` с `feature_dim=128`, `hidden_dim=256`, `temporal_kernel=3`. Frame-ветвь — `LayerNorm → Linear(128,256) → GELU → Linear(256,128)`. Temporal-ветвь — depthwise `Conv1d(kernel=3)` с левым padding из двух кадров и pointwise `Conv1d(128,128)`. Последний слой обеих residual-ветвей инициализируется нулём.

Для ST-Gaze адаптеры стоят после выхода `eye_encoder` (`128` каналов) и `face_encoder` (`32` канала), перед авторскими ECA, spatial attention, GRU и gaze-головой. Обе исходные свёрточные ветви заморожены; временные и gaze-модули ST-Gaze обучаются.

Все размеры модулей, число обучаемых параметров, формы тензоров и SHA-256 весов ноутбук выводит в `model_parameter_shapes.csv`, `model_parameter_summary.csv` и `peft_adapter_shapes.csv`.

## 5. Другие backbone-кандидаты

Для EyeNet-GRU Tier 1 применяются официальные torchvision ImageNet checkpoints:

| Кандидат | Признак после backbone | Обработка в проекте |
| --- | --- | --- |
| ResNet-18/34/50/101/152 | глобальная карта последнего residual stage | spatial adapter → pooling → Linear в 128 |
| ConvNeXt-Tiny | карта последнего feature stage | spatial adapter → pooling → Linear в 128 |
| MobileNetV3-Large | карта последнего feature stage | spatial adapter → pooling → Linear в 128 |
| ShuffleNetV2 x1.0 | карта `conv5` | spatial adapter → pooling → Linear в 128 |

Предобученная часть каждого backbone заморожена и находится в `eval()`; обучаются spatial adapter, projection, temporal adapter и gaze-часть EyeNet-GRU. Вход `[-1,1]` преобразуется в `[0,1]` и нормализуется ImageNet mean/std. Официальные веса и модели описаны в [каталоге torchvision](https://docs.pytorch.org/vision/stable/models.html).

## 6. Проверка VRAM и скорости

Скрипт `mvp/benchmarks/benchmark_video_backbones.py` для каждого кандидата исполняет полный EyeNet-GRU проход на `B=2,T=32,S=4,H=W=128`, а затем optimizer step с gaze-loss и backward. Результаты формируются кодом и сохраняются в:

- `tier1_backbone_benchmark.csv` — инференс;
- `tier1_backbone_training_benchmark.csv` — forward, backward, шаг оптимизатора и пиковая VRAM для обучения.

CSV из конкретного прогона находится рядом с выходными файлами соответствующего run в `mvp/experiments/video_training_runs/`. Файл не редактируется вручную. Полный шаг обучения на датасете может расходовать дополнительную память DataLoader и MediaPipe; окончательный критерий — отсутствие OOM в обучающем run с теми же `B,T,S,H,W`.

## 7. Обучение, чекпоинты и метрики

Источник-микс задаёт доли optimizer steps: EVE `35%`, SYNTHETIC_OWN_VIDEO `35%`, SYNTHETIC_OWN_STILL `10%`, MPIIFaceGaze, ColumbiaGaze, Gaze360 и RT-GENE — по `5%`. Аугментации читаются из `mvp/gaze_pipeline/augmentation_preset.json`; val/test идут без аугментаций. Фото входят в обучение и в ограниченную проверочную выборку val; test/inference использует только видео `SYNTHETIC_OWN_VIDEO`.

Требование пользователя: «веса обязательно сохранять каждые реальные 15 минут независимо от текущего состояния эпохи или действий с возможностью бесшовного восстановления». Таймер установлен на 300 секунд и проверяется после каждого optimizer step. Снимок записывается на ближайшей границе optimizer step после срабатывания таймера; фактический интервал равен 300 секундам плюс длительность этого шага и записи файла. Это даёт запас относительно 900 секунд при шагах короче 600 секунд. При восстановлении учитывается настенное время от `saved_at`; если 300 секунд уже прошли, сохранённое состояние обновляется до продолжения обучения. Сохраняются atomic latest-файл и датированные снимки; в них входят модель, optimizer, RNG, позиция каждого sampler, следующая позиция source schedule и offset train CSV. По окончании эпохи пишется отдельный снимок.

Если FaceLandmarker не находит лицо в отдельном EVE-кадре или кадре `SYNTHETIC_OWN_VIDEO`, либо не возвращает head pose, этот кадр не обрывает запуск: eye crops, маски и pose заполняются нулями; `valid=False` ставится только двум меткам глаз соответствующей камеры. Значит, эти два выхода не входят в gaze-loss, а остальные глаза и кадры окна остаются обучаемыми. Счётчики попыток и пропусков по записям сохраняются в `eve_mediapipe_detection_summary.csv`. RNG и эти счётчики входят в resumable state EVE-записей, чтобы восстановление не сбрасывало аугментации или аудит.

Для фото-наборов MPIIFaceGaze, ColumbiaGaze, Gaze360 и RT-GENE действует отдельная обработка: если FaceLandmarker не обнаружил лицо, `PhotoGazeDataset` возвращает нулевые eye/face crops, маски и head pose, ставит `valid=False` для обоих глаз и сохраняет исходную запись и gaze target для аудита. Такой пример не участвует в gaze-loss; его ID записывается в журнал события запуска. Если лицо найдено, но pose отсутствует, загрузчик завершает работу с явной ошибкой вместо подстановки нулевого pose.

Ноутбук по умолчанию оценивает первые 50 последовательных batch каждого val-loader; `validation_summary.csv` сохраняет фактическое число batch и лимит. Полный test не ограничивается и содержит только видеоклипы SYNTHETIC_OWN. `validation_summary.csv` и `test_summary.csv` создаются из `evaluate()`-предсказаний и содержат mean/median/std/p95 угловой ошибки и R² компонент единичного вектора взгляда. `evaluation_scope.json` фиксирует объём val и состав test. Для экранных пикселей нужны проверенные `subject×take_id` camera keys; угловые метрики не преобразуются в экранные без этих ключей.

Сырой evaluator записывает каждое вхождение кадра в окно. При `T=32`, stride `16` большинство кадров попадает в два окна, поэтому сырая метрика дважды учитывает их. `deduplicate_video_predictions.py` заново строит состав окон по SYNTHETIC_OWN metadata, сверяет число записей с числом вхождений и оставляет для каждой пары `recording×frame×stream` прогноз с максимальным `min(t, T-1-t)`. Исходный CSV не изменяется. Отдельно создаются `test_synthetic_own_video_unique_central_context.csv` и `test_synthetic_own_video_unique_central_context_summary.csv`; это метрика на уникальных кадрах, сопоставимая с протоколом Tier 2.

Чекпоинт тренера сохраняет optimizer, состояние loaders/samplers, RNG и позицию CSV на safe point после optimizer step; его интервал — 300 секунд. Независимый `checkpoint_watchdog.py` по настенным часам раз в 900 секунд копирует последний полностью записанный чекпоинт в отдельный файл и пишет JSON receipt с SHA-256 и global step. Если обучение за этот интервал не завершило новый optimizer step, копия содержит последний завершённый шаг; повтор одинакового состояния допускается. Этим файлом можно продолжить обучение через `RESUME_CHECKPOINT`.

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
