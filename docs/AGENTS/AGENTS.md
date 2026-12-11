# Руководство для ИИ-агентов по работе с проектом (AGENTS.md)

Документ фиксирует обязательные правила работы с кодом, ноутбуками `.ipynb`, данными, координатами и программной публикацией результатов в Google Sheets для всех последующих агентов.

---

## 1. Главный процесс: наглядные `.ipynb` глазами пользователя $\to$ `.py`

1. **Ноутбуки в `mvp/notebooks/` — наглядная пошаговая проверка:** пользователь просматривает каждую ячейку и её реальный вывод (таблицы, графики, кропы, видео). Код рабочих скриптов (`.py`) обязан точно соответствовать логике проверенных ячеек ноутбука.
2. **СТРОГО ЗАПРЕЩЕНО вставлять в ноутбуки разделы-копипасты целых файлов** вида `**Модуль 1:1: mvp/gaze_pipeline/...**` или `## Исходный код 1:1 ...` (проверяется тестом [`test_notebook_py_1to1.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/TESTS/test_notebook_py_1to1.py)).
3. **Видео внутри `.ipynb`:** OpenCV `mp4v` не воспроизводится браузерами и Electron VS Code. Все видео в ноутбуках обязаны кодироваться в `H.264 / yuv420p` (`+faststart`) и отображаться через [`video_export.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_export.py) (`write_h264_mp4` + `display_playable_video`).
4. Запрещено:
   - вносить немотивированные правки в уже проверенные и работающие `.py` и тесты;
   - создавать заглушки (`mock`, синтетические метрики, хардкод результатов);
   - подставлять числа из научных статей или незамеренные оценки CPU/GPU/RAM/VRAM.

---

## 2. Как работать с Google Sheets и таблицей лидерборда

- **Целевая таблица:** `https://docs.google.com/spreadsheets/d/1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo/edit?usp=sharing` (`SHEET_ID = "1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo"`):
  - **`BEST` (`gid=0`)** — только **лучший** подтверждённый результат для каждой архитектуры (`should_update_best_row` не позволяет более слабому прогону перезаписать лучший).
  - **`LOG` (`gid=1483585971`)** — хронологический журнал **всех** верифицированных запусков (`LOG_HEADERS`, 29 колонок: время, per-dataset и compiled метрики, P95, R², val-кривые, время обучения, пик RAM/VRAM, скорость GPU/FPS, параметры, гиперпараметры, флаг обновления `BEST` и словесное описание эксперимента + следующий шаг).
- **Единый модуль:** [`mvp/gaze_pipeline/google_sheets_sync.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/google_sheets_sync.py).
- **Ревью-ноутбук:** [`mvp/notebooks/metric_scoring/google_sheets_automatic_update_review.ipynb`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/notebooks/metric_scoring/google_sheets_automatic_update_review.ipynb) и финальная ячейка [`mvp/notebooks/training/video_gaze_peft_training.ipynb`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/notebooks/training/video_gaze_peft_training.ipynb).

### Строгие правила оформления и содержимого таблицы
1. **Только реальные локальные расчёты:** все цифры в таблице обязаны подтверждаться локальными CSV-протоколами инференса/профилирования. Любые значения из научных статей или оценочные числа без запуска кода запрещены и должны отсутствовать.
2. **Формат столбца `input`:** строго `"фото"`, `"фото (2 кадра)"` или `"видео (N кадров)"` (например, `"видео (32 кадра)"`, `"видео (16 кадров)"`).
3. **Столбец `Применимость`:** `"да"` для совместимых архитектур; для несовместимых моделей указывается конкретная причина (`"нет — ..."`), вся строка окрашивается в **тёмно-серый цвет**, а в метрических ячейках ставится **`—`**.
4. **Пустые клетки vs `—` у применимых моделей:**
   - где метрику принципиально нельзя посчитать для данного типа входа/задачи — ставится **`—`**;
   - где инференс или профилирование локально ещё не проводились — клетка **оставляется пустой и закрашивается светло-красным цветом**.
5. **Требования для программной записи метрик (`publish_metrics`):**
    - Ключ сервисного аккаунта Google задаётся в `GAZE_GOOGLE_SHEETS_CREDENTIALS_FILE` (только на диске `D:`). Если переменная не задана, [`publish_metrics()`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/google_sheets_sync.py) автоматически использует headless Chrome (`_publish_via_browser` для `BEST` + `append_log_rows_via_browser` для `LOG`) с последующей перепроверкой по публичному CSV.
    - [`evaluate_compiled_test_suite()`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/train_eve_peft.py) оценивает отложенные тестовые выборки активных датасетов, формирует равный срез `test_compiled_balanced.csv` и записывает манифест `evaluation_complete.json` (`version=2`, `COMPILED_MULTISOURCE`).
    - `prepare_metrics(RUN_DIR)` проверяет `photo_pitch_signs` / `photo_yaw_signs`, SHA-256 всех артефактов, завершённость шагов обучения (или валидный Early Stopping) и пересчитывает метрики из `test_compiled_balanced.csv`.
    - [`scripts/audit_video_model_registry.py`](file:///D:/ПРОФ/ВУЗ/ВКР/scripts/audit_video_model_registry.py) проверяет согласованность видеомоделей листа и [`docs/models/video_model_registry.csv`](file:///D:/ПРОФ/ВУЗ/ВКР/docs/models/video_model_registry.csv).

---

## 3. Структура каталогов (`C:` запрещён)

| Путь | Назначение |
| --- | --- |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\gaze_pipeline\` | Основные модули препроцессинга, моделей ([`video_model_zoo.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_model_zoo.py)), нормализации $W$ (`v2_rigid_contour_foreshort`), `CrossViewFusionAdapter`, `StereoRingBuffer`, агностического инференса ([`agnostic_inference.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/agnostic_inference.py), `inference_adapters/`), обучения и синхронизации |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\prepare_data\` | Ноутбуки подготовки данных и аугментаций (`face_and_eye_crops_pipeline.ipynb`, `gaze_input_pipeline.ipynb`, `temporal_eye_occlusion.ipynb`, `head_pose_coordinate_review.ipynb`, `aug/`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\training\` | Обучение и спецификации (`video_gaze_peft_training.ipynb`, `model_architectures_and_dataflow_review.ipynb`, `cross_view_fusion_adapter_experiments.ipynb`, `checkpoint_resume_review.ipynb`, `gpu_training_capacity_review.ipynb`, `head_pose_training_audit.ipynb`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\inference\` | Инференс в реальном времени и оценка моделей (`agnostic_gaze_inference_pipeline.ipynb`, `model_inference_and_real_video_eval.ipynb`, `tier2_normalization_review.ipynb`, `realtime_ring_buffer_inference.ipynb`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\metric_scoring\` | Скоринг и синхронизация лидерборда (`google_sheets_automatic_update_review.ipynb`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\docs\training\EXPERIMENT_PLAN.md` | Полный план экспериментов: все схемы смешивания датасетов (`0 / A / B / C`), модели, тиры, адаптеры, пороги качества и порядок запуска |
| `D:\ПРОФ\ВУЗ\ВКР\DATA\eve\eve_data_audit.ipynb` | Аудит синхронизации стереопар и меток EVE (архив `I:\Саша\ВКР\eve_dataset.zip`) |
| `D:\ПРОФ\ВУЗ\ВКР\DATA\rtgene\rtgene_data_analysis.ipynb` | EDA RT-GENE на 15 субъектах и обоснование исключения ([`UNUSABLE_README.md`](file:///D:/ПРОФ/ВУЗ/ВКР/DATA/rtgene/UNUSABLE_README.md)) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\TESTS\` | Юнит- и интеграционные тесты (`pytest -q D:\ПРОФ\ВУЗ\ВКР\mvp\TESTS`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\experiments\` | Артефакты запусков, матрицы абляций, чекпоинты, логи и предсказания |
| `D:\ПРОФ\ВУЗ\ВКР\docs\` | Проектная документация и оглавление [`docs/README.md`](file:///D:/ПРОФ/ВУЗ/ВКР/docs/README.md) |
| `D:\ПРОФ\ВУЗ\ВКР\DATA\` | Активные датасеты (`EVE_NORMALIZED_STEREO`, `SYNTHETIC_OWN`, `mpiifacegaze`, `columbia_gaze`) и кэш `DATA\TRAINING_CACHE`; неиспользуемые вынесены в `I:\Саша\ВКР\DATA_ARCHIVE` с `UNUSABLE_README.md` |
| `D:\Programs\AGENTIC\` | Scratch-скрипты (`scratch/`), реестр проблем компьютера и среды (`ISSUES.md`) |

**Ограничение на диски:** диск `C:` использовать нельзя. Все кэши (`MPLCONFIGDIR`, `TORCH_HOME`, `YOLO_CONFIG_DIR`, `XDG_CACHE_HOME`, кэш EVE raw video, временные файлы Jupyter `TEMP`/`TMP`) должны указывать только на диск `D:`. В PowerShell кириллические скрипты запускать файлами `.py` в UTF-8, не через inline-строки с внутренними кавычками.

---

## 4. Тиры моделей, датасеты, адаптеры и конвенции координат

### Значения тиров и подключённые видео-модели ([`video_model_zoo.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_model_zoo.py))
- **Tier 0** — обучение архитектуры с нуля (случайная инициализация).
- **Tier 1** — **100% замороженный** предобученный backbone (ImageNet / YOLO26 / TorchVision) с пространственно-временным адаптером `adapter_mode="v2"` (`SpatialGridProjection` 2×2 avg + max + широкий `ConvResidualAdapter2D` + `VideoTemporalAdapter(512)`) и опциональным [`CrossViewFusionAdapter`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/cross_view_adapter.py). Размораживать предобученный backbone запрещено.
- **Tier 2** — готовые авторские gaze-веса модели с PEFT/LoRA (`rank=32`) и опциональным `CrossViewFusionAdapter`.
- **Единый тренер (`SUPPORTED_VIDEO_MODELS`):** `EyeNet-GRU` (T0/1/2), `ST-Gaze` (T0/1/2), `HDU_CS / EVE_SCPT` (T0/1/2), `ST-Gaze + SCPT` (T0/1/2), `EyeTAG` (T0/1), `DGAGaze` (T0/1), `STAGE` (T0/1). Обязательные чекпоинты каждые `900` секунд (15 реальных минут) независимо от состояния эпохи.

### Агностический инференс и Black-Box адаптеры
- [`AgnosticGazePipeline`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/agnostic_inference.py) не содержит ни одного импорта или ветвления под конкретную модель (проверяется AST-тестом [`test_agnostic_inference.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/TESTS/test_agnostic_inference.py)).
- Модель подключается исключительно через kwarg `adapter_path` (путь к отдельному `.py` файлу в `mvp/gaze_pipeline/inference_adapters/`), реализующему `create_adapter(**kwargs) -> GazeInferenceAdapter` (`buffer_spec` + `predict_buffer`).

### Cross-View Fusion Adapter ($S=4$)
- Реализован в [`cross_view_adapter.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/cross_view_adapter.py) и интегрирован во все 7 моделей [`video_model_zoo.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_model_zoo.py), включая `EyeNet` и `ST-Gaze`.
- Режимы расположения (`cross_view_placement`): `"none"`, `"before_temporal"`, `"after_temporal"`, `"after_gru"`, `"before_and_after_gru"`; размерности `cross_view_adapter_dim` $\in \{16, 32, 64, 128\}$; тип слияния `mlp` или `attention`.
- На шаге $0$ выход тождественен базовой модели (`zero-init` выходной проекции), а монокулярные входы ($S=2$) проходят без модификации.

### Активный состав датасетов и конвенции координат
- **Обучение / валидация / тест (строго subject-disjoint; схемы смешивания `0 / A / B / C` описаны в `mvp/docs/training/EXPERIMENT_PLAN.md`):**
  - `EVE` (`train01..train39` $\to$ train, `val01..val03` $\to$ val, `val04..val05` $\to$ test; сырые видео веб-камер с `I:\Саша\ВКР\eve_dataset.zip`);
  - `MPIIFACEGAZE` (subject-split 80/10/10, `seed=42`, per-eye 3D target `eye_anchor - gaze_target_3d` через `target_3d_columns`);
  - `COLUMBIAGAZE` (subject-split 80/10/10, `seed=42`, EXIF-оптика через `camera_K_from_exif`);
  - `SYNTHETIC_OWN_VIDEO` (`6` train / `1` val / `1` test, `seed=42`) — **временно исключён** (`--exclude-sources SYNTHETIC_OWN_VIDEO`) до исправления дефекта генератора UE5 (`build_multicam_dataset_subject.py`: `neck1+neck2` не вращают голову, `@ M_cranial` вместо `@ M_cranial.T`, `fx` рендера `~1447 px` vs `924 px`, ошибка `23.22°` с $r=+0.994$ по `head_world_yaw`, см. [`SYNTHETIC_OWN_VIDEO_DEFECT_AUDIT.md`](file:///D:/ПРОФ/ВУЗ/ВКР/DATA/SYNTHETIC_OWN/SYNTHETIC_OWN_VIDEO_DEFECT_AUDIT.md)).
- **Исключённые датасеты:** `SYNTHETIC_OWN_STILL` (убран полностью), `Gaze360` (~2 м до камеры), `RT-GENE` (inpainting очков + 224×224), `KatrychukVOG`, `LPW`, `SynthesEyes`, `MetaHumanGaze`.
- **Интерактивные схемы архитектур (`architecture_diagram.py`):** все модели и базовые бэкбоны (`ResNet-18`, `EfficientNet-B3`, `ConvNeXt-Tiny`, `YOLO26n/s`, адаптеры) строятся из живого `trace_module_hierarchy` с кликом в инспектор `kwargs`, двойным кликом для рекурсивного погружения и кэшированием `get_or_render_diagram` (RAM + `mvp/experiments/diagram_cache/`).
- **Перспективная нормализация $W$ (`v2_rigid_contour_foreshort`):** [`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py) использует жёсткий центроид контура глазницы `CONTOURS[side].mean(0)` (без искусственных сдвигов и без привязки к подвижной радужке), точную пинхол-глубину с учётом поворота головы (`R_head[:, 0]`), центроид всех 478 лендмарков для лица и попиксельно выровненные маски `masks_norm`. Инвариант Tier 2 zero-shot на EVE охраняется тестом [`test_tier2_zeroshot_parity.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/TESTS/test_tier2_zeroshot_parity.py).
- **GT-координаты глаз:** `eye_centers_world_mm` не подаются в нейросеть; на инференсе используется только безмодельная стерео-триангуляция ([`geometry.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/geometry.py)).
- **Знаки фото-наборов (`photo_pitch_signs` / `photo_yaw_signs`):** `MPIIFACEGAZE: pitch +1.0, yaw +1.0`, `COLUMBIAGAZE: pitch +1.0, yaw -1.0`.
- **Кэш кропов (только на `D:`):** [`crop_cache.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/crop_cache.py) (`D:\ПРОФ\ВУЗ\ВКР\DATA\TRAINING_CACHE`) кэширует пре-аугментационные кропы MediaPipe/$W$ с версионированием ключа `PERSPECTIVE_NORM_VERSION` и хранением `eye_centers_cam_mm`.
- **Баланс субъектов, `ReduceLROnPlateau` и Early Stopping:** `train` использует [`SubjectBalancedStatefulSampler`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/training_checkpoint.py#L84), `val` и `test` стратифицируются по субъектам через `_select_subject_balanced_indices`; `ReduceLROnPlateau` и Early Stopping восстанавливают `best_model.pt`.
- **Угол $\kappa$:** модели предсказывают визуальную ось взгляда. Прибавление некалиброванного $\kappa$ в обучение запрещено; персональная поправка $\kappa$ применяется только после калибровки ([`calibration.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/calibration.py)).
- **Структура всех `.ipynb`:** каждый ревью-ноутбук начинается с чёткого `## Оглавление` в первой ячейке и строится строго сверху вниз (top-down) без разброса связанных тем.
