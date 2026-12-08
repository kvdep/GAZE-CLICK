# Руководство для ИИ-агентов по работе с проектом (AGENTS.md)

Документ фиксирует обязательные правила работы с кодом, ноутбуками `.ipynb`, данными, координатами и программной публикацией результатов в Google Sheets для всех последующих агентов.

---

## 1. Главный процесс: `.ipynb` глазами пользователя $\to$ `1:1` в `.py`

1. **Весь исполняемый код проекта обязан быть 1:1 хотя бы в одном `.ipynb` внутри `mvp/notebooks/`** (проверяется тестом [`test_notebook_py_1to1.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/TESTS/test_notebook_py_1to1.py)).
2. Пользователь вычитывает код и прощёлкивает ячейки в ноутбуке.
3. Только после просмотра и проверки в `.ipynb` логика **копируется 1:1** в рабочие модули `.py` (`mvp/gaze_pipeline/`, `scripts/`). Внутри `.ipynb` для исполнения модулей с относительными импортами и блоком `if __name__ == '__main__':` задаётся `__package__ = 'gaze_pipeline'` и `__name__ = 'gaze_pipeline.notebook_review'`.
4. **Видео внутри `.ipynb`:** OpenCV `mp4v` не воспроизводится браузерами и Electron VS Code. Все видео в ноутбуках обязаны кодироваться в `H.264 / yuv420p` (`+faststart`) и отображаться через [`video_export.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_export.py) (`write_h264_mp4` + `display_playable_video`).
5. Запрещено:
   - вносить немотивированные правки в уже проверенные и работающие `.py` и тесты;
   - создавать заглушки (`mock`, синтетические метрики, хардкод результатов);
   - подставлять числа из научных статей или незамеренные оценки CPU/GPU/RAM/VRAM.

---

## 2. Как работать с Google Sheets и таблицей лидерборда

- **Целевая таблица:** `https://docs.google.com/spreadsheets/d/1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo/edit?usp=sharing` (`SHEET_ID = "1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo"`, `SHEET_GID = 0`).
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
    - Ключ сервисного аккаунта Google задаётся в `GAZE_GOOGLE_SHEETS_CREDENTIALS_FILE` (только на диске `D:`). Если переменная не задана, [`publish_metrics()`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/google_sheets_sync.py) автоматически использует headless Chrome (`_publish_via_browser`) с последующей перепроверкой по публичному CSV.
    - [`evaluate()`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/train_eve_peft.py) собирает реальные индексы окон `evaluated_indices`, после дедупликации вызывается `write_evaluation_manifest(RUN_DIR, ...)`.
    - `prepare_metrics(RUN_DIR)` проверяет `photo_pitch_signs`, SHA-256 всех артефактов, завершённость шагов обучения и пересчитывает метрики из `test_synthetic_own_video_unique_central_context.csv`.
    - [`scripts/audit_video_model_registry.py`](file:///D:/ПРОФ/ВУЗ/ВКР/scripts/audit_video_model_registry.py) проверяет согласованность видеомоделей листа и [`docs/models/video_model_registry.csv`](file:///D:/ПРОФ/ВУЗ/ВКР/docs/models/video_model_registry.csv).

---

## 3. Структура каталогов (`C:` запрещён)

| Путь | Назначение |
| --- | --- |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\gaze_pipeline\` | Основные модули препроцессинга, моделей ([`video_model_zoo.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_model_zoo.py)), нормализации $W$, `CrossViewFusionAdapter`, `StereoRingBuffer`, обучения и синхронизации |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\prepare_data\` | Ноутбуки подготовки данных и аугментаций (`face_and_eye_crops_pipeline.ipynb`, `gaze_input_pipeline.ipynb`, `temporal_eye_occlusion.ipynb`, `head_pose_coordinate_review.ipynb`, `aug/`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\training\` | Обучение и абляции (`video_gaze_peft_training.ipynb`, `cross_view_fusion_adapter_experiments.ipynb`, `checkpoint_resume_review.ipynb`, `gpu_training_capacity_review.ipynb`, `head_pose_training_audit.ipynb`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\inference\` | Инференс в реальном времени (`realtime_ring_buffer_inference.ipynb`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\notebooks\metric_scoring\` | Скоринг и синхронизация лидерборда (`google_sheets_automatic_update_review.ipynb`, `tier2_normalization_review.ipynb`) |
| `D:\ПРОФ\ВУЗ\ВКР\DATA\eve\eve_data_audit.ipynb` | Аудит синхронизации стереопар и меток EVE (архив `I:\Саша\ВКР\eve_dataset.zip`) |
| `D:\ПРОФ\ВУЗ\ВКР\DATA\rtgene\rtgene_data_analysis.ipynb` | EDA RT-GENE на 15 субъектах и обоснование исключения ([`UNUSABLE_README.md`](file:///D:/ПРОФ/ВУЗ/ВКР/DATA/rtgene/UNUSABLE_README.md)) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\TESTS\` | Юнит- и интеграционные тесты (`pytest -q D:\ПРОФ\ВУЗ\ВКР\mvp\TESTS`) |
| `D:\ПРОФ\ВУЗ\ВКР\mvp\experiments\` | Артефакты запусков, матрицы абляций, чекпоинты, логи и предсказания |
| `D:\ПРОФ\ВУЗ\ВКР\docs\` | Проектная документация и оглавление [`docs/README.md`](file:///D:/ПРОФ/ВУЗ/ВКР/docs/README.md) |
| `D:\ПРОФ\ВУЗ\ВКР\DATA\` | Датасеты (активные: `EVE_NORMALIZED_STEREO`, `SYNTHETIC_OWN`, `mpiifacegaze`, `columbia_gaze`; неиспользуемые помечены `UNUSABLE_README.md`) |
| `D:\Programs\AGENTIC\` | Scratch-скрипты (`scratch/`), реестр проблем компьютера и среды (`ISSUES.md`) |

**Ограничение на диски:** диск `C:` использовать нельзя. Все кэши (`MPLCONFIGDIR`, `TORCH_HOME`, `YOLO_CONFIG_DIR`, `XDG_CACHE_HOME`, кэш EVE raw video, временные файлы Jupyter `TEMP`/`TMP`) должны указывать только на диск `D:`. В PowerShell кириллические скрипты запускать файлами `.py` в UTF-8, не через inline-строки с внутренними кавычками.

---

## 4. Тиры моделей, датасеты, адаптеры и конвенции координат

### Значения тиров и подключённые видео-модели ([`video_model_zoo.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_model_zoo.py))
- **Tier 0** — обучение архитектуры с нуля (случайная инициализация).
- **Tier 1** — предобученный backbone (ImageNet / YOLO26 / TorchVision) с пространственно-временным адаптером и опциональным [`CrossViewFusionAdapter`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/cross_view_adapter.py).
- **Tier 2** — готовые авторские gaze-веса модели с PEFT/LoRA или прямой оценкой.
- **Единый тренер (`SUPPORTED_VIDEO_MODELS`):** `EyeNet-GRU` (T0/1/2), `ST-Gaze` (T0/1/2), `HDU_CS / EVE_SCPT` (T0/1/2), `ST-Gaze + SCPT` (T0/1/2), `EyeTAG` (T0/1), `DGAGaze` (T0/1), `STAGE` (T0/1). Обязательные чекпоинты каждые `900` секунд (15 реальных минут) независимо от состояния эпохи.

### Cross-View Fusion Adapter ($S=4$)
- Реализован в [`cross_view_adapter.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/cross_view_adapter.py) и интегрирован во все 7 моделей [`video_model_zoo.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_model_zoo.py), включая `EyeNet` и `ST-Gaze`.
- Режимы расположения (`cross_view_placement`): `"none"`, `"before_temporal"`, `"after_temporal"`, `"after_gru"`, `"before_and_after_gru"`; размерности `cross_view_adapter_dim` $\in \{16, 32, 64, 128\}$; тип слияния `mlp` или `attention`.
- На шаге $0$ выход тождественен базовой модели (`zero-init` выходной проекции), а монокулярные входы ($S=2$) проходят без модификации.

### Активный состав датасетов и конвенции координат
- **Обучение/валидация (5 активных источников):** `EVE` (`train*/val*`, сырые видео веб-камер с `I:\Саша\ВКР\eve_dataset.zip`), `SYNTHETIC_OWN_VIDEO`, `SYNTHETIC_OWN_STILL` (только `train`), `MPIIFaceGaze`, `ColumbiaGaze` (subject-split 80/10/10, `seed=42`).
- **Исключённые датасеты (помечены `UNUSABLE_README.md`):** `Gaze360` (~2 м до камеры, низкое разрешение глаз), `RT-GENE` (диффузионный inpainting очков деформирует глаза + 224x224), `KatrychukVOG`, `LPW`, `SynthesEyes`, `MetaHumanGaze`, дубликат `ColumbiaGaze`.
- **Перспективная нормализация $W$:** `PERSPECTIVE_NORMALIZATION = True` ([`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py)) выравнивает изображение, позу головы и целевой вектор взгляда на всех источниках и на инференсе в реальном времени.
- **GT-координаты глаз:** `eye_centers_world_mm` не подаются в нейросеть; на инференсе используется только безмодельная стерео-триангуляция ([`geometry.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/geometry.py)).
- **Знаки фото-наборов (`photo_pitch_signs` / `photo_yaw_signs`):** `MPIIFACEGAZE: pitch +1.0, yaw +1.0`, `COLUMBIAGAZE: pitch +1.0, yaw -1.0`, `SYNTHETIC_OWN_STILL: pitch +1.0, yaw -1.0` (проверено попиксельно против EyeNet-GRU Tier 2).
- **Кэш кропов (только на `D:`):** [`crop_cache.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/crop_cache.py) (`D:\Programs\AGENTIC\scratch\gaze_crop_cache`) кэширует пре-аугментационные кропы MediaPipe/$W$ для быстрого обучения без повторного декодирования H.264.
- **Равномерный сэмплинг по субъектам и Early Stopping:** обучающие `DataLoader` используют [`SubjectBalancedStatefulSampler`](file:///D:/%D0%9F%D0%A0%D0%9E%D0%A4/%D0%92%D0%A3%D0%97/%D0%92%D0%9A%D0%A0/mvp/gaze_pipeline/training_checkpoint.py#L84) (равномерный round-robin по всем субъектам) и периодическую проверку Early Stopping (`--eval-every-steps`, `--early-stopping-patience`, восстановление `best_model.pt`) при большом лимите шагов.
- **Угол $\kappa$:** модели предсказывают визуальную ось взгляда. Прибавление некалиброванного $\kappa$ в обучение запрещено; персональная поправка $\kappa$ применяется только после калибровки ([`calibration.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/calibration.py)).
