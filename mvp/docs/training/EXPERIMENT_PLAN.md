# План экспериментов и обучения видео-моделей оценки взгляда

## Оглавление

1. [Цель и базовые инварианты (Pre-Training Audit)](#1-цель-и-базовые-инварианты-pre-training-audit)
2. [Активный скомпилированный датасет (4 источника, subject-disjoint TTS)](#2-активный-скомпилированный-датасет-4-источника-subject-disjoint-tts)
3. [Схемы смешивания датасетов (все варианты к проверке)](#3-схемы-смешивания-датасетов-все-варианты-к-проверке)
4. [Модели, тиры и архитектуры адаптеров (что и почему тестируем)](#4-модели-тиры-и-архитектуры-адаптеров-что-и-почему-тестируем)
5. [Протокол обучения, Early Stopping и чекпоинты](#5-протокол-обучения-early-stopping-и-чекпоинты)
6. [Протокол оценки, пороги качества и публикация в Google Sheets](#6-протокол-оценки-пороги-качества-и-публикация-в-google-sheets)
7. [Порядок запуска (Roadmap)](#7-порядок-запуска-roadmap)

---

## 1. Цель и базовые инварианты (Pre-Training Audit)

**Целевой критерий:** угловая ошибка обученных моделей на EVE не должна превышать значения из оригинальных статей соревнования EVE ($\approx 3.8^\circ\text{–}4.1^\circ$ для `EyeNet-GRU` / `EVE_SCPT`, $\approx 2.4^\circ\text{–}3.8^\circ$ бинокулярно для `ST-Gaze`), при одновременном устойчивом качестве на всех четырёх доменах (`EVE`, `SYNTHETIC_OWN_VIDEO`, `MPIIFACEGAZE`, `COLUMBIAGAZE`).

**Принципы кода:**
- Никакого хардкода, искусственных сдвигов и подгонки под метрики.
- Предобученные бэкбоны (Tier 1 и Tier 2) остаются **100% замороженными**; обучаются только адаптеры и целевые головы.
- Единый инференс-пайплайн для всех моделей: `AgnosticGazePipeline` ([`agnostic_inference.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/agnostic_inference.py)) принимает путь к инкапсулированному адаптеру модели как `adapter_path` kwarg.

### Закрытые структурные ошибки препроцессинга (до пересборки `DATA/TRAINING_CACHE`)

| # | Найденная ошибка | Файл | Исправление (без хардкода) | Измеренный эффект (Tier 2 zero-shot, 0 шагов) |
| :-: | --- | --- | --- | --- |
| 1 | Искусственный сдвиг якоря `cornea_to_eyeball_mm = 12.5 * r_cv[:, 2]` + привязка к подвижной радужке `IRIS[side]` | [`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py) | Полностью удалён сдвиг; якорь — жёсткий центроид контура глазницы `CONTOURS[side].mean(0)` | EVE `EyeNet-GRU`: `8.91° → 3.94°` (нативный EVE `4.01°`); `EVE_SCPT`: `7.39° → 3.81°` (нативный `3.91°`); `COLUMBIAGAZE`: `12.39° → 8.86°` |
| 2 | Наивная глубина $Z = f \cdot \text{IPD} / \text{ipd}_{\text{px}}$ без учёта перспективного сжатия при повороте головы | [`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py) | Точный дифференциал пинхол-проекции оси головы `R_head[:, 0]` | Разброс $Z$ на EVE снижен в `2.4×` (`±16.5 → ±6.8 мм`); на `COLUMBIAGAZE` (+30° yaw): `10.95° → 9.68°`, оценка $Z = 2022\text{ мм}$ при истинных $2000\text{ мм}$ |
| 3 | `COLUMBIAGAZE` использовал эвристику $f = 6221\text{ px}$ вместо реальной оптики DSLR 85 мм | [`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py), [`train_eve_peft.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/train_eve_peft.py) | Динамическое чтение `camera_K_from_exif()` из EXIF (`fx = 19169 px`) | Глубина $Z$: `688 мм → 2022 мм` (истина `2000 мм`), `EyeNet-GRU`: `9.83° → 9.31°` |
| 4 | `MPIIFACEGAZE` копировал вектор от центра лица в оба глаза ($\pm 3.5^\circ$ параллакс) | [`multisource_video_data.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/multisource_video_data.py) | Generic `target_3d_columns`: для каждого глаза луч `eye_anchor_3d - gaze_target_3d` | `MPIIFACEGAZE` zero-shot: `EyeNet-GRU 10.96° → 9.99°` (med `10.13° → 8.91°`), `EVE_SCPT 10.40° → 9.53°` |
| 5 | Якорь лица стоял на середине между глазами (обрезал нижнюю часть лица) | [`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py) | Геометрический центроид всех 478 лендмарков лица (без магических ID) | `ST-Gaze` бинокулярный zero-shot на EVE: `5.04° → 3.96°` |
| 6 | Маски `masks` оставались в сырых координатах аффинного кропа, а не в гомографии `W` | [`perspective_normalization.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/perspective_normalization.py) | `_warp_eye_contour_mask` применяет ту же `W` (`INTER_NEAREST`) | 100% попиксельное совпадение `masks_norm` и `patches_rgb` |
| 7 | `run_tier2_synthetic_test` подавал в Tier 2 сырые аффинные кропы без `W` и проецировал на экран без обратного поворота $R_{\text{norm}}^T$ | [`video_evaluation.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/video_evaluation.py) | Включена `perspective_normalization=True, camera_K=CAMERA_K` + `invert_pitchyaw(..., R_norm)` перед пересечением с экраном | Корректный 3D-луч в системе камеры для расчёта пиксельной ошибки экрана |
| 8 | `--eval-only-run-dir` переиспользовал старый `test_synthetic_own_video.csv` (`reuse_existing_synth=True`) | [`train_eve_peft.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/train_eve_peft.py) | Изменено на `reuse_existing_synth=False` | Переоценка всегда пересчитывает метрики актуальным пайплайном без устаревших CSV |
| 9 | `_raw_video_path` требовал открытый `eve_zip` до проверки локального `raw_cache_dir` | [`eve_video_training.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/eve_video_training.py) | Сначала проверяется `raw_cache_dir`, затем `eve_zip` | Полностью работает на локальном кэше видео без распаковки архива |
| 10 | **Дефект генератора UE5 в `SYNTHETIC_OWN_VIDEO`** (`build_multicam_dataset_subject.py:746-768, 883`): шейные кости `neck1+neck2` (`45%`) не вращают голову в рендере (`OLS=0.551`), строка 883 умножает на `M_cranial` вместо `M_cranial.T`, `fx` рендера `~1447 px` против `924 px` в parquet | [`SYNTHETIC_OWN_VIDEO_DEFECT_AUDIT.md`](file:///D:/ПРОФ/ВУЗ/ВКР/DATA/SYNTHETIC_OWN/SYNTHETIC_OWN_VIDEO_DEFECT_AUDIT.md), [`train_eve_peft.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/gaze_pipeline/train_eve_peft.py) | Добавлен `--exclude-sources SYNTHETIC_OWN_VIDEO` до перерендера UE5; чистая 3-источниковая смесь (`EVE + MPIIFACEGAZE + COLUMBIAGAZE`, `1/3` каждый) | Убрано отравление градиентов ошибкой `23.22°` (`r=+0.994` с `head_world_yaw`, `resid_std=0.80°`) |

Регрессионный тест [`test_tier2_zeroshot_parity.py`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/TESTS/test_tier2_zeroshot_parity.py) автоматически проверяет, что `EyeNet-GRU` Tier 2 zero-shot на нашем пайплайне совпадает с нативным EVE в пределах $\le 1.0^\circ$. Полный 5-субъектный прогон EVE (`val01..val05`, 0 шагов обучения): `EyeNet-GRU` `3.99° vs 4.30°` (бинокулярно `2.76° vs 3.04°`), `EVE_SCPT` `3.91° vs 4.27°` (бинокулярно `2.78° vs 3.08°`), `ST-Gaze` бинокулярно `2.81° vs 3.26°`.

---

## 2. Активный скомпилированный датасет (subject-disjoint TTS)

Из обучения и оценки **полностью исключены** `RT-GENE`, `Gaze360` и `SYNTHETIC_OWN_STILL`. **Временно исключён** `SYNTHETIC_OWN_VIDEO` до исправления генератора UE5 и перерендера (см. [`SYNTHETIC_OWN_VIDEO_DEFECT_AUDIT.md`](file:///D:/ПРОФ/ВУЗ/ВКР/DATA/SYNTHETIC_OWN/SYNTHETIC_OWN_VIDEO_DEFECT_AUDIT.md)). Текущее чистое обучение и тест идут на **3 реальных человеческих датасетах (`EVE`, `MPIIFACEGAZE`, `COLUMBIAGAZE`)** с равной долей `1/3` каждый. Разделение `train / val / test` строго по субъектам (пересечение субъектов $= \varnothing$).

| Источник | Тип | Субъекты (Train / Val / Test) | Train сэмплов | Уникальных видов глаз / сэмпл | Уникальных видов глаз в Train | Камера `K` |
| --- | --- | :---: | ---: | ---: | ---: | --- |
| `EVE` | Видео $T=32$, 2 камеры, 4 потока | 39 / 3 (`val01–03`) / 2 (`val04–05`) | 80,939 | 64 | 5,180,096 | Калибровка `webcam_{l,r}.h5` |
| `SYNTHETIC_OWN_VIDEO` | Видео $T=32$, 2 камеры, 4 потока | 6 / 1 / 1 | 5,580 | 64 | 357,120 | Blender `CAMERA_K` (`fx=924.4, fy=780.0`) |
| `MPIIFACEGAZE` | Фото $T=1$, 1 камера, 2 потока | 12 / 1 / 2 | 30,498 | 2 | 60,996 | Калибровка `Camera.mat` + per-eye 3D target |
| `COLUMBIAGAZE` | Фото $T=1$, 1 камера, 2 потока | 44 / 5 / 7 | 4,620 | 2 | 9,240 | EXIF оптика (`fx=19169, fy=19438`) |

Дисбаланс объёма: `EVE` больше `COLUMBIAGAZE` в `17.5×` по числу сэмплов и в `560×` по числу видов глаз, при этом `COLUMBIAGAZE` содержит больше уникальных субъектов (`44` против `39`).

Внутри каждого источника train-сэмплер сбалансирован по субъектам (`SubjectBalancedStatefulSampler`), а val и test (`test:COMPILED_BALANCED`, `4,800` строк = `1,200 × 4`) формируются стратифицированно по субъектам (`_select_subject_balanced_indices`).

---

## 3. Схемы смешивания датасетов (все варианты к проверке)

Маленькие датасеты **не отключаются в 0%** посреди обучения (обнуление приводит к catastrophic forgetting за `200–400` шагов градиентов `EVE`). Вместо этого сравниваются **4 фундаментальные схемы** на одной и той же эталонной модели (например, `EyeNet-GRU Tier 1 YOLO26s v2` и `EyeNet-GRU Tier 2` с расширенным адаптером), чтобы выбрать лучшую по объективным метрикам на `val` и `test:COMPILED_BALANCED`:

### Схема 0 — Uniform Baseline ($T = \infty$, равномерно `25% × 4`)
- **Формула:** $p_i = 1 / 4 = 0.25$ для всех $i$.
- **Поведение за 4,000 шагов (`eff_batch = 32`):** `EVE` = `0.40` эпохи, `SYNTH` = `5.73` эп., `MPII` = `1.05` эп., `COL` = `6.93` эп.
- **Гипотеза / риск:** сильное перекручивание `COLUMBIAGAZE` и `SYNTHETIC_OWN` при недопроходе `EVE`. Служит контрольной точкой.

### Схема A — Temperature-Scaled Sampling ($T = 2$)
- **Формула** (Arivazhagan et al., 2019; T5; mBERT):
  $$p_i = \frac{N_i^{1/T}}{\sum_{j=1}^{4} N_j^{1/T}}, \qquad T = 2$$
- **Точные доли (по числу сэмплов $N_i$):** `EVE 47.3%`, `MPIIFACEGAZE 29.0%`, `SYNTHETIC_OWN 12.4%`, `COLUMBIAGAZE 11.3%`.
- **Поведение за 1 полную эпоху `EVE` (~5,350 шагов при `eff_batch = 32`):** `EVE` = `1.00` эп., `MPII` = `1.63` эп., `SYNTH` = `3.81` эп., `COL` = `4.19` эп.
- **Зачем проверяем:** один параметр $T$ без ручных весов; даёт `EVE` почти половину шагов и уменьшает кратность повторов `COLUMBIAGAZE` почти вдвое относительно Uniform.
- Дополнительно проверяется $T = 3$ (`39.7% / 28.7% / 16.3% / 15.3%`), если $T = 2$ просядет на `COLUMBIAGAZE`.

### Схема B — 2-Stage Curriculum (Large-Corpus Pretrain $\to$ Balanced Multi-Domain Fine-Tuning)
- **Этап 1 (сходимость базовых признаков):** обучение со схемой $T = 2$ (или `EVE + SYNTH`) с базовым LR до прохождения $\ge 1$ эпохи `EVE` и выхода macro-val на плато.
- **Этап 2 (выравнивание доменов):** продолжение с лучшего чекпоинта Этапа 1 при пониженном LR (`0.2 × base_lr`) на равномерной смеси (`25% × 4`) до early stopping по macro-val.
- **Зачем проверяем:** исключает запоминание маленьких датасетов на длинном начальном спуске и балансирует все 4 домена в финале.

### Схема C — Dynamic Group DRO / Val-Error Reweighting с полом повтора ($w_{\min}$)
- **Формула** (Sagawa et al., 2020; DoReMi, Xie et al., NeurIPS 2023):
  - Старт: $w_i^{(0)} = p_i(T=2)$.
  - На каждой валидации $k$ вычисляется средняя угловая ошибка по каждому источнику $e_i^{(k)}$ (нормированная $z_i^{(k)} = e_i^{(k)} / \frac{1}{4}\sum_j e_j^{(k)}$):
    $$\tilde{w}_i^{(k+1)} = w_i^{(k)} \cdot \exp\big(\eta \cdot (z_i^{(k)} - 1)\big), \qquad \eta = 0.25$$
  - Проекция на симплекс с ненулевым полом повтора (**replay floor**):
    $$w_i^{(k+1)} \ge w_{\min} = 0.08, \qquad \sum_{i=1}^{4} w_i^{(k+1)} = 1$$
- **Зачем проверяем:** автоматически снижает долю источников, где валидация уже сошлась (или перешла в переобучение), но гарантирует не менее `8%` шагов повтора против catastrophic forgetting.

---

## 4. Модели, тиры и архитектуры адаптеров (что и почему тестируем)

Полная послойная спецификация, тензорные формы из реальных forward-хуков и точные позиции всех адаптеров вынесены в отдельный ноутбук [`model_architectures_and_dataflow_review.ipynb`](file:///D:/ПРОФ/ВУЗ/ВКР/mvp/notebooks/training/model_architectures_and_dataflow_review.ipynb).

### Tier 2 — Авторы EVE (предобученные gaze-веса, бэкбон 100% заморожен)

*Проблема старой конфигурации:* в `EyeNet-GRU` / `ST-Gaze` / `EVE_SCPT` обучалось всего `2K–13K` параметров (`0.02%–0.07%` — одна LoRA на одном слое головы). Этого недостаточно для переноса между EVE, MPIIFaceGaze, ColumbiaGaze и CGI.

*Что проверяем:*
1. **Zero-shot эталон (0 шагов обучения)** на исправленной геометрии `v2_rigid_contour_foreshort` — фиксируется как нижняя граница регрессии на EVE (`EyeNet-GRU`, `HDU_CS / EVE_SCPT`, `ST-Gaze`, `ST-Gaze + SCPT`).
2. **Tier 2 с zero-initialized адаптерами (`v2_peft`):**
   - `ConvResidualAdapter2D` (zero-init на выходной проекции) после замороженного энкодера + адаптация проекционных слоёв/головы (~`3%–8%` параметров). На шаге 0 модель математически тождественна авторскому чекпоинту (`3.8°–3.9°` на EVE), но получает ёмкость для адаптации под новые домены.
3. **Cross-View Stereo Fusion (`CrossViewFusionAdapter`, `after_gru`, `d=64/128`):**
   - Проверка прироста от явного обмена признаками между левой/правой камерами и обоими глазами в `EyeNet-GRU`, `ST-Gaze`, `HDU_CS / EVE_SCPT`, `ST-Gaze + SCPT`.

### Tier 1 — Предобученные Vision-бэкбоны (100% замороженный бэкбон + пространственно-временные адаптеры)

| Модель | Бэкбон | `T` | Лицо | Обучаемая часть | Зачем тестируем |
| --- | --- | :-: | :-: | --- | --- |
| `EyeNet-GRU` (`v2`) | `yolo26n` | 32 | Нет | Multi-scale P3/P4/P5 `ConvResidualAdapter2D` + `SpatialGridProjection` (2×2 avg + max) + `GRU` + `VideoTemporalAdapter` (`1.28M`, 33.1%) | Самая быстрая лёгкая модель для реального времени |
| `EyeNet-GRU` (`v2`) | `yolo26s` | 32 | Нет | То же (`2.38M`, 19.2%) | Баланс скорость / ёмкость (проверка, что при полном обучении строго обходит `yolo26n`) |
| `EyeNet-GRU` (`v2`) | `convnext_tiny` | 32 | Нет | `ConvResidualAdapter2D` + `SpatialGridProjection` + `GRU` + `VideoTemporalAdapter` (`2.50M`, 8.3%) | Сильный современный CNN-бэкбон с крупными рецептивными полями |
| `EyeTAG` | `resnet18` | 48 | Да | Frozen eye/face ResNet18 + trainable temporal transformer (`2.82M`, 11.2%) | Длинное окно $T=48$ + внимание по времени и лицу |
| `DGAGaze` | `resnet18` | 8 | Нет | Расширенный `ConvResidualAdapter2D` + `GeometryAwareAlignment` + `DSDA` + `STAGE_MLP` (старый адаптер `2.5K` параметров был узким горлышком) | Короткое окно $T=8$, геометрическое выравнивание между кадрами |
| `STAGE` | `resnet18` | 7 | Нет | Frozen stem + `ConvResidualAdapter2D` + `Proposed_SAM` + `LSTM` (`6.95M`, 71.4%) | Пространственно-временная карта внимания на коротком окне $T=7$ |

---

## 5. Протокол обучения, Early Stopping и чекпоинты

- **Оптимизатор и расписание LR:** `AdamW`, `weight_decay = 1e-4`, `ReduceLROnPlateau(mode='min', factor=0.5, patience=3, min_lr=1e-6)` по `val_macro_deg`.
- **Аугментации:** проверенный 23-операторный фотометрический набор (без геометрических искажений, меняющих направление взгляда), применяемый ко всем 4 источникам на train (включая согласованную аугментацию `faces`). На val/test аугментации выключены.
- **Эффективный размер батча:** `eff_batch = 32` (через gradient accumulation при `batch_size = 4`, `accum = 8`).
- **Валидация и Early Stopping:**
  - Замер каждые `250` шагов оптимизатора на субъектно-сбалансированной val-выборке по всем 4 источникам.
  - Целевая метрика ES: `val_macro_deg = (val_EVE + val_SYNTH + val_MPII + val_COL) / 4`.
  - Критерий остановки: `patience = 8` валидаций подряд (`2,000` шагов) без улучшения $\ge 0.05^\circ$; потолок шагов `>= 12,000` (достаточно для $\ge 2$ полных эпох `EVE` при $T=2$, чтобы полностью исключить недообучение).
- **Сохранение прогресса:** автосохранение `latest_resume.pt` каждые **15 реальных минут** (watchdog) + сохранение `best_model.pt` при каждом новом минимуме `val_macro_deg`.
- **Логирование:** CSV-трейсы шагов и валидаций + `[year:month:day:hour:minute:second] [file] [ram] [vram]` лог в папку прогона.

---

## 6. Протокол оценки, пороги качества и публикация в Google Sheets

- **Единый финальный бенчмарк:** `test:COMPILED_BALANCED` — строго subject-disjoint test-выборка (`4,800` строк = `1,200` на каждый из 4 источников, стратифицированно по субъектам).
- **Обязательные экспортируемые метрики (только из кода $\to$ CSV $\to$ Google Sheets):**
  - Общие: `Mean°`, `Median°`, `P90°`, `R²`, скорость инференса (`ms/window`, `FPS`), число обучаемых / общих параметров.
  - Разбивка по каждому домену: `EVE°`, `SYNTHETIC_OWN°`, `MPIIFACEGAZE°`, `COLUMBIAGAZE°`.
- **Диагностические пороги (красные флаги):**
  - Если `EVE` у Tier 2 модели после обучения хуже `4.5°` (или хуже собственного zero-shot) — стоп и диагностика деградации/переобучения.
  - Если `yolo26s` хуже `yolo26n` — проверка недообучения / LR.
  - Если разрыв между лучшей и худшей схемой смешивания $> 0.5^\circ$ на `macro_test` — масштабируем на остальные архитектуры только победившую схему.

---

## 7. Порядок запуска (Roadmap)

1. **Этап 0 (завершён до записи на SSD):** полный аудит геометрии, EXIF `K`, 3D-параллакса MPII, масок `masks_norm`, `ST-Gaze` бинокулярного лосса; регрессионный тест `test_tier2_zeroshot_parity.py`; вычитка ноутбуков архитектур и агностического инференса.
2. **Этап 1 (после твоего подтверждения):** однократная чистая пересборка `DATA/TRAINING_CACHE` с ключом `v2_rigid_contour_foreshort` (с удалением устаревшего багованного кеша, чтобы не дублировать место на диске).
3. **Этап 2 (эксперимент по схемам смешивания):** прогон Схем `0 / A / B / C` на эталонной паре моделей (`EyeNet-GRU Tier 1 yolo26s` и `EyeNet-GRU Tier 2`) до полного Early Stopping; выбор лучшей схемы смешивания по данным CSV.
4. **Этап 3 (полная матрица моделей):** обучение всех оставшихся моделей Tier 2 (`EyeNet-GRU`, `EyeNet-GRU + CV`, `HDU_CS / EVE_SCPT`, `ST-Gaze`, `ST-Gaze + SCPT`) и Tier 1 (`yolo26n`, `yolo26s`, `convnext_tiny`, `EyeTAG`, `DGAGaze`, `STAGE`) по победившей схеме до полного Early Stopping.
5. **Этап 4:** финальная оценка всех моделей через `AgnosticGazePipeline` на `test:COMPILED_BALANCED`, выгрузка всех метрик в Google Sheets и фиксация результатов в отчёте.
