# `mvp/notebooks/training/`

Эта папка хранит **только** ноутбуки подготовки обучения, архитектурного аудита, аудита данных и проверок тренировочного цикла.
Ноутбуки инференса, временные файлы и веса хранить здесь запрещено (для инференса используется `mvp/notebooks/inference/`, для кэша обучения — `DATA/TRAINING_CACHE/`).

## Содержимое

- [`video_gaze_peft_training.ipynb`](video_gaze_peft_training.ipynb) — сквозной обзор данных (4 активных датасета: `EVE`, `SYNTHETIC_OWN_VIDEO`, `MPIIFACEGAZE`, `COLUMBIAGAZE`), subject-disjoint split, перспективной нормализации `v2_rigid_contour_foreshort`, живых аугментаций, сэмплера и ранней остановки.
- [`model_architectures_and_dataflow_review.ipynb`](model_architectures_and_dataflow_review.ipynb) — полный разбор пути тензоров, послойные forward-hook таблицы и интерактивные векторные SVG-схемы (zoom/pan/drag/resize) всех моделей Tier 2 и Tier 1, а также 5-субъектный zero-shot parity бенчмарк на EVE `val01..val05`.
- [`cross_view_fusion_adapter_experiments.ipynb`](cross_view_fusion_adapter_experiments.ipynb) — анализ cross-view адаптеров между 4 стерео-потоками глаз.
- [`checkpoint_resume_review.ipynb`](checkpoint_resume_review.ipynb) — проверка сохранения и возобновления чекпоинтов обучения.
- [`gpu_training_capacity_review.ipynb`](gpu_training_capacity_review.ipynb) — аудит пропускной способности и VRAM для разных конфигураций батчей и моделей.
- [`head_pose_training_audit.ipynb`](head_pose_training_audit.ipynb) — аудит согласованности углов головы `head_angles` между датасетами.
