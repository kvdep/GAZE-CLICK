# `mvp/notebooks/inference/`

Эта папка хранит **только** ноутбуки проверки и запуска инференса моделей оценки направления взгляда.
Обучающие ноутбуки, временные кэши, веса и сырые данные хранить здесь запрещено (для них используются `mvp/notebooks/training/`, `DATA/TRAINING_CACHE/` и `mvp/models/`).

## Содержимое

- [`agnostic_gaze_inference_pipeline.ipynb`](agnostic_gaze_inference_pipeline.ipynb) — сквозной model-agnostic пайплайн инференса ([`AgnosticGazePipeline`](../../gaze_pipeline/agnostic_inference.py)) с динамической загрузкой адаптеров через `adapter_path`, AST-проверкой отсутствия хардкода моделей и визуальными доказательствами (стерео-кадры, кропы `W`, 3D-лучи взгляда GT vs модели, H.264 видео).
- [`model_inference_and_real_video_eval.ipynb`](model_inference_and_real_video_eval.ipynb) — инференс Tier 2 моделей на отложенном тесте (`RUN_TIER2_TEST_INFERENCE = False`) и готовый слот запуска всех адаптеров на реальном стерео-видео пользователя (`RUN_REAL_VIDEO_INFERENCE = False`).
- [`tier2_normalization_review.ipynb`](tier2_normalization_review.ipynb) — парное сравнение авторской перспективной нормализации EVE с нашим пайплайном MediaPipe + `W`.
- [`realtime_ring_buffer_inference.ipynb`](realtime_ring_buffer_inference.ipynb) — проверка кольцевого буфера [`StereoRingBuffer`](../../gaze_pipeline/ring_buffer.py) в пошаговом real-time режиме.
