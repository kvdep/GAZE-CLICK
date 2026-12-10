# `mvp/gaze_pipeline/inference_adapters/`

Эта папка хранит **только** инкапсулированные адаптеры инференса моделей (плагины для [`AgnosticGazePipeline`](../agnostic_inference.py)).
Логика предобработки камер, обучения, кэширования и визуализации здесь запрещена.

## Контракт адаптера

Каждый файл `*_adapter.py` обязан определять фабрику `create_adapter(**kwargs) -> GazeInferenceAdapter` (базовый контракт — [`base.py`](base.py)):

1. `buffer_spec` $\to$ `AdapterBufferSpec(window_length, num_streams, crop_size, requires_faces, model_label)` — сообщает кольцевому буферу размер окна и нужен ли кроп лица.
2. `predict_buffer(buffer_tensors)` $\to$ словарь с единичными 3D-векторами взгляда в нормализованной и исходной камере (`gaze_vectors_norm`, `gaze_vectors_cam`, `sequence_vectors_norm`, `sequence_vectors_cam`, `gaze_angles_norm_rad`, `sequence_angles_norm_rad`).

## Содержимое

- [`base.py`](base.py) — `AdapterBufferSpec`, абстрактный класс `GazeInferenceAdapter`, динамический загрузчик `load_inference_adapter(adapter_path, **kwargs)`.
- [`eyenet_gru_adapter.py`](eyenet_gru_adapter.py) — адаптер для `EyeNet-GRU` (Tier 2 author / PEFT checkpoint).
- [`st_gaze_adapter.py`](st_gaze_adapter.py) — адаптер для `ST-Gaze` (Tier 2 author / PEFT checkpoint, `requires_faces=True`).
- [`video_zoo_adapter.py`](video_zoo_adapter.py) — адаптер для моделей зоопарка (`HDU_CS / EVE_SCPT`, `ST-Gaze + SCPT`, `DGA-Gaze`, Tier 1/2).
