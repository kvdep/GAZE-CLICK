"""Black-box inference adapter contract and dynamic file-based loader."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class AdapterBufferSpec:
    """Buffer geometry declared by an inference adapter so the pipeline stays model-agnostic."""

    window_length: int
    num_streams: int = 4
    crop_size: tuple[int, int] = (128, 128)
    requires_faces: bool = False
    model_label: str = "unnamed_adapter"

    def __post_init__(self) -> None:
        if self.window_length < 1:
            raise ValueError("window_length must be positive")
        if self.num_streams not in (2, 4):
            raise ValueError("num_streams must be 2 or 4")
        if len(self.crop_size) != 2 or min(self.crop_size) < 1:
            raise ValueError("crop_size must be a positive (H, W) tuple")


def pitchyaw_to_unit_vectors_np(pitch_yaw: np.ndarray) -> np.ndarray:
    """Convert EVE-convention (pitch, yaw) radians into unit 3D reverse-ray vectors (..., 3)."""
    arr = np.asarray(pitch_yaw, dtype=np.float64)
    pitch = arr[..., 0]
    yaw = arr[..., 1]
    vec = np.stack(
        (np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)),
        axis=-1,
    )
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return (vec / np.clip(norm, 1e-9, None)).astype(np.float32)


def angles_to_vector_output(
    pred_angles_norm: torch.Tensor,
    norm_rotations: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Convert (1, T, S, 2) normalized angle predictions into camera-space 3D gaze vectors.

    Why: the model predicts in the roll-free virtual camera frame defined by R_norm;
    applying R_norm^T maps each 3D vector cleanly back to the physical camera frame.
    """
    if pred_angles_norm.ndim != 4 or pred_angles_norm.shape[0] != 1 or pred_angles_norm.shape[-1] != 2:
        raise ValueError(f"Expected pred_angles_norm shape (1, T, S, 2), got {tuple(pred_angles_norm.shape)}")
    seq_angles = pred_angles_norm[0].detach().cpu().numpy().astype(np.float32)  # (T, S, 2)
    seq_vec_norm = pitchyaw_to_unit_vectors_np(seq_angles)  # (T, S, 3)

    if norm_rotations is not None:
        rots = norm_rotations[0].detach().cpu().numpy().astype(np.float64)  # (T, S, 3, 3)
        if rots.shape[:2] != seq_vec_norm.shape[:2] or rots.shape[2:] != (3, 3):
            raise ValueError(f"norm_rotations shape {rots.shape} does not match predictions {seq_vec_norm.shape[:2]}")
        # R_norm maps raw camera -> normalized camera, so R_norm^T maps normalized -> raw camera.
        seq_vec_cam = np.einsum("tsji,tsj->tsi", rots, seq_vec_norm.astype(np.float64))
        norms = np.linalg.norm(seq_vec_cam, axis=-1, keepdims=True)
        seq_vec_cam = (seq_vec_cam / np.clip(norms, 1e-9, None)).astype(np.float32)
    else:
        seq_vec_cam = seq_vec_norm.copy()

    return {
        "gaze_angles_norm_rad": seq_angles[-1],
        "gaze_vectors_norm": seq_vec_norm[-1],
        "gaze_vectors_cam": seq_vec_cam[-1],
        "sequence_angles_norm_rad": seq_angles,
        "sequence_vectors_norm": seq_vec_norm,
        "sequence_vectors_cam": seq_vec_cam,
    }


class GazeInferenceAdapter(ABC):
    """Encapsulated black-box model interface: ring-buffer tensors in, 3D gaze vectors out."""

    @property
    @abstractmethod
    def buffer_spec(self) -> AdapterBufferSpec:
        """Declare required temporal window, stream count, crop size, and face-stream flag."""

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @abstractmethod
    def predict_buffer(self, buffer_tensors: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """Run forward inference on a ring-buffer tensor dict and return 3D gaze vectors."""


def load_inference_adapter(
    adapter_path: str | Path,
    **adapter_kwargs: Any,
) -> GazeInferenceAdapter:
    """Dynamically load any standalone adapter script by path and call its create_adapter factory.

    Why: keeps the inference pipeline 100% model-agnostic without hardcoded architecture names
    or conditional imports; switching models only requires passing a different adapter_path kwarg.
    """
    path = Path(adapter_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Inference adapter script not found: {path}")

    path_hash = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    module_name = f"_gaze_inference_adapter_{path.stem}_{path_hash}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot build module spec for adapter script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    factory = getattr(module, "create_adapter", None)
    if not callable(factory):
        raise AttributeError(
            f"Adapter script {path} must define a callable create_adapter(**kwargs) factory"
        )
    adapter = factory(**adapter_kwargs)
    if not isinstance(adapter, GazeInferenceAdapter):
        raise TypeError(
            f"create_adapter() in {path} must return a GazeInferenceAdapter, got {type(adapter).__name__}"
        )
    return adapter
