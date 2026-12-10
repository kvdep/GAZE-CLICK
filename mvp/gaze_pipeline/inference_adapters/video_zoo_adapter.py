"""Standalone black-box inference adapter for any model supported by video_model_zoo."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gaze_pipeline.inference_adapters.base import (
    AdapterBufferSpec,
    GazeInferenceAdapter,
    angles_to_vector_output,
)
from gaze_pipeline.video_model_zoo import build_video_gaze_model, model_requires_faces


class VideoZooInferenceAdapter(GazeInferenceAdapter):
    """Black-box adapter wrapping any video_model_zoo model or saved training checkpoint."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        model_name: str = "HDU_CS / EVE_SCPT",
        tier: int = 2,
        backbone_name: str = "resnet18",
        adapter_mode: str = "v2",
        rank: int = 32,
        alpha: float = 32.0,
        cross_view_placement: str = "none",
        cross_view_adapter_dim: int = 64,
        cross_view_fusion_type: str = "mlp",
        window_length: int = 32,
        num_streams: int = 4,
        device: str | torch.device | None = None,
    ) -> None:
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg: dict = {}
        state = None
        if checkpoint_path is not None:
            ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
            if isinstance(ckpt, dict) and "model" in ckpt:
                cfg = dict(ckpt.get("config", {}))
                state = ckpt["model"]
            else:
                state = ckpt

        resolved_name = str(cfg.get("model_name", model_name))
        resolved_tier = int(cfg.get("tier", tier))
        resolved_window = int(cfg.get("window_length", window_length))
        self._requires_faces = bool(model_requires_faces(resolved_name))
        self._spec = AdapterBufferSpec(
            window_length=resolved_window,
            num_streams=int(num_streams),
            crop_size=(128, 128),
            requires_faces=self._requires_faces,
            model_label=f"{resolved_name}[T{resolved_tier}]",
        )
        self._model = build_video_gaze_model(
            resolved_name,
            resolved_tier,
            rank=int(cfg.get("rank", rank)),
            alpha=float(cfg.get("alpha", alpha)),
            backbone_name=str(cfg.get("backbone_name", backbone_name)),
            adapter_mode=str(cfg.get("adapter_mode", adapter_mode)),
            cross_view_placement=str(cfg.get("cross_view_placement", cross_view_placement)),
            cross_view_adapter_dim=int(cfg.get("cross_view_adapter_dim", cross_view_adapter_dim)),
            cross_view_fusion_type=str(cfg.get("cross_view_fusion_type", cross_view_fusion_type)),
            window_length=resolved_window,
        )
        if state is not None:
            self._model.load_state_dict(state, strict=True)
        self._model.to(self._device).eval()

    @property
    def buffer_spec(self) -> AdapterBufferSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        return self._device

    @torch.inference_mode()
    def predict_buffer(self, buffer_tensors: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        images = buffer_tensors["images"].to(self._device)
        head_angles = buffer_tensors["head_angles"].to(self._device)
        if self._requires_faces:
            faces = buffer_tensors.get("faces")
            if faces is None:
                raise ValueError(f"{self._spec.model_label} requires 'faces' in buffer_tensors")
            pred_angles = self._model(images, head_angles, faces=faces.to(self._device))
        else:
            pred_angles = self._model(images, head_angles)
        return angles_to_vector_output(pred_angles, buffer_tensors.get("norm_rotations"))


def create_adapter(**kwargs) -> GazeInferenceAdapter:
    """Standard plugin factory called by load_inference_adapter(adapter_path, **kwargs)."""
    return VideoZooInferenceAdapter(**kwargs)
