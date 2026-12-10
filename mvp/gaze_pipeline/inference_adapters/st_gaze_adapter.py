"""Standalone black-box inference adapter for ST-Gaze (eye + face temporal streams)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from gaze_pipeline.inference_adapters.base import (
    AdapterBufferSpec,
    GazeInferenceAdapter,
    angles_to_vector_output,
)
from gaze_pipeline.st_gaze_training import load_st_gaze_author_checkpoint
from gaze_pipeline.video_model_zoo import DEFAULT_ST_GAZE_WEIGHTS, build_video_gaze_model


class STGazeInferenceAdapter(GazeInferenceAdapter):
    """Black-box adapter wrapping ST-Gaze (declares requires_faces=True automatically)."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        author_weights: str | Path = DEFAULT_ST_GAZE_WEIGHTS,
        tier: int = 2,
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
        self._spec = AdapterBufferSpec(
            window_length=int(window_length),
            num_streams=int(num_streams),
            crop_size=(128, 128),
            requires_faces=True,
            model_label=(
                f"ST-Gaze[{Path(checkpoint_path).name}]"
                if checkpoint_path is not None
                else f"ST-Gaze[author:{Path(author_weights).name}]"
            ),
        )
        if checkpoint_path is None:
            self._model = load_st_gaze_author_checkpoint(author_weights)
        else:
            ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
            cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            self._model = build_video_gaze_model(
                cfg.get("model_name", "ST-Gaze"),
                int(cfg.get("tier", tier)),
                rank=int(cfg.get("rank", rank)),
                alpha=float(cfg.get("alpha", alpha)),
                cross_view_placement=str(cfg.get("cross_view_placement", cross_view_placement)),
                cross_view_adapter_dim=int(cfg.get("cross_view_adapter_dim", cross_view_adapter_dim)),
                cross_view_fusion_type=str(cfg.get("cross_view_fusion_type", cross_view_fusion_type)),
                window_length=int(window_length),
            )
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
        faces = buffer_tensors.get("faces")
        if faces is None:
            raise ValueError("STGazeInferenceAdapter requires 'faces' in buffer_tensors")
        pred_angles = self._model(images, head_angles, faces=faces.to(self._device))
        return angles_to_vector_output(pred_angles, buffer_tensors.get("norm_rotations"))


def create_adapter(**kwargs) -> GazeInferenceAdapter:
    """Standard plugin factory called by load_inference_adapter(adapter_path, **kwargs)."""
    return STGazeInferenceAdapter(**kwargs)
