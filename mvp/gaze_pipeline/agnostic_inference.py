"""Model-agnostic end-to-end gaze inference pipeline using encapsulated black-box adapters.

Zero hardcoded model names, architecture branches, or model-specific imports exist in this file.
Any model is plugged in solely via ``adapter_path`` (path to a standalone adapter script).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .inference_adapters.base import GazeInferenceAdapter, load_inference_adapter
from .perspective_normalization import normalize_frame_perspective
from .ring_buffer import StereoRingBuffer
from .vision import FaceFrameUnavailableError


class AgnosticGazePipeline:
    """Raw camera frames -> MediaPipe -> W-normalization -> RingBuffer -> Black-box Adapter -> 3D vectors."""

    def __init__(
        self,
        *,
        extractor: Any,
        adapter_path: str | Path,
        adapter_kwargs: dict[str, Any] | None = None,
        camera_Ks: Sequence[np.ndarray | None] | None = None,
        perspective_normalization: bool = True,
    ) -> None:
        self.extractor = extractor
        self.adapter_path = Path(adapter_path).expanduser().resolve()
        self.adapter: GazeInferenceAdapter = load_inference_adapter(
            self.adapter_path, **(adapter_kwargs or {}),
        )
        self.perspective_normalization = bool(perspective_normalization)
        spec = self.adapter.buffer_spec
        self.num_cameras = spec.num_streams // 2
        if camera_Ks is not None and len(camera_Ks) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} camera_K entries, got {len(camera_Ks)}")
        self.camera_Ks = tuple(camera_Ks) if camera_Ks is not None else tuple(None for _ in range(self.num_cameras))
        self.ring_buffer = StereoRingBuffer(
            capacity=spec.window_length,
            num_streams=spec.num_streams,
            crop_size=spec.crop_size,
            include_faces=spec.requires_faces,
        )

    def reset(self) -> None:
        """Clear temporal ring buffer state."""
        self.ring_buffer.clear()

    def _preprocess_single_camera(
        self,
        bgr_frame: np.ndarray,
        camera_K: np.ndarray | None,
    ) -> dict[str, Any]:
        """Extract rigid perspective-normalized eye/face crops and R_norm for one camera frame."""
        crop_h, crop_w = self.adapter.buffer_spec.crop_size
        need_face = self.adapter.buffer_spec.requires_faces
        try:
            view = self.extractor(bgr_frame)
            if view.get("head_angles_rad") is None:
                raise FaceFrameUnavailableError("MediaPipe did not return head pose")
            if self.perspective_normalization and view.get("head_rotation_cv") is None:
                raise FaceFrameUnavailableError("MediaPipe did not return head rotation matrix")
        except FaceFrameUnavailableError:
            return {
                "valid": False,
                "eye_patches": np.zeros((2, crop_h, crop_w, 3), dtype=np.uint8),
                "head_angles": np.zeros((2, 2), dtype=np.float32),
                "r_norms": np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy(),
                "face_patch": np.zeros((crop_h, crop_w, 3), dtype=np.uint8) if need_face else None,
            }

        if self.perspective_normalization:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            persp = normalize_frame_perspective(
                rgb,
                view["landmarks_px"],
                view["head_rotation_cv"],
                camera_K=camera_K,
                output_size=(crop_h, crop_w),
                include_face=need_face,
            )
            return {
                "valid": True,
                "eye_patches": persp["patches_rgb"],
                "head_angles": persp["head_angles_norm"].astype(np.float32),
                "r_norms": persp["R_norm"].astype(np.float32),
                "face_patch": persp.get("face_rgb") if need_face else None,
            }

        return {
            "valid": True,
            "eye_patches": view["patches"][..., :3],
            "head_angles": np.broadcast_to(view["head_angles_rad"], (2, 2)).astype(np.float32).copy(),
            "r_norms": np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy(),
            "face_patch": view["face_patch"] if need_face else None,
        }

    def push_frames(
        self,
        bgr_frames: Sequence[np.ndarray],
        *,
        timestamp_sec: float | None = None,
        camera_Ks: Sequence[np.ndarray | None] | None = None,
    ) -> dict[str, Any]:
        """Preprocess synchronized camera frames and append one timestep to the ring buffer."""
        if len(bgr_frames) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} synchronized camera frames, got {len(bgr_frames)}")
        ks = self.camera_Ks if camera_Ks is None else camera_Ks
        if len(ks) != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} camera_K matrices, got {len(ks)}")

        per_cam = [self._preprocess_single_camera(frame, K) for frame, K in zip(bgr_frames, ks)]
        eye_crops = np.concatenate([c["eye_patches"] for c in per_cam], axis=0)
        head_angles = np.concatenate([c["head_angles"] for c in per_cam], axis=0)
        r_norms = np.concatenate([c["r_norms"] for c in per_cam], axis=0)
        faces = (
            np.stack([c["face_patch"] for c in per_cam], axis=0)
            if self.adapter.buffer_spec.requires_faces
            else None
        )
        self.ring_buffer.push(
            eye_crops,
            head_angles,
            faces_rgb=faces,
            timestamp_sec=timestamp_sec,
            norm_rotations=r_norms,
        )
        return {
            "filled": len(self.ring_buffer),
            "capacity": self.ring_buffer.capacity,
            "is_full": self.ring_buffer.is_full,
            "camera_valid": [bool(c["valid"]) for c in per_cam],
        }

    def predict(self, *, require_full: bool = True) -> dict[str, np.ndarray]:
        """Feed ring-buffer tensors into the black-box adapter and return 3D gaze vectors."""
        tensors = self.ring_buffer.to_model_tensors(
            device=self.adapter.device,
            require_full=require_full,
        )
        return self.adapter.predict_buffer(tensors)

    def step(
        self,
        bgr_frames: Sequence[np.ndarray],
        *,
        timestamp_sec: float | None = None,
        camera_Ks: Sequence[np.ndarray | None] | None = None,
        require_full: bool = True,
    ) -> dict[str, Any]:
        """Push one synchronized stereo frame pair and return 3D gaze vectors once ready."""
        status = self.push_frames(bgr_frames, timestamp_sec=timestamp_sec, camera_Ks=camera_Ks)
        if require_full and not status["is_full"]:
            status["prediction"] = None
            return status
        status["prediction"] = self.predict(require_full=require_full)
        return status
