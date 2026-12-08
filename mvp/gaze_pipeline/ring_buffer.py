"""Fixed-length temporal ring buffer for synchronized dual-camera eye/face streams."""
from __future__ import annotations

from collections import deque
import numpy as np
import torch


class StereoRingBuffer:
    """Maintain a rolling buffer of T dual-camera frames (S=4 eye crops, optional faces/head pose).

    Stream order is fixed as:
    0: (cam_left, eye_left)
    1: (cam_left, eye_right)
    2: (cam_right, eye_left)
    3: (cam_right, eye_right)
    """

    STREAM_LABELS = (
        "cam_left / eye_left",
        "cam_left / eye_right",
        "cam_right / eye_left",
        "cam_right / eye_right",
    )

    def __init__(
        self,
        capacity: int = 32,
        num_streams: int = 4,
        crop_size: tuple[int, int] = (128, 128),
        include_faces: bool = True,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if num_streams not in (2, 4):
            raise ValueError("num_streams must be 2 or 4")
        self.capacity = int(capacity)
        self.num_streams = int(num_streams)
        self.crop_height, self.crop_width = int(crop_size[0]), int(crop_size[1])
        self.include_faces = bool(include_faces)
        self._frames: deque[dict[str, np.ndarray]] = deque(maxlen=self.capacity)
        self.total_pushed = 0

    def clear(self) -> None:
        self._frames.clear()
        self.total_pushed = 0

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def is_full(self) -> bool:
        return len(self._frames) == self.capacity

    def push(
        self,
        eye_crops_rgb: np.ndarray,
        head_angles_rad: np.ndarray,
        *,
        faces_rgb: np.ndarray | None = None,
        timestamp_sec: float | None = None,
        norm_rotations: np.ndarray | None = None,
    ) -> None:
        """Append one synchronized timestep of shape (S, H, W, 3) uint8 to the ring buffer."""
        crops = np.asarray(eye_crops_rgb)
        if crops.shape != (self.num_streams, self.crop_height, self.crop_width, 3):
            raise ValueError(
                f"expected eye_crops_rgb shape {(self.num_streams, self.crop_height, self.crop_width, 3)}, got {crops.shape}"
            )
        head = np.asarray(head_angles_rad, dtype=np.float32)
        if head.shape != (self.num_streams, 2):
            raise ValueError(f"expected head_angles_rad shape {(self.num_streams, 2)}, got {head.shape}")

        entry: dict[str, np.ndarray] = {
            "crops_uint8": crops.astype(np.uint8, copy=True),
            "head_angles": head.copy(),
            "timestamp_sec": np.array(
                np.nan if timestamp_sec is None else float(timestamp_sec), dtype=np.float64,
            ),
        }
        if self.include_faces:
            num_cams = self.num_streams // 2
            if faces_rgb is None:
                raise ValueError("faces_rgb is required when include_faces=True")
            faces = np.asarray(faces_rgb)
            if faces.shape != (num_cams, self.crop_height, self.crop_width, 3):
                raise ValueError(
                    f"expected faces_rgb shape {(num_cams, self.crop_height, self.crop_width, 3)}, got {faces.shape}"
                )
            entry["faces_uint8"] = faces.astype(np.uint8, copy=True)
        if norm_rotations is not None:
            rots = np.asarray(norm_rotations, dtype=np.float32)
            if rots.shape != (self.num_streams, 3, 3):
                raise ValueError(f"expected norm_rotations shape {(self.num_streams, 3, 3)}, got {rots.shape}")
            entry["norm_rotations"] = rots.copy()

        self._frames.append(entry)
        self.total_pushed += 1

    def to_model_tensors(
        self,
        *,
        device: str | torch.device = "cpu",
        require_full: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return model-ready batch-1 tensors normalized to float32 [-1, 1]."""
        if require_full and not self.is_full:
            raise RuntimeError(
                f"ring buffer holds {len(self._frames)}/{self.capacity} frames; wait until filled"
            )
        if not self._frames:
            raise RuntimeError("ring buffer is empty")
        crops = np.stack([f["crops_uint8"] for f in self._frames], axis=0)
        images_f32 = crops.transpose(0, 1, 4, 2, 3).astype(np.float32) * (2.0 / 255.0) - 1.0
        heads = np.stack([f["head_angles"] for f in self._frames], axis=0)
        result: dict[str, torch.Tensor] = {
            "images": torch.from_numpy(images_f32).unsqueeze(0).to(device),
            "head_angles": torch.from_numpy(heads).unsqueeze(0).to(device),
        }
        if self.include_faces:
            faces = np.stack([f["faces_uint8"] for f in self._frames], axis=0)
            faces_f32 = faces.transpose(0, 1, 4, 2, 3).astype(np.float32) * (2.0 / 255.0) - 1.0
            result["faces"] = torch.from_numpy(faces_f32).unsqueeze(0).to(device)
        if "norm_rotations" in self._frames[0]:
            rots = np.stack([f["norm_rotations"] for f in self._frames], axis=0)
            result["norm_rotations"] = torch.from_numpy(rots).unsqueeze(0).to(device)
        return result

    def memory_stats(self) -> dict[str, object]:
        """Report exact shape, resolution, crop count, and byte footprint of the model tensor."""
        t = len(self._frames)
        images_shape = (1, t, self.num_streams, 3, self.crop_height, self.crop_width)
        faces_shape = (1, t, self.num_streams // 2, 3, self.crop_height, self.crop_width) if self.include_faces else None
        images_bytes = int(np.prod(images_shape) * 4)
        faces_bytes = int(np.prod(faces_shape) * 4) if faces_shape is not None else 0
        head_bytes = int(t * self.num_streams * 2 * 4)
        return {
            "capacity_frames": self.capacity,
            "filled_frames": t,
            "num_streams": self.num_streams,
            "crop_resolution_hw": (self.crop_height, self.crop_width),
            "crops_in_buffer": t * self.num_streams,
            "images_tensor_shape_B_T_S_C_H_W": images_shape,
            "faces_tensor_shape_B_T_cams_C_H_W": faces_shape,
            "images_float32_mb": round(images_bytes / (1024.0 * 1024.0), 4),
            "faces_float32_mb": round(faces_bytes / (1024.0 * 1024.0), 4),
            "total_model_payload_mb": round((images_bytes + faces_bytes + head_bytes) / (1024.0 * 1024.0), 4),
        }
