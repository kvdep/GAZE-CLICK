import sys
from pathlib import Path

import numpy as np
import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.ring_buffer import StereoRingBuffer


def test_stereo_ring_buffer_fifo_shapes_normalization_and_memory():
    buf = StereoRingBuffer(capacity=4, num_streams=4, crop_size=(128, 128), include_faces=True)
    assert len(buf) == 0 and not buf.is_full
    with pytest.raises(RuntimeError, match="wait until filled"):
        buf.to_model_tensors(require_full=True)

    for step in range(6):
        crops = np.full((4, 128, 128, 3), step * 10, dtype=np.uint8)
        faces = np.full((2, 128, 128, 3), step * 5, dtype=np.uint8)
        heads = np.full((4, 2), float(step), dtype=np.float32)
        rots = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy()
        buf.push(crops, heads, faces_rgb=faces, timestamp_sec=0.033 * step, norm_rotations=rots)

    assert len(buf) == 4 and buf.is_full and buf.total_pushed == 6
    batch = buf.to_model_tensors(device="cpu", require_full=True)
    assert batch["images"].shape == (1, 4, 4, 3, 128, 128)
    assert batch["faces"].shape == (1, 4, 2, 3, 128, 128)
    assert batch["head_angles"].shape == (1, 4, 4, 2)
    assert batch["norm_rotations"].shape == (1, 4, 4, 3, 3)
    assert batch["images"].dtype == torch.float32
    # Oldest retained step is 2 -> uint8=20 -> 20 * (2/255) - 1
    expected_first = 20.0 * (2.0 / 255.0) - 1.0
    assert abs(float(batch["images"][0, 0, 0, 0, 0, 0]) - expected_first) < 1e-5

    stats = buf.memory_stats()
    assert stats["capacity_frames"] == 4
    assert stats["crops_in_buffer"] == 16
    assert stats["crop_resolution_hw"] == (128, 128)
    assert stats["total_model_payload_mb"] > 0.0
