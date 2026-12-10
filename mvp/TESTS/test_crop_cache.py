import sys
from pathlib import Path

import numpy as np
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.crop_cache import SQLiteCropCache


def test_sqlite_crop_cache_roundtrip_and_persistence(tmp_path):
    db_path = tmp_path / "crops.sqlite"
    sample_valid = {
        "patches": np.arange(2 * 8 * 8 * 3, dtype=np.uint8).reshape(2, 8, 8, 3),
        "face_patch": np.full((8, 8, 3), 127, dtype=np.uint8),
        "masks": np.ones((2, 8, 8), dtype=np.uint8) * 255,
        "head_angles": np.array([[0.12, -0.34], [0.10, -0.30]], dtype=np.float32),
        "r_norms": np.stack([np.eye(3, dtype=np.float32), -np.eye(3, dtype=np.float32)], axis=0),
        "frame_valid": True,
    }
    sample_invalid = {
        "patches": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "face_patch": np.zeros((8, 8, 3), dtype=np.uint8),
        "masks": np.zeros((2, 8, 8), dtype=np.uint8),
        "head_angles": np.zeros((2, 2), dtype=np.float32),
        "r_norms": np.stack([np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)], axis=0),
        "frame_valid": False,
    }

    cache = SQLiteCropCache(db_path)
    cache.put("k_valid", sample_valid, commit_every=10)
    cache.put("k_invalid", sample_invalid, commit_every=10)
    cache.close()

    reopened = SQLiteCropCache(db_path)
    assert reopened.count() == 2
    assert reopened.get("missing") is None

    loaded = reopened.get("k_valid")
    assert loaded is not None
    assert loaded["frame_valid"] is True
    np.testing.assert_array_equal(loaded["patches"], sample_valid["patches"])
    np.testing.assert_array_equal(loaded["face_patch"], sample_valid["face_patch"])
    np.testing.assert_array_equal(loaded["masks"], sample_valid["masks"])
    np.testing.assert_allclose(loaded["head_angles"], sample_valid["head_angles"])
    np.testing.assert_allclose(loaded["r_norms"], sample_valid["r_norms"])

    loaded_inv = reopened.get("k_invalid")
    assert loaded_inv is not None
    assert loaded_inv["frame_valid"] is False
    assert "eye_centers_cam_mm" not in loaded_inv
    reopened.close()


def test_sqlite_crop_cache_eye_centers_roundtrip(tmp_path):
    db_path = tmp_path / "crops_v2.sqlite"
    centers = np.array([[-31.5, 12.0, 620.0], [31.5, 11.8, 622.5]], dtype=np.float32)
    sample = {
        "patches": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "face_patch": np.zeros((8, 8, 3), dtype=np.uint8),
        "masks": np.ones((2, 8, 8), dtype=np.uint8) * 255,
        "head_angles": np.zeros((2, 2), dtype=np.float32),
        "r_norms": np.stack([np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)], axis=0),
        "eye_centers_cam_mm": centers,
        "frame_valid": True,
    }
    cache = SQLiteCropCache(db_path)
    cache.put("k_v2", sample, commit_every=1)
    cache.close()

    reopened = SQLiteCropCache(db_path)
    loaded = reopened.get("k_v2")
    assert loaded is not None
    assert "eye_centers_cam_mm" in loaded
    np.testing.assert_allclose(loaded["eye_centers_cam_mm"], centers, atol=1e-5)
    reopened.close()

