from collections import OrderedDict
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.eve_video_training import EyeNet, LowRankAdapter, load_eyenet_author_checkpoint
from gaze_pipeline.multisource_video_data import _read_clip, synthetic_camera_angles_to_model
from gaze_pipeline.video_evaluation import (
    _camera_rotation,
    _vector_r2,
    model_angles_to_physical_camera_direction,
)


def test_camera_rotation_is_orthonormal():
    keys = {
        'camera_transforms': {
            'left': {
                'rot_pitch': [13.0], 'rot_yaw': [-28.0], 'rot_roll': [7.0],
            }
        }
    }
    rotation = _camera_rotation(keys, 'left', 0)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rotation), -1.0, atol=1e-12)


def test_vector_r2_is_one_for_exact_predictions():
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    assert _vector_r2(vectors, vectors) == [1.0, 1.0, 1.0]


def test_reverse_ray_model_label_converts_back_to_eye_to_target_direction():
    raw_pitch, raw_yaw = 12.0, -31.0
    model_angles = synthetic_camera_angles_to_model(raw_pitch, raw_yaw)
    physical = model_angles_to_physical_camera_direction(model_angles)
    pitch = np.deg2rad(raw_pitch)
    yaw = np.deg2rad(raw_yaw)
    expected = np.array([
        np.cos(pitch) * np.sin(yaw),
        -np.sin(pitch),
        np.cos(pitch) * np.cos(yaw),
    ])
    np.testing.assert_allclose(physical, expected, atol=1e-7)


def test_author_eyenet_loader_has_no_fresh_adapter(tmp_path):
    weights = tmp_path / 'eyenet_state.pt'
    torch.save(EyeNet().state_dict(), weights)

    model = load_eyenet_author_checkpoint(weights)

    assert not any(isinstance(module, LowRankAdapter) for module in model.modules())
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_read_clip_reuses_cached_frames_and_keeps_sequence_order(tmp_path):
    video_path = tmp_path / 'frames.mp4'
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (16, 16)
    )
    if not writer.isOpened():
        raise RuntimeError('OpenCV mp4v writer is unavailable in this test environment')
    for value in (20, 80, 140):
        writer.write(np.full((16, 16, 3), value, dtype=np.uint8))
    writer.release()

    calls = []

    def extractor(bgr):
        calls.append(int(round(float(bgr.mean()))))
        return {
            'patches': np.full((2, 16, 16, 4), len(calls), dtype=np.uint8),
            'masks': np.zeros((2, 16, 16), dtype=np.uint8),
            'head_angles_rad': np.zeros(2, dtype=np.float32),
        }

    cache = OrderedDict()
    first_cap = cv2.VideoCapture(str(video_path))
    assert first_cap.isOpened()
    first = _read_clip(
        first_cap, [0, 1, 2], extractor, False,
        frame_cache=cache, cache_namespace=video_path, cache_capacity=8,
    )
    first_cap.release()

    second_cap = cv2.VideoCapture(str(video_path))
    assert second_cap.isOpened()
    second = _read_clip(
        second_cap, [1, 2], extractor, False,
        frame_cache=cache, cache_namespace=video_path, cache_capacity=8,
    )
    second_cap.release()

    assert len(calls) == 3
    assert len(first[0]) == 3
    assert len(second[0]) == 2
    np.testing.assert_array_equal(second[0][0], first[0][1])
    np.testing.assert_array_equal(second[0][1], first[0][2])

