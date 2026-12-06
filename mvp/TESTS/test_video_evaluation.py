from collections import OrderedDict
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.eve_video_training import EyeNet, LowRankAdapter, load_eyenet_author_checkpoint
from gaze_pipeline.multisource_video_data import (
    SyntheticOwnVideoDataset,
    _read_clip,
    synthetic_camera_angles_to_model,
)
from gaze_pipeline.vision import FaceFrameUnavailableError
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


def test_synthetic_dataset_masks_only_camera_frame_when_face_is_missing(tmp_path):
    class Extractor:
        size = (16, 16)

        def __init__(self):
            self.calls = 0

        def __call__(self, _bgr):
            self.calls += 1
            if self.calls == 2:
                raise FaceFrameUnavailableError('test face miss')
            return {
                'patches': np.full((2, 16, 16, 4), 200, dtype=np.uint8),
                'masks': np.full((2, 16, 16), 255, dtype=np.uint8),
                'head_angles_rad': np.array([0.1, -0.2], dtype=np.float32),
                'face_patch': np.full((16, 16, 3), 150, dtype=np.uint8),
            }

    for camera in ('cam_left', 'cam_right'):
        camera_dir = tmp_path / camera
        camera_dir.mkdir()
        rows = []
        for subject in ('s0', 's1', 's2'):
            for frame_id in range(3):
                rows.append({
                    'subject': subject, 'take_id': 1, 'frame_id': frame_id,
                    'timestamp_sec': frame_id / 30.0, 'video_file': f'{subject}.mp4',
                    'por_screen_x_px': 100.0, 'por_screen_y_px': 200.0,
                    'target_world_x_cm': 0.0, 'target_world_y_cm': 0.0,
                    'target_world_z_cm': 60.0,
                    'gaze_left_cam_pitch_deg': 0.0, 'gaze_left_cam_yaw_deg': 0.0,
                    'gaze_right_cam_pitch_deg': 0.0, 'gaze_right_cam_yaw_deg': 0.0,
                    'eye_left_world_x_cm': -3.0, 'eye_left_world_y_cm': 0.0,
                    'eye_left_world_z_cm': 5.0, 'eye_right_world_x_cm': 3.0,
                    'eye_right_world_y_cm': 0.0, 'eye_right_world_z_cm': 5.0,
                    'eye_left_px_u': 10.0, 'eye_left_px_v': 12.0,
                    'eye_right_px_u': 20.0, 'eye_right_px_v': 12.0,
                    'is_eye_left_visible': True, 'is_eye_right_visible': True,
                    'is_valid_sample': True,
                })
        pd.DataFrame(rows).to_parquet(camera_dir / 'metadata.parquet', index=False)

    for camera in ('cam_left', 'cam_right'):
        video_path = tmp_path / camera / 's0.mp4'
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (16, 16),
        )
        if not writer.isOpened():
            raise RuntimeError('OpenCV mp4v writer is unavailable in this test environment')
        for value in (30, 90, 150):
            writer.write(np.full((16, 16, 3), value, dtype=np.uint8))
        writer.release()

    extractor = Extractor()
    dataset = SyntheticOwnVideoDataset(
        tmp_path, extractor, subjects=['s0'], length=2, stride=2, frame_step=1,
        include_faces=True,
    )
    sample = dataset[0]
    repeated = dataset[0]

    assert extractor.calls == 4
    torch.testing.assert_close(repeated['valid'], sample['valid'])
    assert sample['valid'].shape == (2, 4)
    assert sample['valid'][0].all()
    assert sample['valid'][1].tolist() == [False, False, True, True]
    assert torch.all(sample['images'][1, :2] == -1.0)
    assert not sample['masks'][1, :2].any()
    assert torch.all(sample['faces'][1, 0] == -1.0)
    assert sample['images'][1, 2:].any()
    assert sample['masks'][1, 2:].any()
    assert sample['faces'][1, 1].any()

