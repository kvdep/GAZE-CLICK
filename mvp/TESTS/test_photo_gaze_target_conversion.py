import numpy as np
import pytest
import torch

from gaze_pipeline.eve_video_training import pitchyaw_to_vector
from gaze_pipeline.multisource_video_data import photo_gaze_angles_to_model


def _angle_between_deg(left, right):
    cosine = np.sum(left * right, axis=-1)
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))


def test_photo_pitch_sign_conversion_changes_pitch_only():
    pitch = np.deg2rad(np.array([-10.0, 0.0, 10.0]))
    yaw = np.deg2rad(np.array([-15.0, 5.0, 15.0]))

    converted = photo_gaze_angles_to_model(pitch, yaw, pitch_sign=-1.0)

    np.testing.assert_allclose(converted[:, 0], -pitch, atol=1e-7)
    np.testing.assert_allclose(converted[:, 1], yaw, atol=1e-7)


@pytest.mark.parametrize("pitch_sign", [-1.0, 1.0])
def test_photo_pitch_sign_must_be_explicitly_one_of_two_directions(pitch_sign):
    result = photo_gaze_angles_to_model(0.1, -0.2, pitch_sign=pitch_sign)
    assert result.shape == (2,)
    assert np.isfinite(result).all()


def test_camera_down_pitch_labels_map_to_reverse_physical_gaze_vector():
    pitch = np.deg2rad(np.array([-10.0, 0.0, 10.0]))
    yaw = np.deg2rad(np.array([-15.0, 0.0, 15.0]))

    # ColumbiaGaze and RT-GENE store this camera-coordinate gaze vector.
    physical = np.stack((
        -np.cos(pitch) * np.sin(yaw),
        np.sin(pitch),
        -np.cos(pitch) * np.cos(yaw),
    ), axis=-1)
    model_angles = photo_gaze_angles_to_model(pitch, yaw, pitch_sign=-1.0)
    model_vectors = pitchyaw_to_vector(torch.as_tensor(model_angles)).numpy()

    assert np.max(_angle_between_deg(model_vectors, -physical)) < 0.02


def test_common_pitchyaw_labels_map_to_reverse_physical_gaze_vector():
    pitch = np.deg2rad(np.array([-12.0, 0.0, 8.0]))
    yaw = np.deg2rad(np.array([-20.0, 5.0, 13.0]))

    # MPIIFaceGaze, Gaze360, and SYNTHETIC_OWN_STILL use this vector relation.
    physical = np.stack((
        -np.cos(pitch) * np.sin(yaw),
        -np.sin(pitch),
        -np.cos(pitch) * np.cos(yaw),
    ), axis=-1)
    model_angles = photo_gaze_angles_to_model(pitch, yaw, pitch_sign=1.0)
    model_vectors = pitchyaw_to_vector(torch.as_tensor(model_angles)).numpy()

    assert np.max(_angle_between_deg(model_vectors, -physical)) < 0.02


def test_photo_yaw_sign_conversion_changes_yaw_only():
    pitch = np.deg2rad(np.array([-10.0, 0.0, 10.0]))
    yaw = np.deg2rad(np.array([-15.0, 5.0, 15.0]))

    converted = photo_gaze_angles_to_model(pitch, yaw, pitch_sign=1.0, yaw_sign=-1.0)

    np.testing.assert_allclose(converted[:, 0], pitch, atol=1e-7)
    np.testing.assert_allclose(converted[:, 1], -yaw, atol=1e-7)


@pytest.mark.parametrize("yaw_sign", [-1.0, 1.0])
def test_photo_yaw_sign_must_be_explicitly_one_of_two_directions(yaw_sign):
    result = photo_gaze_angles_to_model(0.1, -0.2, pitch_sign=1.0, yaw_sign=yaw_sign)
    assert result.shape == (2,)
    assert np.isfinite(result).all()

