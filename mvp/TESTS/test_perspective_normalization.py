import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.perspective_normalization import (
    compute_perspective_transform,
    estimate_3d_eye_center_from_landmarks,
    estimate_camera_K,
    invert_pitchyaw,
    normalize_frame_perspective,
    rotate_pitchyaw,
)


def _rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_perspective_transform_produces_proper_orthonormal_frame_and_roundtrips_angles():
    K = estimate_camera_K(1280, 720, focal_length_px=950.0)
    anchor = np.array([-32.0, 18.0, 620.0], dtype=np.float64)
    R_head = _rotz(0.18) @ _roty(-0.22) @ _rotx(0.11)

    tf = compute_perspective_transform(K, anchor, R_head, output_size=(128, 128))
    R_norm = tf["R_norm"]
    np.testing.assert_allclose(R_norm @ R_norm.T, np.eye(3), atol=1e-7)
    assert np.isclose(np.linalg.det(R_norm), 1.0, atol=1e-7)

    # Virtual +z points directly at the anchor, so anchor projects to the patch center (64, 64).
    proj = tf["W"] @ np.array([(K @ anchor)[0] / (K @ anchor)[2], (K @ anchor)[1] / (K @ anchor)[2], 1.0])
    proj /= proj[2]
    np.testing.assert_allclose(proj[:2], [64.0, 64.0], atol=1e-6)

    raw_angles = np.array([[0.15, -0.31], [-0.08, 0.27]], dtype=np.float32)
    norm_angles = rotate_pitchyaw(raw_angles, R_norm)
    restored = invert_pitchyaw(norm_angles, R_norm)
    np.testing.assert_allclose(restored, raw_angles, atol=1e-5)


def test_compute_perspective_transform_matches_eve_saved_normalization_matrices():
    eve_h5 = MVP.parent / "DATA/EVE_NORMALIZED_STEREO/train01/step007_image_MIT-i2277207572/webcam_l.h5"
    if not eve_h5.is_file():
        pytest.skip("EVE HDF5 sample not available")

    with h5py.File(eve_h5, "r") as handle:
        K = handle["camera_matrix"][()].astype(np.float64)
        o_left = handle["left_o"]["data"][0].astype(np.float64)
        W_eve = handle["left_W"]["data"][0].astype(np.float64)
        R_eve = handle["left_R"]["data"][0].astype(np.float64)
        rvec = handle["head_rvec"]["data"][0].astype(np.float64)

    import cv2
    R_head, _ = cv2.Rodrigues(rvec)
    tf = compute_perspective_transform(
        K, o_left, R_head,
        output_size=(128, 128), norm_focal_px=1800.0, norm_distance_mm=600.0,
    )
    np.testing.assert_allclose(tf["R_norm"], R_eve, atol=1e-5)
    np.testing.assert_allclose(tf["W"], W_eve, atol=1e-4)


def test_normalize_frame_perspective_from_synthetic_landmarks():
    image = np.full((720, 1280, 3), 127, dtype=np.uint8)
    landmarks = np.zeros((478, 2), dtype=np.float64)
    landmarks[468] = [590.0, 355.0]
    landmarks[473] = [690.0, 355.0]
    landmarks[33:49] = [590.0, 355.0]
    landmarks[362:378] = [690.0, 355.0]
    K = estimate_camera_K(1280, 720, focal_length_px=1000.0)
    R_head = _rotz(0.1)

    center_l = estimate_3d_eye_center_from_landmarks(landmarks, K, "left", head_rotation_cv=R_head)
    assert 600.0 < center_l[2] < 660.0

    out = normalize_frame_perspective(image, landmarks, R_head, camera_K=K, include_face=True)
    assert out["patches_rgb"].shape == (2, 128, 128, 3)
    assert out["face_rgb"].shape == (128, 128, 3)
    assert out["R_norm"].shape == (2, 3, 3)
    assert out["head_angles_norm"].shape == (2, 2)
