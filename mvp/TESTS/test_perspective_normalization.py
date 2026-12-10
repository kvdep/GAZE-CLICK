import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline import perspective_normalization as pn
from gaze_pipeline.perspective_normalization import (
    PERSPECTIVE_NORM_VERSION,
    camera_K_from_exif,
    compute_perspective_transform,
    estimate_3d_eye_center_from_landmarks,
    estimate_camera_K,
    invert_pitchyaw,
    normalize_frame_perspective,
    rotate_pitchyaw,
)
from gaze_pipeline.vision import CONTOURS, IRIS


def _rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_synthetic_landmarks(left_xy=(690.0, 355.0), right_xy=(590.0, 355.0), face_y_offset=35.0):
    landmarks = np.zeros((478, 2), dtype=np.float64)
    center = 0.5 * (np.asarray(left_xy) + np.asarray(right_xy))
    landmarks[:, 0] = center[0]
    landmarks[:, 1] = center[1] + face_y_offset
    theta = np.linspace(0.0, 2.0 * np.pi, len(CONTOURS["left"]), endpoint=False)
    for side, (cx, cy) in (("left", left_xy), ("right", right_xy)):
        for idx, ang in zip(CONTOURS[side], theta):
            landmarks[idx] = [cx + 12.0 * np.cos(ang), cy + 5.0 * np.sin(ang)]
    # Deliberately shift moving iris off contour center to prove rigid contour anchoring ignores iris motion.
    landmarks[IRIS["left"]] = [left_xy[0] + 9.0, left_xy[1] - 4.0]
    landmarks[IRIS["right"]] = [right_xy[0] + 9.0, right_xy[1] - 4.0]
    return landmarks


def test_no_artificial_cornea_shift_constant_or_argument():
    assert not hasattr(pn, "DEFAULT_CORNEA_TO_EYEBALL_MM")
    assert isinstance(PERSPECTIVE_NORM_VERSION, str) and len(PERSPECTIVE_NORM_VERSION) > 0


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


def test_rigid_contour_anchor_ignores_iris_motion_and_corrects_yaw_foreshortening():
    K = estimate_camera_K(1280, 720, focal_length_px=1000.0)
    z_true = 630.0
    ipd_mm = 63.0

    # Project two 3D eyes turned by 30 deg yaw at exact depth z_true.
    R_head = _roty(np.deg2rad(30.0))
    eye_mid_3d = np.array([0.0, 0.0, z_true], dtype=np.float64)
    eye_l_3d = eye_mid_3d + 0.5 * ipd_mm * R_head[:, 0]
    eye_r_3d = eye_mid_3d - 0.5 * ipd_mm * R_head[:, 0]
    uv_l = (K @ eye_l_3d)[:2] / eye_l_3d[2]
    uv_r = (K @ eye_r_3d)[:2] / eye_r_3d[2]

    lm_a = _make_synthetic_landmarks(left_xy=uv_l, right_xy=uv_r)
    lm_b = lm_a.copy()
    lm_b[IRIS["left"]] += [20.0, -10.0]
    lm_b[IRIS["right"]] -= [15.0, 8.0]

    center_a = estimate_3d_eye_center_from_landmarks(lm_a, K, "left", head_rotation_cv=R_head, ipd_mm=ipd_mm)
    center_b = estimate_3d_eye_center_from_landmarks(lm_b, K, "left", head_rotation_cv=R_head, ipd_mm=ipd_mm)
    # Moving iris must produce zero change in estimated rigid eye-socket anchor.
    np.testing.assert_allclose(center_a, center_b, atol=1e-9)
    # Foreshortening-corrected depth matches true 3D depth within 2% even at 30 deg head turn.
    assert abs(center_a[2] - z_true) < 12.0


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

    R_head, _ = cv2.Rodrigues(rvec)
    tf = compute_perspective_transform(
        K, o_left, R_head,
        output_size=(128, 128), norm_focal_px=1800.0, norm_distance_mm=600.0,
    )
    np.testing.assert_allclose(tf["R_norm"], R_eve, atol=1e-5)
    np.testing.assert_allclose(tf["W"], W_eve, atol=1e-4)


def test_normalize_frame_perspective_warps_masks_and_centers_face_on_centroid():
    image = np.full((720, 1280, 3), 127, dtype=np.uint8)
    landmarks = _make_synthetic_landmarks(left_xy=(690.0, 355.0), right_xy=(590.0, 355.0), face_y_offset=40.0)
    K = estimate_camera_K(1280, 720, focal_length_px=1000.0)
    R_head = _rotz(0.1)

    out = normalize_frame_perspective(image, landmarks, R_head, camera_K=K, include_face=True)
    assert out["patches_rgb"].shape == (2, 128, 128, 3)
    assert out["masks_norm"].shape == (2, 128, 128)
    assert out["face_rgb"].shape == (128, 128, 3)
    assert out["R_norm"].shape == (2, 3, 3)
    assert out["head_angles_norm"].shape == (2, 2)
    # Warped eye mask must be centered around the 128x128 crop center (64, 64).
    for eye_idx in range(2):
        ys, xs = np.nonzero(out["masks_norm"][eye_idx] > 0)
        assert len(xs) > 50
        assert abs(float(xs.mean()) - 64.0) < 3.0
        assert abs(float(ys.mean()) - 64.0) < 3.0
    # Face anchor lies below the eye line (larger +y in OpenCV camera frame).
    eye_mid_y = float(out["eye_centers_cam_mm"][:, 1].mean())
    assert float(out["face_center_cam_mm"][1]) > eye_mid_y + 10.0


def test_camera_K_from_exif_reads_columbia_gaze_telephoto_intrinsics():
    col_dir = MVP.parent / "DATA/columbia_gaze"
    if not col_dir.is_dir():
        pytest.skip("ColumbiaGaze directory not available")
    sample_jpg = next(col_dir.rglob("*.jpg"), None)
    if sample_jpg is None:
        pytest.skip("No ColumbiaGaze JPEG found")
    K = camera_K_from_exif(sample_jpg, 5184, 3456)
    assert K is not None
    assert K.shape == (3, 3)
    assert 15000.0 < K[0, 0] < 25000.0
    assert 15000.0 < K[1, 1] < 25000.0
