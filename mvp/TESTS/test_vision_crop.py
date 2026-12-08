import numpy as np

from gaze_pipeline.vision import rotation_matrix_to_head_pose_rad, square_eye_crop, square_face_crop


def test_square_eye_crop_keeps_eye_mask_and_brow_inside_square():
    image = np.full((200, 300, 3), 127, dtype=np.uint8)
    landmarks = np.zeros((478, 2), dtype=np.float64)
    right_eye = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    right_brow = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    landmarks[right_eye, 0] = np.linspace(80.0, 120.0, len(right_eye))
    landmarks[right_eye, 1] = 100.0
    landmarks[right_brow, 0] = np.linspace(75.0, 125.0, len(right_brow))
    landmarks[right_brow, 1] = 70.0
    landmarks[468] = [100.0, 100.0]

    crop = square_eye_crop(image, landmarks, "right", size=(128, 128), context_scale=1.2)

    assert crop["patch"].shape == (128, 128, 4)
    assert crop["mask"].shape == (128, 128)
    assert np.count_nonzero(crop["mask"]) > 0
    assert crop["brow_visible_fraction"] == 1.0
    assert crop["transform"][0, 1] == 0.0
    assert crop["transform"][1, 0] == 0.0


def test_square_eye_crop_rejects_bad_side_and_invalid_scale():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    landmarks = np.zeros((478, 2), dtype=np.float64)

    try:
        square_eye_crop(image, landmarks, "middle")
    except ValueError as exc:
        assert "side" in str(exc)
    else:
        raise AssertionError("unknown side must be rejected")

    try:
        square_eye_crop(image, landmarks, "right", context_scale=0.9)
    except ValueError as exc:
        assert "context_scale" in str(exc)
    else:
        raise AssertionError("context_scale below one must be rejected")


def test_square_face_crop_returns_rgb_square():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[50:150, 100:200] = (20, 80, 160)
    landmarks = np.zeros((478, 2), dtype=np.float64)
    landmarks[:, 0] = 100.0
    landmarks[:, 1] = 50.0
    landmarks[[10, 152, 234, 454], :] = [[150.0, 40.0], [150.0, 160.0], [90.0, 100.0], [210.0, 100.0]]

    crop = square_face_crop(image, landmarks, size=(128, 128), context_scale=1.08)

    assert crop is not None
    assert crop.shape == (128, 128, 3)
    assert crop.dtype == np.uint8
    assert np.count_nonzero(crop) > 0


def test_head_pose_exposes_pitch_yaw_in_model_order():
    angle = 0.25
    rotation_x = np.array(
        [[1.0, 0.0, 0.0],
         [0.0, np.cos(angle), -np.sin(angle)],
         [0.0, np.sin(angle), np.cos(angle)]],
    )
    roll, pitch, yaw = rotation_matrix_to_head_pose_rad(1.7 * rotation_x)
    assert abs(float(roll)) < 1e-6
    assert abs(float(pitch) + angle) < 1e-6
    assert abs(float(yaw)) < 1e-6

    rotation_y = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)],
         [0.0, 1.0, 0.0],
         [-np.sin(angle), 0.0, np.cos(angle)]],
    )
    roll, pitch, yaw = rotation_matrix_to_head_pose_rad(rotation_y)
    assert abs(float(roll)) < 1e-6
    assert abs(float(pitch)) < 1e-6
    assert abs(float(yaw) + angle) < 1e-6

    rotation_z = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
    )
    roll, pitch, yaw = rotation_matrix_to_head_pose_rad(rotation_z)
    assert abs(float(roll) + angle) < 1e-6
    assert abs(float(pitch)) < 1e-6
    assert abs(float(yaw)) < 1e-6
