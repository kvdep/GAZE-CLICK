"""MediaPipe landmarks and square eye+brow crops shared by training and inference."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


CONTOURS = {
    "right": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "left": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
}
IRIS = {"right": 468, "left": 473}
BROWS = {
    "right": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "left": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
}


class FaceFrameUnavailableError(ValueError):
    """The detector could not produce landmarks needed by a video frame."""


def square_eye_crop(image_rgb, landmarks_px, side, size=(128, 128), context_scale=1.2):
    """Crop eye and eyebrow into a square without rotating away gaze geometry."""
    if side not in CONTOURS:
        raise ValueError("side must be 'left' or 'right'")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape H,W,3")
    if len(size) != 2 or min(size) < 1 or context_scale < 1.0:
        raise ValueError("size must be positive and context_scale must be at least one")

    landmark_ids = np.asarray(CONTOURS[side] + BROWS[side], dtype=np.int64)
    points = np.asarray(landmarks_px, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2 or points.shape[0] <= landmark_ids.max():
        raise ValueError("landmarks_px must contain the MediaPipe eye and brow landmarks")
    context_points = points[landmark_ids, :2]
    if not np.isfinite(context_points).all():
        raise ValueError("eye or eyebrow landmarks contain non-finite coordinates")

    low = context_points.min(axis=0)
    high = context_points.max(axis=0)
    center = (low + high) / 2.0
    square_side = float(max(high - low)) * context_scale
    if square_side < 1.0:
        raise ValueError("eye+brow crop is smaller than one source pixel")

    output_h, output_w = int(size[0]), int(size[1])
    scale = min(output_w, output_h) / square_side
    transform = np.array(
        [[scale, 0.0, output_w / 2.0 - scale * center[0]],
         [0.0, scale, output_h / 2.0 - scale * center[1]]],
        dtype=np.float64,
    )
    crop = cv2.warpAffine(
        image_rgb,
        transform,
        (output_w, output_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    source_mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    contour = np.rint(points[CONTOURS[side], :2]).astype(np.int32)
    cv2.fillPoly(source_mask, [contour], 255)
    mask = cv2.warpAffine(
        source_mask,
        transform,
        (output_w, output_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    crop_landmarks = np.column_stack((points[:, :2], np.ones(len(points)))) @ transform.T
    brow = crop_landmarks[BROWS[side]]
    visible = ((brow[:, 0] >= 0) & (brow[:, 0] < output_w) &
               (brow[:, 1] >= 0) & (brow[:, 1] < output_h))
    return {
        "patch": np.dstack((crop, mask)),
        "mask": mask,
        "iris_px": points[IRIS[side], :2],
        "iris_crop_px": crop_landmarks[IRIS[side]],
        "landmarks_crop_px": crop_landmarks,
        "brow_visible_fraction": float(visible.mean()),
        "square_side_px": square_side,
        "transform": transform,
    }


def square_face_crop(image_rgb, landmarks_px, size=(128, 128), context_scale=1.08):
    """Crop a square face view for models that use both face and eye streams."""
    points = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("face landmarks must be a finite N×2 array")
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2.0
    square_side = float(max(high - low)) * float(context_scale)
    output_h, output_w = int(size[0]), int(size[1])
    if square_side < 1.0 or min(output_h, output_w) < 1:
        raise ValueError("face crop and output dimensions must be positive")
    scale = min(output_w, output_h) / square_side
    transform = np.array(
        [[scale, 0.0, output_w / 2.0 - scale * center[0]],
         [0.0, scale, output_h / 2.0 - scale * center[1]]],
        dtype=np.float64,
    )
    return cv2.warpAffine(
        image_rgb,
        transform,
        (output_w, output_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def rotation_matrix_to_cv_rotation(rotation, max_relative_anisotropy=0.05):
    """Orthonormalize MediaPipe 3x3/4x4 matrix and map axes to OpenCV camera frame."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape not in ((3, 3), (4, 4)) or not np.isfinite(matrix).all():
        raise ValueError('rotation must be a finite 3x3 or 4x4 matrix')
    u, s, vh = np.linalg.svd(matrix[:3, :3])
    if s.min() < 1e-10 or (s.max() - s.min()) / s.mean() > max_relative_anisotropy:
        raise ValueError('rotation matrix scale is degenerate or anisotropic')
    proper = u @ vh
    if np.linalg.det(proper) < 0:
        raise ValueError('rotation matrix represents a reflection')
    # MediaPipe camera axes are (x right, y up, z toward camera); OpenCV/EVE uses (x right, y down, z forward).
    mp_to_cv = np.diag([1.0, -1.0, -1.0])
    r_cv = mp_to_cv @ proper @ mp_to_cv
    return r_cv, proper


def rotation_matrix_to_head_pose_rad(rotation, max_relative_anisotropy=0.05):
    """Convert MediaPipe facial transform matrix to OpenCV camera ``[roll, pitch, yaw]`` radians."""
    r_cv, proper = rotation_matrix_to_cv_rotation(
        rotation, max_relative_anisotropy=max_relative_anisotropy,
    )
    mp_to_cv = np.diag([1.0, -1.0, -1.0])
    normal = -mp_to_cv @ proper[:, 2]
    normal /= np.linalg.norm(normal)
    pitch = np.arctan2(normal[1], np.hypot(normal[0], normal[2]))
    yaw = np.arctan2(normal[0], normal[2])
    roll = np.arctan2(r_cv[1, 0], r_cv[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float32)


class Eyes:
    """Run FaceLandmarker once per frame and return RGB+mask square eye+brow patches."""

    def __init__(self, model_path, size=(128, 128), context_scale=1.2):
        self.size = tuple(size)
        self.context_scale = float(context_scale)
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def close(self):
        self.detector.close()

    def __call__(self, bgr):
        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            raise FaceFrameUnavailableError("MediaPipe did not detect a face")
        landmarks = np.array(
            [[point.x * width, point.y * height] for point in result.face_landmarks[0]],
            dtype=np.float64,
        )
        crops = [
            square_eye_crop(rgb, landmarks, side, self.size, self.context_scale)
            for side in ("left", "right")
        ]
        face_patch = square_face_crop(rgb, landmarks, self.size)
        head_pose = None
        head_rotation_cv = None
        if result.facial_transformation_matrixes:
            rotation = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
            head_rotation_cv, _ = rotation_matrix_to_cv_rotation(rotation)
            head_rotation_cv = head_rotation_cv.astype(np.float32)
            head_pose = rotation_matrix_to_head_pose_rad(rotation)
        return {
            "patches": np.stack([crop["patch"] for crop in crops]),
            "masks": np.stack([crop["mask"] for crop in crops]),
            "iris_px": np.stack([crop["iris_px"] for crop in crops]),
            "iris_crop_px": np.stack([crop["iris_crop_px"] for crop in crops]),
            "brow_visible_fraction": np.array([crop["brow_visible_fraction"] for crop in crops]),
            "square_side_px": np.array([crop["square_side_px"] for crop in crops]),
            "face_patch": face_patch,
            "head_pose_rad": head_pose,
            "head_angles_rad": None if head_pose is None else head_pose[[1, 2]].copy(),
            "head_rotation_cv": head_rotation_cv,
            "landmarks_px": landmarks,
        }
