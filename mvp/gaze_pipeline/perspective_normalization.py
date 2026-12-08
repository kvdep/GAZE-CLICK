"""Perspective camera normalization (Zhang et al. / EVE virtual camera warp W) and angle transforms."""
from __future__ import annotations

import cv2
import numpy as np

from .vision import CONTOURS, IRIS


DEFAULT_OUTPUT_SIZE = (128, 128)
DEFAULT_EYE_NORM_FOCAL_PX = 1800.0
DEFAULT_FACE_NORM_FOCAL_PX = 600.0
DEFAULT_NORM_DISTANCE_MM = 600.0
DEFAULT_IPD_MM = 63.0
DEFAULT_CORNEA_TO_EYEBALL_MM = 12.5


def estimate_camera_K(
    image_width: int,
    image_height: int,
    focal_length_px: float | None = None,
) -> np.ndarray:
    """Build a standard OpenCV pinhole intrinsics matrix for an uncalibrated image."""
    w = float(image_width)
    h = float(image_height)
    f = float(focal_length_px) if focal_length_px is not None else 1.2 * max(w, h)
    if w <= 0 or h <= 0 or f <= 0:
        raise ValueError("image dimensions and focal length must be positive")
    return np.array(
        [
            [f, 0.0, w / 2.0],
            [0.0, f, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def estimate_3d_eye_center_from_landmarks(
    landmarks_px: np.ndarray,
    camera_K: np.ndarray,
    side: str,
    head_rotation_cv: np.ndarray | None = None,
    *,
    ipd_mm: float = DEFAULT_IPD_MM,
    cornea_to_eyeball_mm: float = DEFAULT_CORNEA_TO_EYEBALL_MM,
) -> np.ndarray:
    """Estimate 3D eyeball/eye center in OpenCV camera mm from MediaPipe landmarks and K."""
    if side not in IRIS:
        raise ValueError("side must be 'left' or 'right'")
    K = np.asarray(camera_K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("camera_K must be a finite 3x3 matrix")
    pts = np.asarray(landmarks_px, dtype=np.float64)
    iris_l = pts[IRIS["left"], :2]
    iris_r = pts[IRIS["right"], :2]
    ipd_px = float(np.linalg.norm(iris_l - iris_r))
    if not np.isfinite(ipd_px) or ipd_px < 1.0:
        # Fallback to eye corner midpoint span if iris separation collapsed.
        mid_l = pts[CONTOURS["left"], :2].mean(axis=0)
        mid_r = pts[CONTOURS["right"], :2].mean(axis=0)
        ipd_px = max(float(np.linalg.norm(mid_l - mid_r)), 1.0)
    focal_mean = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    z_mm = float(np.clip(focal_mean * float(ipd_mm) / ipd_px, 200.0, 2500.0))
    uv = pts[IRIS[side], :2]
    if not np.isfinite(uv).all():
        uv = pts[CONTOURS[side], :2].mean(axis=0)
    ray = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0], dtype=np.float64))
    cornea_cam_mm = ray * (z_mm / max(ray[2], 1e-9))
    if head_rotation_cv is not None and cornea_to_eyeball_mm > 0.0:
        r_cv = np.asarray(head_rotation_cv, dtype=np.float64)
        if r_cv.shape == (3, 3) and np.isfinite(r_cv).all():
            # R_cv[:, 2] points along the inward head normal away from the camera.
            cornea_cam_mm = cornea_cam_mm + float(cornea_to_eyeball_mm) * r_cv[:, 2]
    return cornea_cam_mm


def compute_perspective_transform(
    camera_K: np.ndarray,
    anchor_cam_mm: np.ndarray,
    head_rotation_cv: np.ndarray,
    *,
    output_size: tuple[int, int] = DEFAULT_OUTPUT_SIZE,
    norm_focal_px: float = DEFAULT_EYE_NORM_FOCAL_PX,
    norm_distance_mm: float = DEFAULT_NORM_DISTANCE_MM,
) -> dict[str, np.ndarray]:
    """Compute Zhang et al. / EVE virtual camera perspective warp W and rotation R_norm."""
    K = np.asarray(camera_K, dtype=np.float64)
    anchor = np.asarray(anchor_cam_mm, dtype=np.float64).reshape(3)
    R_head = np.asarray(head_rotation_cv, dtype=np.float64)
    if K.shape != (3, 3) or R_head.shape != (3, 3):
        raise ValueError("camera_K and head_rotation_cv must be 3x3")
    if not (np.isfinite(K).all() and np.isfinite(anchor).all() and np.isfinite(R_head).all()):
        raise ValueError("perspective normalization inputs must be finite")

    distance_mm = float(np.linalg.norm(anchor))
    if distance_mm < 1e-3:
        raise ValueError("anchor_cam_mm must be non-zero")
    z_virt = anchor / distance_mm

    head_x = R_head[:, 0]
    y_virt = np.cross(z_virt, head_x)
    y_norm = float(np.linalg.norm(y_virt))
    if y_norm < 1e-6:
        raise ValueError("degenerate head x-axis relative to eye line of sight")
    y_virt /= y_norm
    x_virt = np.cross(y_virt, z_virt)
    x_virt /= float(np.linalg.norm(x_virt))

    R_norm = np.stack((x_virt, y_virt, z_virt), axis=0)
    S_norm = np.diag([1.0, 1.0, float(norm_distance_mm) / distance_mm])
    out_h, out_w = int(output_size[0]), int(output_size[1])
    K_norm = np.array(
        [
            [float(norm_focal_px), 0.0, out_w / 2.0],
            [0.0, float(norm_focal_px), out_h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    W = K_norm @ S_norm @ R_norm @ np.linalg.inv(K)
    return {
        "W": W,
        "R_norm": R_norm,
        "S_norm": S_norm,
        "K_norm": K_norm,
        "distance_mm": np.array(distance_mm, dtype=np.float64),
    }


def warp_perspective_patch(
    image_rgb: np.ndarray,
    W: np.ndarray,
    output_size: tuple[int, int] = DEFAULT_OUTPUT_SIZE,
) -> np.ndarray:
    """Apply homography warp W into canonical virtual camera patch (H_out, W_out, 3)."""
    out_h, out_w = int(output_size[0]), int(output_size[1])
    return cv2.warpPerspective(
        image_rgb,
        np.asarray(W, dtype=np.float64),
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _pitchyaw_to_vec(pitch_yaw: np.ndarray) -> np.ndarray:
    arr = np.asarray(pitch_yaw, dtype=np.float64)
    pitch, yaw = arr[..., 0], arr[..., 1]
    return np.stack(
        (np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)),
        axis=-1,
    )


def _vec_to_pitchyaw(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norm < 1e-9):
        raise ValueError("cannot convert zero vector to pitch/yaw")
    unit = arr / norm
    pitch = np.arcsin(np.clip(unit[..., 1], -1.0, 1.0))
    yaw = np.arctan2(unit[..., 0], unit[..., 2])
    return np.stack((pitch, yaw), axis=-1)


def rotate_pitchyaw(pitch_yaw: np.ndarray, R_norm: np.ndarray) -> np.ndarray:
    """Transform camera-space (pitch, yaw) angles into the normalized virtual camera frame."""
    R = np.asarray(R_norm, dtype=np.float64)
    vec = _pitchyaw_to_vec(pitch_yaw)
    rotated = np.einsum("...ij,...j->...i", R, vec)
    return _vec_to_pitchyaw(rotated).astype(np.float32)


def invert_pitchyaw(norm_pitch_yaw: np.ndarray, R_norm: np.ndarray) -> np.ndarray:
    """Map normalized virtual camera (pitch, yaw) predictions back to raw camera coordinates."""
    R = np.asarray(R_norm, dtype=np.float64)
    vec = _pitchyaw_to_vec(norm_pitch_yaw)
    unrotated = np.einsum("...ji,...j->...i", R, vec)
    return _vec_to_pitchyaw(unrotated).astype(np.float32)


def normalize_frame_perspective(
    image_rgb: np.ndarray,
    landmarks_px: np.ndarray,
    head_rotation_cv: np.ndarray,
    *,
    camera_K: np.ndarray | None = None,
    eye_centers_cam_mm: dict[str, np.ndarray] | None = None,
    output_size: tuple[int, int] = DEFAULT_OUTPUT_SIZE,
    eye_focal_px: float = DEFAULT_EYE_NORM_FOCAL_PX,
    face_focal_px: float = DEFAULT_FACE_NORM_FOCAL_PX,
    norm_distance_mm: float = DEFAULT_NORM_DISTANCE_MM,
    include_face: bool = True,
) -> dict[str, object]:
    """Warp eye (and optionally face) patches into roll-free canonical virtual cameras."""
    h, w = image_rgb.shape[:2]
    K = np.asarray(camera_K, dtype=np.float64) if camera_K is not None else estimate_camera_K(w, h)
    R_head = np.asarray(head_rotation_cv, dtype=np.float64)

    patches = []
    W_list = []
    R_list = []
    norm_head_angles = []
    anchors_mm = []
    for side in ("left", "right"):
        if eye_centers_cam_mm is not None and side in eye_centers_cam_mm:
            anchor = np.asarray(eye_centers_cam_mm[side], dtype=np.float64).reshape(3)
        else:
            anchor = estimate_3d_eye_center_from_landmarks(
                landmarks_px, K, side, head_rotation_cv=R_head,
            )
        tf = compute_perspective_transform(
            K, anchor, R_head,
            output_size=output_size,
            norm_focal_px=eye_focal_px,
            norm_distance_mm=norm_distance_mm,
        )
        patches.append(warp_perspective_patch(image_rgb, tf["W"], output_size=output_size))
        W_list.append(tf["W"])
        R_list.append(tf["R_norm"])
        anchors_mm.append(anchor)

        R_head_norm = tf["R_norm"] @ R_head
        normal = R_head_norm[:, 2] / max(float(np.linalg.norm(R_head_norm[:, 2])), 1e-9)
        pitch_n = np.arctan2(normal[1], np.hypot(normal[0], normal[2]))
        yaw_n = np.arctan2(normal[0], normal[2])
        norm_head_angles.append(np.array([pitch_n, yaw_n], dtype=np.float32))

    result: dict[str, object] = {
        "patches_rgb": np.stack(patches, axis=0),
        "W": np.stack(W_list, axis=0),
        "R_norm": np.stack(R_list, axis=0),
        "head_angles_norm": np.stack(norm_head_angles, axis=0),
        "eye_centers_cam_mm": np.stack(anchors_mm, axis=0),
        "camera_K": K,
    }
    if include_face:
        face_anchor = np.mean(anchors_mm, axis=0)
        tf_face = compute_perspective_transform(
            K, face_anchor, R_head,
            output_size=output_size,
            norm_focal_px=face_focal_px,
            norm_distance_mm=norm_distance_mm,
        )
        result["face_rgb"] = warp_perspective_patch(image_rgb, tf_face["W"], output_size=output_size)
        result["face_W"] = tf_face["W"]
        result["face_R_norm"] = tf_face["R_norm"]
    return result
