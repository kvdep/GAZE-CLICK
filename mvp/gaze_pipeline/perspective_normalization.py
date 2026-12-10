"""Perspective camera normalization (Zhang et al. / EVE virtual camera warp W) and angle transforms."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .vision import CONTOURS


PERSPECTIVE_NORM_VERSION = "v2_rigid_contour_foreshort"
DEFAULT_OUTPUT_SIZE = (128, 128)
DEFAULT_EYE_NORM_FOCAL_PX = 1800.0
DEFAULT_FACE_NORM_FOCAL_PX = 600.0
DEFAULT_NORM_DISTANCE_MM = 600.0
# Mean adult interpupillary distance (mm) used only as metric scale when 3D depth is unavailable.
DEFAULT_IPD_MM = 63.0

_EXIF_IFD_TAG = 0x8769
_EXIF_FOCAL_LENGTH_TAG = 37386
_EXIF_FOCAL_PLANE_X_RES_TAG = 41486
_EXIF_FOCAL_PLANE_Y_RES_TAG = 41487
_EXIF_FOCAL_PLANE_RES_UNIT_TAG = 41488
_EXIF_UNIT_TO_MM = {2: 25.4, 3: 10.0, 4: 1.0}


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


def camera_K_from_exif(
    image_path: str | Path,
    image_width: int,
    image_height: int,
) -> np.ndarray | None:
    """Compute exact pinhole intrinsics K from JPEG EXIF optics when present.

    Why: telephoto or DSLR corpora (e.g. ColumbiaGaze 85 mm) have focal lengths 3x longer
    than webcam heuristics; reading EXIF focal length and focal-plane resolution avoids
    distorting perspective warps W and off-axis virtual camera rotations R_norm.
    """
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None
            ifd = exif.get_ifd(_EXIF_IFD_TAG)
            if not ifd:
                return None
            fl_mm = ifd.get(_EXIF_FOCAL_LENGTH_TAG)
            fp_x = ifd.get(_EXIF_FOCAL_PLANE_X_RES_TAG)
            fp_y = ifd.get(_EXIF_FOCAL_PLANE_Y_RES_TAG)
            unit = int(ifd.get(_EXIF_FOCAL_PLANE_RES_UNIT_TAG, 2))
    except Exception:
        return None
    mm_per_unit = _EXIF_UNIT_TO_MM.get(unit)
    if fl_mm is None or fp_x is None or fp_y is None or mm_per_unit is None:
        return None
    fx = float(fl_mm) * (float(fp_x) / mm_per_unit)
    fy = float(fl_mm) * (float(fp_y) / mm_per_unit)
    if not (np.isfinite(fx) and np.isfinite(fy) and fx > 0.0 and fy > 0.0):
        return None
    return np.array(
        [
            [fx, 0.0, float(image_width) / 2.0],
            [0.0, fy, float(image_height) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _rigid_eye_centers_px(landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid eye-socket 2D centroids from eyelid contours (independent of pupil motion)."""
    pts = np.asarray(landmarks_px, dtype=np.float64)
    c_l = pts[CONTOURS["left"], :2].mean(axis=0)
    c_r = pts[CONTOURS["right"], :2].mean(axis=0)
    if not (np.isfinite(c_l).all() and np.isfinite(c_r).all()):
        raise ValueError("eye contour landmarks contain non-finite coordinates")
    return c_l, c_r


def _estimate_eye_depth_mm(
    c_l: np.ndarray,
    c_r: np.ndarray,
    K: np.ndarray,
    head_rotation_cv: np.ndarray | None,
    ipd_mm: float,
) -> float:
    """Estimate metric eye-plane depth Z (mm) via pinhole projection with head-yaw foreshortening.

    Why: under head yaw theta, the 2D inter-ocular distance shrinks by the projection of the
    3D head x-axis R_head[:, 0] onto the image plane (~cos theta). Correcting for foreshortening
    using exact pinhole differentials keeps normalized crop scale invariant across head poses.
    """
    ray_l = np.linalg.solve(K, np.array([c_l[0], c_l[1], 1.0], dtype=np.float64))
    ray_r = np.linalg.solve(K, np.array([c_r[0], c_r[1], 1.0], dtype=np.float64))
    obs_norm_span = float(np.linalg.norm(ray_l[:2] - ray_r[:2]))
    if not np.isfinite(obs_norm_span) or obs_norm_span < 1e-6:
        raise ValueError("inter-ocular span collapsed; cannot estimate 3D eye depth")

    if head_rotation_cv is not None:
        r_cv = np.asarray(head_rotation_cv, dtype=np.float64)
        if r_cv.shape == (3, 3) and np.isfinite(r_cv).all():
            ray_mid = 0.5 * (ray_l + ray_r)
            hx = r_cv[:, 0]
            # First-order pinhole differential of moving along hx in normalized image coords:
            # d(X/Z, Y/Z) = (hx_xy - ray_mid_xy * hx_z) * (ds / Z).
            proj_xy_per_mm = float(np.linalg.norm(hx[:2] - ray_mid[:2] * hx[2]))
            if proj_xy_per_mm > 1e-2:
                return float(ipd_mm) * proj_xy_per_mm / obs_norm_span

    return float(ipd_mm) / obs_norm_span


def estimate_3d_eye_center_from_landmarks(
    landmarks_px: np.ndarray,
    camera_K: np.ndarray,
    side: str,
    head_rotation_cv: np.ndarray | None = None,
    *,
    ipd_mm: float = DEFAULT_IPD_MM,
) -> np.ndarray:
    """Estimate rigid 3D eye-socket center in OpenCV camera mm from MediaPipe contour landmarks and K.

    Why: anchoring on the rigid eyelid contour centroid (not the moving iris) preserves the
    pupil-to-corner gaze signal, and omitting any artificial inward depth shift avoids large
    lateral crop offsets under oblique stereo camera viewpoints.
    """
    if side not in CONTOURS:
        raise ValueError("side must be 'left' or 'right'")
    K = np.asarray(camera_K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("camera_K must be a finite 3x3 matrix")
    if float(ipd_mm) <= 0.0:
        raise ValueError("ipd_mm must be positive")

    c_l, c_r = _rigid_eye_centers_px(landmarks_px)
    z_mm = _estimate_eye_depth_mm(c_l, c_r, K, head_rotation_cv, float(ipd_mm))
    uv = c_l if side == "left" else c_r
    ray = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0], dtype=np.float64))
    return ray * (z_mm / max(ray[2], 1e-9))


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


def _warp_eye_contour_mask(
    image_hw: tuple[int, int],
    landmarks_px: np.ndarray,
    side: str,
    W: np.ndarray,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Warp the eye contour polygon with the exact same homography W used for the RGB eye patch."""
    src_mask = np.zeros((int(image_hw[0]), int(image_hw[1])), dtype=np.uint8)
    contour = np.rint(np.asarray(landmarks_px, dtype=np.float64)[CONTOURS[side], :2]).astype(np.int32)
    cv2.fillPoly(src_mask, [contour], 255)
    out_h, out_w = int(output_size[0]), int(output_size[1])
    return cv2.warpPerspective(
        src_mask,
        np.asarray(W, dtype=np.float64),
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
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
    """Warp eye (and optionally face) patches and masks into roll-free canonical virtual cameras."""
    h, w = image_rgb.shape[:2]
    K = np.asarray(camera_K, dtype=np.float64) if camera_K is not None else estimate_camera_K(w, h)
    R_head = np.asarray(head_rotation_cv, dtype=np.float64)
    pts = np.asarray(landmarks_px, dtype=np.float64)

    patches = []
    masks_norm = []
    W_list = []
    R_list = []
    norm_head_angles = []
    anchors_mm = []
    for side in ("left", "right"):
        if eye_centers_cam_mm is not None and side in eye_centers_cam_mm:
            anchor = np.asarray(eye_centers_cam_mm[side], dtype=np.float64).reshape(3)
        else:
            anchor = estimate_3d_eye_center_from_landmarks(
                pts, K, side, head_rotation_cv=R_head,
            )
        tf = compute_perspective_transform(
            K, anchor, R_head,
            output_size=output_size,
            norm_focal_px=eye_focal_px,
            norm_distance_mm=norm_distance_mm,
        )
        patches.append(warp_perspective_patch(image_rgb, tf["W"], output_size=output_size))
        masks_norm.append(_warp_eye_contour_mask((h, w), pts, side, tf["W"], output_size))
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
        "masks_norm": np.stack(masks_norm, axis=0),
        "W": np.stack(W_list, axis=0),
        "R_norm": np.stack(R_list, axis=0),
        "head_angles_norm": np.stack(norm_head_angles, axis=0),
        "eye_centers_cam_mm": np.stack(anchors_mm, axis=0),
        "camera_K": K,
    }
    if include_face:
        # Center the face virtual camera on the geometric centroid of all detected facial landmarks
        # (instead of the eye midpoint, which crops the lower face, or any single fragile landmark ID).
        face_uv = pts[:, :2].mean(axis=0)
        z_face_mm = float(np.mean([a[2] for a in anchors_mm]))
        face_ray = np.linalg.solve(K, np.array([face_uv[0], face_uv[1], 1.0], dtype=np.float64))
        face_anchor = face_ray * (z_face_mm / max(face_ray[2], 1e-9))
        tf_face = compute_perspective_transform(
            K, face_anchor, R_head,
            output_size=output_size,
            norm_focal_px=face_focal_px,
            norm_distance_mm=norm_distance_mm,
        )
        result["face_rgb"] = warp_perspective_patch(image_rgb, tf_face["W"], output_size=output_size)
        result["face_W"] = tf_face["W"]
        result["face_R_norm"] = tf_face["R_norm"]
        result["face_center_cam_mm"] = face_anchor
    return result
