"""Dataset adapters for SYNTHETIC_OWN videos and still-image gaze corpora."""
from pathlib import Path
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augmentation_selection import augment_eye_streams
from .perspective_normalization import PERSPECTIVE_NORM_VERSION, normalize_frame_perspective, rotate_pitchyaw
from .vision import FaceFrameUnavailableError


def synthetic_camera_angles_to_model(pitch_deg, yaw_deg):
    """Convert synthetic eye-to-target camera angles to the model's reverse ray.

    The generator defines pitch as asin(-y_camera). The model's vector decoder
    uses +sin(pitch), so leaving pitch unchanged already accounts for the
    camera-y-down sign. Reversing the ray therefore adds pi to yaw only.
    """
    pitch = np.deg2rad(np.asarray(pitch_deg, dtype=np.float64))
    yaw = np.deg2rad(np.asarray(yaw_deg, dtype=np.float64))
    reverse_yaw = (yaw + 2.0 * np.pi) % (2.0 * np.pi) - np.pi
    result = np.stack(np.broadcast_arrays(pitch, reverse_yaw), axis=-1)
    if not np.isfinite(result).all():
        raise ValueError('synthetic gaze labels contain non-finite angles')
    return result.astype(np.float32)


def eve_normalized_to_camera_model_target(gaze_angles, normalization_rotation):
    """Map EVE normalized gaze labels back to the raw camera coordinate frame.

    EVE's pitch/yaw decoder is ``(cos(pitch)*sin(yaw), sin(pitch),
    cos(pitch)*cos(yaw))``. EVE maps the raw camera direction into normalized
    coordinates with ``R`` and maps predictions back with ``R.T``; its screen
    projection negates the decoded vector to obtain the eye-to-screen ray.
    This function keeps the model's reverse-ray target and applies ``R.T``
    once, without changing only the vertical component.
    """
    angles = np.asarray(gaze_angles, dtype=np.float64)
    rotation = np.asarray(normalization_rotation, dtype=np.float64)
    if angles.shape[-1] != 2 or rotation.shape[-2:] != (3, 3):
        raise ValueError('expected gaze angles (...,2) and normalization rotations (...,3,3)')
    if not np.isfinite(angles).all() or not np.isfinite(rotation).all():
        raise ValueError('EVE gaze angles and rotations must be finite')
    pitch, yaw = angles[..., 0], angles[..., 1]
    normalized_reverse = np.stack((np.cos(pitch) * np.sin(yaw),
                                   np.sin(pitch),
                                   np.cos(pitch) * np.cos(yaw)), axis=-1)
    camera_reverse = np.einsum('...ji,...j->...i', rotation, normalized_reverse)
    norm = np.linalg.norm(camera_reverse, axis=-1, keepdims=True)
    if np.any(norm < 1e-9):
        raise ValueError('EVE rotation produced a zero gaze vector')
    camera_reverse /= norm
    model_pitch = np.arcsin(np.clip(camera_reverse[..., 1], -1.0, 1.0))
    model_yaw = np.arctan2(camera_reverse[..., 0], camera_reverse[..., 2])
    return np.stack((model_pitch, model_yaw), axis=-1).astype(np.float32)


def photo_gaze_angles_to_model(pitch_rad, yaw_rad, pitch_sign=1.0, yaw_sign=1.0):
    """Apply the source-verified pitch and yaw signs while preserving radians."""
    pitch = np.asarray(pitch_rad, dtype=np.float64)
    yaw = np.asarray(yaw_rad, dtype=np.float64)
    sign_p = float(pitch_sign)
    sign_y = float(yaw_sign)
    if sign_p not in (-1.0, 1.0) or sign_y not in (-1.0, 1.0):
        raise ValueError('pitch_sign and yaw_sign must each be either -1.0 or 1.0')
    if not np.isfinite(pitch).all() or not np.isfinite(yaw).all():
        raise ValueError('photo gaze angles must be finite')
    transformed_pitch, transformed_yaw = np.broadcast_arrays(pitch * sign_p, yaw * sign_y)
    return np.stack((transformed_pitch, transformed_yaw), axis=-1).astype(np.float32)


def deterministic_subject_splits(subjects, seed=42, train_fraction=0.8, validation_fraction=0.1):
    """Make a reproducible participant split and return each exact subject list."""
    subjects = sorted({str(subject) for subject in subjects})
    if len(subjects) < 3:
        raise ValueError('at least three subjects are required for train/validation/test splits')
    shuffled = np.asarray(subjects, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    n_train = max(1, int(np.floor(len(subjects) * train_fraction)))
    n_validation = max(1, int(np.floor(len(subjects) * validation_fraction)))
    if n_train + n_validation >= len(subjects):
        n_train = len(subjects) - n_validation - 1
    return {
        'train': sorted(shuffled[:n_train].tolist()),
        'val': sorted(shuffled[n_train:n_train + n_validation].tolist()),
        'test': sorted(shuffled[n_train + n_validation:].tolist()),
    }


def _empty_face_frame(extractor, with_faces):
    height, width = map(int, getattr(extractor, 'size', (128, 128)))
    result = {
        'patches': np.zeros((2, height, width, 4), dtype=np.uint8),
        'masks': np.zeros((2, height, width), dtype=np.uint8),
        'head_angles_rad': np.zeros(2, dtype=np.float32),
        'norm_head_angles': np.zeros((2, 2), dtype=np.float32),
        'R_norm': np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy(),
        '_frame_valid': False,
    }
    if with_faces:
        result['face_patch'] = np.zeros((height, width, 3), dtype=np.uint8)
        result['norm_face_patch'] = np.zeros((height, width, 3), dtype=np.uint8)
    return result


def _read_clip(cap, frame_indices, extractor, with_faces, frame_cache=None,
               cache_namespace=None, cache_capacity=0, allow_missing_face_frames=False,
               perspective_normalization=False, camera_K=None, crop_cache=None, cap_path=None):
    patches, faces, masks, heads, frame_validity, r_norms = [], [], [], [], [], []
    if not frame_indices:
        raise ValueError('empty frame window')
    previous_index = None
    output_size = tuple(int(v) for v in getattr(extractor, 'size', (128, 128)))
    owned_cap = None
    try:
        for frame_index in frame_indices:
            frame_index = int(frame_index)
            norm_tag = PERSPECTIVE_NORM_VERSION if perspective_normalization else 'raw'
            cache_key = (str(cache_namespace), frame_index, bool(perspective_normalization))
            disk_key = (
                f"{cache_namespace}|{frame_index}|p{int(bool(perspective_normalization))}|s{output_size[0]}x{output_size[1]}|{norm_tag}"
                if crop_cache is not None and cache_namespace is not None
                else None
            )
            processed = frame_cache.get(cache_key) if frame_cache is not None else None
            if processed is not None:
                frame_cache.move_to_end(cache_key)
                if cap is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index + 1)
                previous_index = None
            elif disk_key is not None:
                cached_disk = crop_cache.get(disk_key)
                if cached_disk is not None:
                    patches.append(cached_disk['patches'])
                    heads.append(cached_disk['head_angles'])
                    r_norms.append(cached_disk['r_norms'])
                    masks.append(cached_disk['masks'])
                    frame_validity.append(bool(cached_disk['frame_valid']))
                    if with_faces:
                        faces.append(cached_disk['face_patch'])
                    previous_index = None
                    continue

            if processed is None:
                if cap is None:
                    if owned_cap is None:
                        owned_cap = cv2.VideoCapture(str(cap_path))
                        if not owned_cap.isOpened():
                            raise FileNotFoundError(f'cannot open video capture: {cap_path}')
                    active_cap = owned_cap
                else:
                    active_cap = cap
                if previous_index is None or frame_index != previous_index + 1:
                    active_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, bgr = active_cap.read()
                if not ok:
                    raise ValueError(f'cannot decode video frame {frame_index}')
                previous_index = frame_index
                need_face = bool(with_faces or disk_key is not None)
                try:
                    processed = extractor(bgr)
                    if processed['head_angles_rad'] is None:
                        raise FaceFrameUnavailableError(
                            f'MediaPipe returned no face pose at frame {frame_index}'
                        )
                    if perspective_normalization:
                        if processed.get('head_rotation_cv') is None:
                            raise FaceFrameUnavailableError(
                                f'MediaPipe returned no rotation matrix at frame {frame_index}'
                            )
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        persp = normalize_frame_perspective(
                            rgb,
                            processed['landmarks_px'],
                            processed['head_rotation_cv'],
                            camera_K=camera_K,
                            output_size=output_size,
                            include_face=need_face,
                        )
                        processed = dict(processed)
                        processed['norm_patches'] = persp['patches_rgb']
                        processed['norm_masks'] = persp['masks_norm']
                        processed['norm_head_angles'] = persp['head_angles_norm']
                        processed['R_norm'] = persp['R_norm'].astype(np.float32)
                        processed['eye_centers_cam_mm'] = persp['eye_centers_cam_mm'].astype(np.float32)
                        if need_face:
                            processed['norm_face_patch'] = persp['face_rgb']
                except FaceFrameUnavailableError:
                    if not allow_missing_face_frames:
                        raise
                    processed = _empty_face_frame(extractor, need_face)
                else:
                    processed['_frame_valid'] = True

                if disk_key is not None:
                    if perspective_normalization and processed.get('_frame_valid', True):
                        c_patches = processed['norm_patches']
                        c_masks = processed['norm_masks']
                        c_heads = processed['norm_head_angles']
                        c_r = processed['R_norm']
                        c_face = processed['norm_face_patch']
                    elif perspective_normalization:
                        c_patches = processed['patches'][..., :3]
                        c_masks = processed['masks']
                        c_heads = processed['norm_head_angles']
                        c_r = processed['R_norm']
                        c_face = processed['norm_face_patch']
                    else:
                        c_patches = processed['patches'][..., :3]
                        c_masks = processed['masks']
                        c_heads = np.broadcast_to(processed['head_angles_rad'], (2, 2)).copy()
                        c_r = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()
                        c_face = processed['face_patch']
                    cache_entry = {
                        'patches': c_patches,
                        'face_patch': c_face,
                        'masks': c_masks,
                        'head_angles': c_heads,
                        'r_norms': c_r,
                        'frame_valid': bool(processed.get('_frame_valid', True)),
                    }
                    if 'eye_centers_cam_mm' in processed:
                        cache_entry['eye_centers_cam_mm'] = processed['eye_centers_cam_mm']
                    crop_cache.put(disk_key, cache_entry)

            if frame_cache is not None and cache_capacity > 0:
                frame_cache[cache_key] = processed
                frame_cache.move_to_end(cache_key)
                while len(frame_cache) > cache_capacity:
                    frame_cache.popitem(last=False)
            if perspective_normalization and processed.get('_frame_valid', True):
                patches.append(processed['norm_patches'])
                heads.append(processed['norm_head_angles'])
                r_norms.append(processed['R_norm'])
                masks.append(processed['norm_masks'])
            elif perspective_normalization:
                patches.append(processed['patches'][..., :3])
                heads.append(processed['norm_head_angles'])
                r_norms.append(processed['R_norm'])
                masks.append(processed['masks'])
            else:
                patches.append(processed['patches'][..., :3])
                heads.append(processed['head_angles_rad'])
                masks.append(processed['masks'])
            frame_validity.append(bool(processed.get('_frame_valid', True)))
            if with_faces:
                if perspective_normalization and 'norm_face_patch' in processed:
                    faces.append(processed['norm_face_patch'])
                else:
                    faces.append(processed['face_patch'])
    finally:
        if owned_cap is not None:
            owned_cap.release()
    result = (np.asarray(patches), np.asarray(faces), np.asarray(masks), np.asarray(heads))
    if perspective_normalization:
        if allow_missing_face_frames:
            return (*result, np.asarray(frame_validity, dtype=bool), np.asarray(r_norms, dtype=np.float32))
        return (*result, np.asarray(r_norms, dtype=np.float32))
    if allow_missing_face_frames:
        return (*result, np.asarray(frame_validity, dtype=bool))
    return result


class SyntheticOwnVideoDataset(Dataset):
    """Two synchronized SYNTHETIC_OWN camera streams with per-frame gaze labels."""

    COLUMNS = [
        'subject', 'take_id', 'frame_id', 'timestamp_sec', 'video_file',
        'por_screen_x_px', 'por_screen_y_px',
        'target_world_x_cm', 'target_world_y_cm', 'target_world_z_cm',
        'gaze_left_cam_pitch_deg', 'gaze_left_cam_yaw_deg',
        'gaze_right_cam_pitch_deg', 'gaze_right_cam_yaw_deg',
        'eye_left_world_x_cm', 'eye_left_world_y_cm', 'eye_left_world_z_cm',
        'eye_right_world_x_cm', 'eye_right_world_y_cm', 'eye_right_world_z_cm',
        'eye_left_px_u', 'eye_left_px_v', 'eye_right_px_u', 'eye_right_px_v',
        'is_eye_left_visible', 'is_eye_right_visible', 'is_valid_sample',
    ]

    def __init__(self, root, extractor, split='train', subjects=None, length=32, stride=8,
                 frame_step=2, seed=42, augmentation_configs=None, max_augmentations=2,
                 include_faces=False, frame_cache_capacity=128,
                 perspective_normalization=False, camera_K=None, crop_cache=None):
        self.root = Path(root)
        self.extractor = extractor
        self.length = int(length)
        self.stride = int(stride)
        self.frame_step = int(frame_step)
        self.seed = int(seed)
        self.epoch = 0
        self.augmentation_configs = augmentation_configs
        self.max_augmentations = int(max_augmentations)
        self.include_faces = bool(include_faces)
        self.perspective_normalization = bool(perspective_normalization)
        self.camera_K = None if camera_K is None else np.asarray(camera_K, dtype=np.float64)
        self.crop_cache = crop_cache
        self.frame_cache_capacity = int(frame_cache_capacity)
        if self.frame_cache_capacity < 0:
            raise ValueError('frame_cache_capacity must be non-negative')
        self.frame_cache = OrderedDict()
        if self.length < 1 or self.stride < 1 or self.frame_step < 1:
            raise ValueError('length, stride, and frame_step must be positive')

        left = pd.read_parquet(self.root / 'cam_left/metadata.parquet', columns=self.COLUMNS)
        right = pd.read_parquet(self.root / 'cam_right/metadata.parquet', columns=self.COLUMNS)
        available_subjects = sorted(set(left['subject'].astype(str)) & set(right['subject'].astype(str)))
        self.subject_splits = deterministic_subject_splits(available_subjects, seed=seed)
        chosen_subjects = sorted(set(subjects)) if subjects is not None else self.subject_splits[split]
        if split not in ('train', 'val', 'test'):
            raise ValueError("split must be 'train', 'val', or 'test'")
        if not set(chosen_subjects).issubset(available_subjects):
            raise ValueError('selected SYNTHETIC_OWN subject is absent from both camera metadata files')
        left = left[left['subject'].astype(str).isin(chosen_subjects)].copy()
        right = right[right['subject'].astype(str).isin(chosen_subjects)].copy()
        keys = ['subject', 'take_id', 'frame_id']
        self.rows = left.merge(right, on=keys, suffixes=('_leftcam', '_rightcam'), validate='one_to_one')
        self.rows = self.rows.sort_values(keys, kind='stable').reset_index(drop=True)
        self.rows['timestamp_delta_sec'] = self.rows['timestamp_sec_leftcam'] - self.rows['timestamp_sec_rightcam']
        if self.rows['timestamp_delta_sec'].abs().max() > 1e-6:
            raise ValueError('left/right SYNTHETIC_OWN timestamps differ by more than 1 microsecond')
        screen_values_left = self.rows[[
            'por_screen_x_px_leftcam', 'por_screen_y_px_leftcam',
            'target_world_x_cm_leftcam', 'target_world_y_cm_leftcam', 'target_world_z_cm_leftcam',
        ]].to_numpy(dtype=np.float64)
        screen_values_right = self.rows[[
            'por_screen_x_px_rightcam', 'por_screen_y_px_rightcam',
            'target_world_x_cm_rightcam', 'target_world_y_cm_rightcam', 'target_world_z_cm_rightcam',
        ]].to_numpy(dtype=np.float64)
        if not np.allclose(screen_values_left, screen_values_right, rtol=0.0, atol=1e-3):
            raise ValueError('left/right SYNTHETIC_OWN metadata disagree on the target screen label')

        self.windows = []
        self.recording_ids = []
        for (subject, take_id), group in self.rows.groupby(['subject', 'take_id'], sort=True):
            group = group.sort_values('frame_id', kind='stable')
            row_indices = group.index.to_numpy(dtype=np.int64)[::self.frame_step]
            for start in range(0, len(row_indices) - self.length + 1, self.stride):
                window = row_indices[start:start + self.length]
                frame_ids = self.rows.loc[window, 'frame_id'].to_numpy(dtype=np.int64)
                if not np.all(np.diff(frame_ids) == self.frame_step):
                    continue
                self.windows.append(window)
                self.recording_ids.append(f'{subject}_take{int(take_id):02d}')
        if not self.windows:
            raise ValueError(f'no complete SYNTHETIC_OWN windows for split={split} subjects={chosen_subjects}')
        self.subjects = chosen_subjects

    def __len__(self):
        return len(self.windows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        window_indices = self.windows[index]
        rows = self.rows.loc[window_indices].reset_index(drop=True)
        video_paths = [
            self.root / 'cam_left' / str(rows.video_file_leftcam.iloc[0]),
            self.root / 'cam_right' / str(rows.video_file_rightcam.iloc[0]),
        ]
        if self.crop_cache is None:
            caps = [cv2.VideoCapture(str(path)) for path in video_paths]
            if not all(cap.isOpened() for cap in caps):
                for cap in caps:
                    cap.release()
                raise FileNotFoundError(f'cannot open SYNTHETIC_OWN stereo videos: {video_paths}')
        else:
            caps = [None, None]

        images, faces, masks, heads, targets, valid, frame_pairs, timestamps = [], [], [], [], [], [], [], []
        centers = []
        norm_rotations = []
        try:
            frame_ids = rows['frame_id'].astype(int).tolist()
            view_results = [
                _read_clip(
                    cap, frame_ids, self.extractor, self.include_faces,
                    frame_cache=self.frame_cache,
                    cache_namespace=video_paths[camera_index],
                    cache_capacity=self.frame_cache_capacity,
                    allow_missing_face_frames=True,
                    perspective_normalization=self.perspective_normalization,
                    camera_K=self.camera_K,
                    crop_cache=self.crop_cache,
                    cap_path=video_paths[camera_index],
                )
                for camera_index, cap in enumerate(caps)
            ]
        finally:
            for cap in caps:
                if cap is not None:
                    cap.release()

        for time_index, row in rows.iterrows():
            frame_images, frame_faces, frame_masks, frame_heads, frame_targets, frame_valid, frame_centers = [], [], [], [], [], [], []
            frame_rotations = []
            for camera_index, (suffix, processed) in enumerate(zip(('leftcam', 'rightcam'), view_results)):
                if self.perspective_normalization:
                    camera_patches, camera_faces, camera_masks, camera_heads, camera_frame_valid, camera_r_norms = processed
                    frame_heads.extend([camera_heads[time_index, 0], camera_heads[time_index, 1]])
                    cam_r_eye = camera_r_norms[time_index]
                else:
                    camera_patches, camera_faces, camera_masks, camera_heads, camera_frame_valid = processed
                    frame_heads.extend([camera_heads[time_index]] * 2)
                    cam_r_eye = None
                frame_images.extend(camera_patches[time_index])
                frame_masks.extend(camera_masks[time_index])
                if self.include_faces:
                    frame_faces.append(camera_faces[time_index])
                for eye_idx, eye in enumerate(('left', 'right')):
                    pitch = row[f'gaze_{eye}_cam_pitch_deg_{suffix}']
                    yaw = row[f'gaze_{eye}_cam_yaw_deg_{suffix}']
                    target_angles = synthetic_camera_angles_to_model(pitch, yaw)
                    if cam_r_eye is not None:
                        target_angles = rotate_pitchyaw(target_angles, cam_r_eye[eye_idx])
                        frame_rotations.append(cam_r_eye[eye_idx])
                    frame_targets.append(target_angles)
                    is_visible = bool(row[f'is_eye_{eye}_visible_{suffix}'])
                    camera_valid = bool(row[f'is_valid_sample_{suffix}'])
                    frame_valid.append(
                        camera_frame_valid[time_index] and camera_valid and is_visible and
                        np.isfinite([pitch, yaw]).all()
                    )
                    frame_centers.append([
                        float(row[f'eye_{eye}_world_{axis}_cm_{suffix}']) * 10.0 for axis in 'xyz'
                    ])
            images.append(frame_images)
            masks.append(frame_masks)
            heads.append(frame_heads)
            targets.append(frame_targets)
            valid.append(frame_valid)
            centers.append(frame_centers)
            if cam_r_eye is not None:
                norm_rotations.append(frame_rotations)
            if self.include_faces:
                faces.append(frame_faces)
            frame_id = int(row.frame_id)
            frame_pairs.append([frame_id, frame_id])
            timestamps.append([float(row.timestamp_sec_leftcam), float(row.timestamp_sec_rightcam)])

        images = np.asarray(images, dtype=np.uint8)
        if self.include_faces:
            images = np.concatenate((images, np.asarray(faces, dtype=np.uint8)), axis=1)
        seed = self.seed + self.epoch * len(self) + int(index)
        selected = []
        if self.augmentation_configs is not None:
            images, selected = augment_eye_streams(images, self.augmentation_configs, self.max_augmentations, seed)
        images = images.transpose(0, 1, 4, 2, 3).astype(np.float32) * (2.0 / 255.0) - 1.0
        result = {
            'images': torch.from_numpy(images[:, :4]),
            'head_angles': torch.from_numpy(np.asarray(heads, dtype=np.float32)),
            'targets': torch.from_numpy(np.asarray(targets, dtype=np.float32)),
            'valid': torch.from_numpy(np.asarray(valid, dtype=bool)),
            'masks': torch.from_numpy(np.asarray(masks, dtype=np.uint8)),
            'frame_pairs': torch.tensor(frame_pairs, dtype=torch.int64),
            'timestamps': torch.tensor(timestamps, dtype=torch.float64),
            'eye_centers_world_mm': torch.tensor(centers, dtype=torch.float32),
            'target_world_mm': torch.from_numpy(
                rows[[
                    'target_world_x_cm_leftcam',
                    'target_world_y_cm_leftcam',
                    'target_world_z_cm_leftcam',
                ]].to_numpy(dtype=np.float32).copy() * 10.0
            ),
            'screen_targets_px': torch.from_numpy(
                rows[['por_screen_x_px_leftcam', 'por_screen_y_px_leftcam']]
                .to_numpy(dtype=np.float32).copy()
            ),
            'eye_centers_image_px': torch.from_numpy(np.asarray([
                [
                    [float(row[f'eye_{eye}_px_{axis}_{suffix}']) for axis in ('u', 'v')]
                    for suffix in ('leftcam', 'rightcam')
                    for eye in ('left', 'right')
                ]
                for _, row in rows.iterrows()
            ], dtype=np.float32)),
            'augmentation_seed': seed,
            'augmentation_names': ','.join(selected),
            'recording': self.recording_ids[index],
            'source': 'SYNTHETIC_OWN',
        }
        if self.include_faces:
            result['faces'] = torch.from_numpy(images[:, 4:])
        if self.perspective_normalization:
            result['norm_rotations'] = torch.from_numpy(np.asarray(norm_rotations, dtype=np.float32))
        return result


class PhotoGazeDataset(Dataset):
    """Single-image gaze samples with a declared pitch convention; models receive T=1."""

    def __init__(self, name, metadata_path, image_root, image_path_column, subject_column,
                 pitch_column, yaw_column, extractor, split='train', seed=42,
                 subject_path_column=None, subject_split=None, augmentation_configs=None,
                 max_augmentations=2, max_abs_pitch=np.pi / 2, max_abs_yaw=np.pi / 2,
                 pitch_sign=1.0, yaw_sign=1.0, perspective_normalization=False, camera_K=None,
                 camera_K_resolver=None, crop_cache=None, target_3d_columns=None):
        self.name = str(name)
        self.image_root = Path(image_root)
        self.image_path_column = image_path_column
        self.subject_path_column = subject_path_column
        self.extractor = extractor
        self.augmentation_configs = augmentation_configs
        self.max_augmentations = int(max_augmentations)
        self.seed = int(seed)
        self.epoch = 0
        self.pitch_sign = float(pitch_sign)
        self.yaw_sign = float(yaw_sign)
        self.perspective_normalization = bool(perspective_normalization)
        self.camera_K = None if camera_K is None else np.asarray(camera_K, dtype=np.float64)
        self.camera_K_resolver = camera_K_resolver
        self.crop_cache = crop_cache
        self.target_3d_columns = tuple(target_3d_columns) if target_3d_columns is not None else None
        if self.target_3d_columns is not None and len(self.target_3d_columns) != 3:
            raise ValueError('target_3d_columns must be a 3-tuple of (x_mm, y_mm, z_mm) column names')
        if self.pitch_sign not in (-1.0, 1.0) or self.yaw_sign not in (-1.0, 1.0):
            raise ValueError('pitch_sign and yaw_sign must each be either -1.0 or 1.0')
        if isinstance(metadata_path, pd.DataFrame):
            data = metadata_path.copy()
        else:
            path = Path(metadata_path)
            data = pd.read_csv(path) if path.suffix.lower() == '.csv' else pd.read_parquet(path)
        required = {image_path_column, subject_column, pitch_column, yaw_column}
        if self.target_3d_columns is not None:
            required.update(self.target_3d_columns)
        missing = sorted(required - set(data.columns))
        if missing:
            raise ValueError(f'{self.name} metadata lacks required fields: {missing}')
        data = data.copy()
        self.metadata_rows = len(data)
        resolved_paths = [self.image_path(row) for _, row in data.iterrows()]
        image_exists = np.asarray([path.is_file() for path in resolved_paths], dtype=bool)
        self.missing_image_count = int((~image_exists).sum())
        self.missing_image_examples = [str(path) for path, exists in zip(resolved_paths, image_exists)
                                       if not exists][:20]
        data['_resolved_image_path'] = [str(path) for path in resolved_paths]
        data = data.loc[image_exists].reset_index(drop=True)
        data['_pitch_model'] = pd.to_numeric(data[pitch_column], errors='coerce')
        data['_yaw_model'] = pd.to_numeric(data[yaw_column], errors='coerce')
        label_valid = (np.isfinite(data['_pitch_model']) & np.isfinite(data['_yaw_model']) &
                       (data['_pitch_model'].abs() < max_abs_pitch) & (data['_yaw_model'].abs() < max_abs_yaw))
        self.label_filtered = int((~label_valid).sum())
        data = data.loc[label_valid].reset_index(drop=True)
        subjects = data[subject_column].astype(str).unique().tolist()
        if subject_split is not None:
            if split not in subject_split:
                raise ValueError(f'{self.name} subject split has no {split!r} entry')
            chosen = {str(x) for x in subject_split[split]}
        else:
            self.subject_splits = deterministic_subject_splits(subjects, seed=seed)
            if split not in self.subject_splits:
                raise ValueError("split must be 'train', 'val', or 'test'")
            chosen = set(self.subject_splits[split])
        self.subject_column = subject_column
        self.rows = data[data[subject_column].astype(str).isin(chosen)].reset_index(drop=True)
        self.split_subjects = sorted(chosen)
        if self.rows.empty:
            raise ValueError(f'{self.name} has no labelled images for split={split}')

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def image_path(self, row):
        relative = Path(str(row[self.image_path_column]).replace('\\', '/'))
        if relative.is_absolute():
            return relative
        if self.subject_path_column is not None:
            return self.image_root / str(row[self.subject_path_column]) / relative
        return self.image_root / relative

    def _per_eye_camera_target(self, row, eye_anchor_cam_mm: np.ndarray | None, fallback_target: np.ndarray) -> np.ndarray:
        """Compute exact per-eye 3D reverse-ray (pitch, yaw) when 3D target coords exist.

        Why: datasets like MPIIFaceGaze annotate a single face-center-to-target vector, which
        introduces ~3.5 deg horizontal parallax per eye at 50 cm; using (eye_anchor - target_3d)
        removes that parallax without dataset-specific hardcoding.
        """
        if self.target_3d_columns is None or eye_anchor_cam_mm is None:
            return fallback_target
        tgt = np.array([float(row[c]) for c in self.target_3d_columns], dtype=np.float64)
        anc = np.asarray(eye_anchor_cam_mm, dtype=np.float64).reshape(3)
        if not (np.isfinite(tgt).all() and np.isfinite(anc).all()):
            return fallback_target
        rev = anc - tgt
        norm = float(np.linalg.norm(rev))
        if norm < 1e-6:
            return fallback_target
        unit = rev / norm
        pitch = float(np.arcsin(np.clip(unit[1], -1.0, 1.0)))
        yaw = float(np.arctan2(unit[0], unit[2]))
        return np.array([pitch, yaw], dtype=np.float32)

    def __getitem__(self, index):
        row = self.rows.iloc[int(index)]
        path = Path(row['_resolved_image_path'])
        if not path.is_file():
            raise FileNotFoundError(f'{self.name} image is missing: {path}')

        target = photo_gaze_angles_to_model(
            float(row['_pitch_model']), float(row['_yaw_model']),
            pitch_sign=self.pitch_sign, yaw_sign=self.yaw_sign,
        )
        size = getattr(self.extractor, 'size', (128, 128))
        out_size = (int(size), int(size)) if np.isscalar(size) else (int(size[0]), int(size[1]))
        norm_tag = PERSPECTIVE_NORM_VERSION if self.perspective_normalization else 'raw'
        disk_key = (
            f"{self.name}|{path.as_posix()}|p{int(bool(self.perspective_normalization))}|s{out_size[0]}x{out_size[1]}|{norm_tag}"
            if self.crop_cache is not None
            else None
        )
        cached = self.crop_cache.get(disk_key) if disk_key is not None else None
        if cached is not None:
            face_detected = bool(cached['frame_valid'])
            images = cached['patches'][None]
            face_patch = cached['face_patch']
            head_angles = cached['head_angles'][None]
            norm_rotations = cached['r_norms'].astype(np.float32)[None]
            masks = cached['masks']
            eye_centers = cached.get('eye_centers_cam_mm')
            if face_detected and self.perspective_normalization:
                target_pair = np.stack([
                    rotate_pitchyaw(
                        self._per_eye_camera_target(
                            row,
                            None if eye_centers is None else eye_centers[eye_idx],
                            target,
                        ),
                        cached['r_norms'][eye_idx],
                    )
                    for eye_idx in range(2)
                ], axis=0)[None]
            else:
                target_pair = np.broadcast_to(target, (1, 2, 2)).copy()
        else:
            encoded = np.fromfile(path, dtype=np.uint8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f'{self.name} image cannot be decoded: {path}')
            try:
                processed = self.extractor(bgr)
                face_detected = True
            except FaceFrameUnavailableError:
                height, width = out_size
                processed = {
                    'patches': np.zeros((2, height, width, 3), dtype=np.uint8),
                    'masks': np.zeros((2, height, width), dtype=np.uint8),
                    'head_angles_rad': np.zeros(2, dtype=np.float32),
                    'face_patch': np.zeros((height, width, 3), dtype=np.uint8),
                }
                face_detected = False
            if processed['head_angles_rad'] is None:
                raise ValueError(f'MediaPipe returned no pose for {self.name} image: {path}')

            norm_rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 2, 3, 3)).copy()
            masks = processed['masks']
            eye_centers = None
            if face_detected and self.perspective_normalization:
                if processed.get('head_rotation_cv') is None:
                    raise ValueError(f'MediaPipe returned no rotation matrix for {self.name} image: {path}')
                cam_K = (
                    self.camera_K_resolver(row, bgr.shape[1], bgr.shape[0])
                    if self.camera_K_resolver is not None
                    else self.camera_K
                )
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                persp = normalize_frame_perspective(
                    rgb,
                    processed['landmarks_px'],
                    processed['head_rotation_cv'],
                    camera_K=cam_K,
                    output_size=out_size,
                    include_face=True,
                )
                images = persp['patches_rgb'][None]
                masks = persp['masks_norm']
                face_patch = persp['face_rgb']
                head_angles = persp['head_angles_norm'][None]
                norm_rotations = persp['R_norm'].astype(np.float32)[None]
                eye_centers = persp['eye_centers_cam_mm'].astype(np.float32)
                target_pair = np.stack([
                    rotate_pitchyaw(
                        self._per_eye_camera_target(row, eye_centers[eye_idx], target),
                        persp['R_norm'][eye_idx],
                    )
                    for eye_idx in range(2)
                ], axis=0)[None]
            else:
                images = processed['patches'][..., :3][None]
                face_patch = processed['face_patch']
                head_angles = np.broadcast_to(processed['head_angles_rad'], (1, 2, 2)).copy()
                target_pair = np.broadcast_to(target, (1, 2, 2)).copy()

            if disk_key is not None:
                cache_entry = {
                    'patches': images[0],
                    'face_patch': face_patch,
                    'masks': masks,
                    'head_angles': head_angles[0],
                    'r_norms': norm_rotations[0],
                    'frame_valid': face_detected,
                }
                if eye_centers is not None:
                    cache_entry['eye_centers_cam_mm'] = eye_centers
                self.crop_cache.put(disk_key, cache_entry)

        seed = self.seed + self.epoch * len(self) + int(index)
        selected = []
        combined = np.concatenate((images, face_patch[None, None]), axis=1)
        if face_detected and self.augmentation_configs is not None:
            combined, selected = augment_eye_streams(combined, self.augmentation_configs, self.max_augmentations, seed)
        combined = combined.transpose(0, 1, 4, 2, 3).astype(np.float32) * (2.0 / 255.0) - 1.0
        result = {
            'images': torch.from_numpy(combined[:, :2]),
            'head_angles': torch.from_numpy(head_angles.astype(np.float32)),
            'targets': torch.from_numpy(target_pair.astype(np.float32)),
            'valid': torch.full((1, 2), face_detected, dtype=torch.bool),
            'face_detection_valid': torch.tensor(face_detected, dtype=torch.bool),
            'masks': torch.from_numpy(masks[None]),
            'faces': torch.from_numpy(combined[:, 2:]),
            'frame_pairs': torch.zeros((1, 2), dtype=torch.int64),
            'timestamps': torch.zeros((1, 2), dtype=torch.float64),
            'augmentation_seed': seed,
            'augmentation_names': ','.join(selected),
            'recording': f'{self.name}:{row[self.subject_column]}:{index}',
            'source': self.name,
            'image_path': str(path),
        }
        if self.perspective_normalization:
            result['norm_rotations'] = torch.from_numpy(norm_rotations)
        return result


def extract_dataset_subject_ids(dataset) -> list[str]:
    """Return one subject identifier string per dataset sample for balanced sampling."""
    if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
        parent_ids = extract_dataset_subject_ids(dataset.dataset)
        return [parent_ids[int(i)] for i in dataset.indices]
    if hasattr(dataset, 'datasets'):
        subjects: list[str] = []
        for child in dataset.datasets:
            subjects.extend(extract_dataset_subject_ids(child))
        return subjects
    if hasattr(dataset, 'folder') and hasattr(dataset, 'windows'):
        return [str(dataset.folder.parent.name)] * len(dataset)
    if hasattr(dataset, 'windows') and hasattr(dataset, 'rows') and 'subject' in dataset.rows.columns:
        return [str(dataset.rows.loc[win[0], 'subject']) for win in dataset.windows]
    if hasattr(dataset, 'subject_column') and hasattr(dataset, 'rows'):
        return dataset.rows[dataset.subject_column].astype(str).tolist()
    raise TypeError(f'Cannot extract subject IDs from dataset of type {type(dataset).__name__}')

