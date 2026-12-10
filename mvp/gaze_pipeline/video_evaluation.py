"""Reproducible inference and metric export for temporal gaze models."""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .eve_video_training import load_eyenet_author_checkpoint, pitchyaw_to_vector
from .geometry import intersect_screen
from .multisource_video_data import SyntheticOwnVideoDataset
from .st_gaze_training import load_st_gaze_author_checkpoint
from .training_logging import log_event
from .vision import Eyes


SCREEN_WIDTH_MM = 301.6
SCREEN_HEIGHT_MM = 188.5
SCREEN_WIDTH_PX = 2880.0
SCREEN_HEIGHT_PX = 1800.0
CAMERA_K = np.array(
    [[26.0 / 36.0 * 1280.0, 0.0, 640.0],
     [0.0, 26.0 / 24.0 * 720.0, 360.0],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_tier2_author_models(eyenet_weights, st_gaze_weights, device):
    """Load complete author checkpoints; inference gets no newly initialized LoRA layer."""
    models = {
        'EyeNet-GRU': load_eyenet_author_checkpoint(eyenet_weights),
        'ST-Gaze': load_st_gaze_author_checkpoint(st_gaze_weights),
    }
    for model in models.values():
        model.to(device)
        model.eval()
    return models


def _camera_rotation(keys, camera, key_index):
    q = keys['camera_transforms'][camera]
    pitch = math.radians(float(q['rot_pitch'][key_index]))
    yaw = math.radians(float(q['rot_yaw'][key_index]))
    roll = math.radians(float(q['rot_roll'][key_index]))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    forward = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
    right = np.array([sr * sp * cy - cr * sy,
                      sr * sp * sy + cr * cy,
                      -sr * cp], dtype=np.float64)
    up = np.array([-(cr * sp * cy + sr * sy),
                   -cr * sp * sy + sr * cy,
                   cr * cp], dtype=np.float64)
    # Generator camera coordinates are right, -up, forward.
    return np.stack((right, -up, forward))


def _camera_position_mm(keys, camera, key_index):
    q = keys['camera_transforms'][camera]
    return np.array([q[f'trans_{axis}'][key_index] for axis in 'xyz'], dtype=np.float64) * 10.0


def model_angles_to_physical_camera_direction(pitch_yaw):
    """Convert the reverse-ray model convention into the eye-to-screen camera ray."""
    angles = torch.as_tensor(pitch_yaw, dtype=torch.float64)
    return -pitchyaw_to_vector(angles).numpy()


def audit_camera_key_alignment(dataset, keys_root, samples_per_take=16, max_error_px=1.0):
    """Check whether saved per-subject camera keys describe each recording's video frames."""
    if samples_per_take < 1 or max_error_px <= 0:
        raise ValueError('samples_per_take and max_error_px must be positive')
    keys_root = Path(keys_root)
    alignment = {}
    reports = []
    for subject in dataset.subjects:
        keys_path = keys_root / f'calibrated_keys_{str(subject).lower()}.json'
        if not keys_path.is_file():
            for take_id in sorted(dataset.rows.loc[dataset.rows.subject.astype(str) == subject, 'take_id'].unique()):
                alignment[(str(subject), int(take_id))] = False
                reports.append({
                    'subject': str(subject), 'take_id': int(take_id),
                    'sampled_frames': 0, 'projected_eye_points': 0,
                    'mean_reprojection_error_px': np.nan,
                    'p95_reprojection_error_px': np.nan,
                    'max_reprojection_error_px': np.nan,
                    'keys_match_video': False,
                    'reason': f'missing calibration file: {keys_path}',
                })
            continue
        keys = json.loads(keys_path.read_text(encoding='utf-8'))
        warmup = int(keys['warmup_frames'])
        subject_rows = dataset.rows[dataset.rows.subject.astype(str) == str(subject)]
        for take_id, take_rows in subject_rows.groupby('take_id', sort=True):
            if len(take_rows) > samples_per_take:
                sample_indices = np.linspace(0, len(take_rows) - 1, samples_per_take, dtype=np.int64)
                samples = take_rows.iloc[sample_indices]
            else:
                samples = take_rows
            errors = []
            reason = ''
            try:
                for row in samples.itertuples(index=False):
                    key_index = int(row.frame_id) + warmup
                    for camera, suffix in (('left', 'leftcam'), ('right', 'rightcam')):
                        if key_index >= len(keys['camera_transforms'][camera]['trans_x']):
                            raise IndexError(f'frame {row.frame_id} exceeds {camera} key sequence')
                        rotation = _camera_rotation(keys, camera, key_index)
                        position = _camera_position_mm(keys, camera, key_index)
                        for eye in ('left', 'right'):
                            world = np.array([
                                getattr(row, f'eye_{eye}_world_{axis}_cm_{suffix}')
                                for axis in 'xyz'
                            ], dtype=np.float64) * 10.0
                            projected = CAMERA_K @ (rotation @ (world - position))
                            if not np.isfinite(projected).all() or projected[2] <= 0:
                                raise ValueError(f'eye projects behind {camera} camera at frame {row.frame_id}')
                            uv = projected[:2] / projected[2]
                            observed = np.array([
                                getattr(row, f'eye_{eye}_px_u_{suffix}'),
                                getattr(row, f'eye_{eye}_px_v_{suffix}'),
                            ], dtype=np.float64)
                            errors.append(float(np.linalg.norm(uv - observed)))
            except Exception as exc:
                reason = f'{type(exc).__name__}: {exc}'
            error_array = np.asarray(errors, dtype=np.float64)
            matched = bool(len(error_array) and not reason and np.max(error_array) <= max_error_px)
            alignment[(str(subject), int(take_id))] = matched
            reports.append({
                'subject': str(subject), 'take_id': int(take_id),
                'sampled_frames': int(len(samples)), 'projected_eye_points': int(len(errors)),
                'mean_reprojection_error_px': float(error_array.mean()) if len(error_array) else np.nan,
                'p95_reprojection_error_px': float(np.percentile(error_array, 95)) if len(error_array) else np.nan,
                'max_reprojection_error_px': float(error_array.max()) if len(error_array) else np.nan,
                'keys_match_video': matched,
                'reason': reason or ('' if matched else f'max error exceeds {max_error_px} px'),
            })
    return alignment, pd.DataFrame(reports)


def _screen_plane_world(keys, key_index):
    center = _camera_position_mm(keys, 'center', key_index)
    rotation = _camera_rotation(keys, 'center', key_index)
    right = rotation[0]
    up = -rotation[1]
    origin = center - right * (SCREEN_WIDTH_MM / 2.0) + up * (SCREEN_HEIGHT_MM / 2.0)
    x_per_pixel = right * (SCREEN_WIDTH_MM / SCREEN_WIDTH_PX)
    y_per_pixel = -up * (SCREEN_HEIGHT_MM / SCREEN_HEIGHT_PX)
    return origin, x_per_pixel, y_per_pixel


def compute_aligned_screen_metrics(unique_predictions, dataset, keys_root, alignment):
    """Compute zero-shot cursor metrics only for takes whose camera keys passed reprojection."""
    metadata = dataset.rows
    metadata_by_key = {
        (str(row.subject), int(row.take_id), int(row.frame_id)): row
        for row in metadata.itertuples(index=False)
    }
    keys_cache = {}
    result_rows = []
    for model_name, predictions in unique_predictions.items():
        model_rows = predictions[predictions['target_valid']].copy()
        model_rows = model_rows[
            model_rows.apply(
                lambda row: alignment.get((str(row.subject), int(row.take_id)), False), axis=1
            )
        ]
        predicted_px = []
        target_px = []
        gt_geometry_px = []
        failed_intersections = 0
        for row in model_rows.itertuples(index=False):
            meta = metadata_by_key[(str(row.subject), int(row.take_id), int(row.frame_id))]
            if str(row.subject) not in keys_cache:
                keys_cache[str(row.subject)] = json.loads(
                    (Path(keys_root) / f'calibrated_keys_{str(row.subject).lower()}.json')
                    .read_text(encoding='utf-8')
                )
            keys = keys_cache[str(row.subject)]
            key_index = int(row.frame_id) + int(keys['warmup_frames'])
            camera_index = 0 if row.camera == 'left' else 1
            camera = ('left', 'right')[camera_index]
            suffix = ('leftcam', 'rightcam')[camera_index]
            rotation = _camera_rotation(keys, camera, key_index)
            origin_world = np.array([
                getattr(meta, f'eye_{row.eye}_world_{axis}_cm_{suffix}')
                for axis in 'xyz'
            ], dtype=np.float64) * 10.0
            cam_p = getattr(row, 'prediction_cam_pitch_rad', row.prediction_pitch_rad)
            cam_y = getattr(row, 'prediction_cam_yaw_rad', row.prediction_yaw_rad)
            prediction_angles = np.array([cam_p, cam_y], dtype=np.float64)
            prediction_camera = model_angles_to_physical_camera_direction(prediction_angles)
            prediction_world = rotation.T @ prediction_camera
            screen_origin, screen_x, screen_y = _screen_plane_world(keys, key_index)
            target = np.array([
                float(getattr(meta, f'target_world_{axis}_cm_{suffix}'))
                for axis in 'xyz'
            ], dtype=np.float64) * 10.0
            screen_label = np.array([
                float(getattr(meta, f'por_screen_x_px_{suffix}')),
                float(getattr(meta, f'por_screen_y_px_{suffix}')),
            ], dtype=np.float64)
            try:
                cursor, _ = intersect_screen(
                    origin_world, prediction_world, screen_origin, screen_x, screen_y
                )
                gt_direction = target - origin_world
                gt_cursor, _ = intersect_screen(
                    origin_world, gt_direction, screen_origin, screen_x, screen_y
                )
                predicted_px.append(cursor)
                target_px.append(screen_label)
                gt_geometry_px.append(float(np.linalg.norm(gt_cursor - screen_label)))
            except ValueError:
                failed_intersections += 1
        if predicted_px:
            predicted_px = np.asarray(predicted_px, dtype=np.float64)
            target_px = np.asarray(target_px, dtype=np.float64)
            errors = np.linalg.norm(predicted_px - target_px, axis=1)
            residual_sum = float(np.sum((predicted_px - target_px) ** 2))
            total_sum = float(np.sum((target_px - target_px.mean(axis=0)) ** 2))
            screen_r2 = 1.0 - residual_sum / max(total_sum, 1e-12)
            result_rows.append({
                'model': model_name,
                'subset': 'SYNTHETIC_OWN_VIDEO test takes with verified per-take camera keys',
                'take_ids': ','.join(str(t) for (s, t), valid in alignment.items() if valid),
                'valid_cursor_points': int(len(errors)),
                'failed_ray_intersections': int(failed_intersections),
                'mean_screen_error_px': float(errors.mean()),
                'median_screen_error_px': float(np.median(errors)),
                'p95_screen_error_px': float(np.percentile(errors, 95)),
                'screen_r2': float(screen_r2),
                'gt_geometry_mean_screen_error_px': float(np.mean(gt_geometry_px)),
            })
        else:
            result_rows.append({
                'model': model_name,
                'subset': 'SYNTHETIC_OWN_VIDEO test takes with verified per-take camera keys',
                'take_ids': ','.join(str(t) for (s, t), valid in alignment.items() if valid),
                'valid_cursor_points': 0,
                'failed_ray_intersections': int(failed_intersections),
                'mean_screen_error_px': np.nan,
                'median_screen_error_px': np.nan,
                'p95_screen_error_px': np.nan,
                'screen_r2': np.nan,
                'gt_geometry_mean_screen_error_px': np.nan,
            })
    return pd.DataFrame(result_rows)


def _vector_r2(target_vectors, prediction_vectors):
    values = []
    for axis in range(3):
        truth = target_vectors[:, axis]
        predicted = prediction_vectors[:, axis]
        total = float(np.square(truth - truth.mean()).sum())
        residual = float(np.square(truth - predicted).sum())
        values.append(float(1.0 - residual / total) if total > 1e-12 else np.nan)
    return values


def _metric_row(model_name, unique_rows, total_windows, successful_windows,
                failed_windows, forward_times_ms, checkpoint_path, checkpoint_hash):
    valid = unique_rows[unique_rows['target_valid']].copy()
    target_angles = torch.as_tensor(np.array(
        valid[['target_pitch_rad', 'target_yaw_rad']].to_numpy(dtype=np.float64),
        dtype=np.float64, copy=True,
    ))
    predicted_angles = torch.as_tensor(np.array(
        valid[['prediction_pitch_rad', 'prediction_yaw_rad']].to_numpy(dtype=np.float64),
        dtype=np.float64, copy=True,
    ))
    target_vectors = pitchyaw_to_vector(target_angles).numpy()
    prediction_vectors = pitchyaw_to_vector(predicted_angles).numpy()
    errors = valid['error_deg'].to_numpy(dtype=np.float64)
    r2 = _vector_r2(target_vectors, prediction_vectors)
    return {
        'model': model_name,
        'tier': 2,
        'dataset': 'SYNTHETIC_OWN_VIDEO',
        'split': 'test',
        'subjects': ','.join(sorted(unique_rows['subject'].astype(str).unique())),
        'windows_total': int(total_windows),
        'windows_successful': int(successful_windows),
        'windows_failed': int(failed_windows),
        'unique_frame_eye_predictions': int(len(unique_rows)),
        'valid_frame_eye_targets': int(len(errors)),
        'mean_angular_error_deg': float(errors.mean()) if len(errors) else np.nan,
        'median_angular_error_deg': float(np.median(errors)) if len(errors) else np.nan,
        'std_angular_error_deg': float(errors.std()) if len(errors) else np.nan,
        'p95_angular_error_deg': float(np.percentile(errors, 95)) if len(errors) else np.nan,
        'r2_gaze_x': r2[0],
        'r2_gaze_y': r2[1],
        'r2_gaze_z': r2[2],
        'r2_gaze_vector_mean': float(np.nanmean(r2)) if np.isfinite(r2).any() else np.nan,
        'mean_screen_error_px': '',
        'screen_r2': '',
        'screen_metric_status': 'Requires per-take camera/screen calibration; see camera_key_alignment.csv and screen_metric_subsets.csv',
        'model_forward_mean_ms_per_window': float(np.mean(forward_times_ms)) if forward_times_ms else np.nan,
        'model_forward_p50_ms_per_window': float(np.percentile(forward_times_ms, 50)) if forward_times_ms else np.nan,
        'model_forward_p95_ms_per_window': float(np.percentile(forward_times_ms, 95)) if forward_times_ms else np.nan,
        'checkpoint': str(Path(checkpoint_path).resolve()),
        'checkpoint_sha256': checkpoint_hash,
    }


def run_tier2_synthetic_test(project_root, output_dir, mediapipe_task, keys_root,
                             eyenet_weights, st_gaze_weights, device=None,
                             length=32, stride=16, frame_step=2, seed=42,
                             batch_progress_interval=10, frame_cache_capacity=128,
                             max_windows=None):
    """Run both available Tier 2 checkpoints on the full participant-held-out test split."""
    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    if batch_progress_interval < 1:
        raise ValueError('batch_progress_interval must be positive')
    weights = {
        'EyeNet-GRU': Path(eyenet_weights).resolve(),
        'ST-Gaze': Path(st_gaze_weights).resolve(),
    }
    for name, path in weights.items():
        if not path.is_file():
            raise FileNotFoundError(f'{name} Tier 2 checkpoint is missing: {path}')
    selected_device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    root = project_root / 'DATA' / 'SYNTHETIC_OWN' / 'test_render_calibrated' / 'multicam'
    extractor = Eyes(mediapipe_task, size=(128, 128), context_scale=1.2)
    dataset = None
    try:
        dataset = SyntheticOwnVideoDataset(
            root, extractor, split='test', length=length, stride=stride,
            frame_step=frame_step, seed=seed, augmentation_configs=None,
            include_faces=True, frame_cache_capacity=frame_cache_capacity,
            perspective_normalization=True, camera_K=CAMERA_K,
        )
        total_test_windows = len(dataset)
        windows_to_run = total_test_windows if max_windows is None else min(int(max_windows), total_test_windows)
        if windows_to_run < 1:
            raise ValueError('max_windows must be positive when supplied')
        models = load_tier2_author_models(weights['EyeNet-GRU'], weights['ST-Gaze'], selected_device)
        hashes = {name: _sha256(path) for name, path in weights.items()}
        alignment, alignment_report = audit_camera_key_alignment(dataset, keys_root)
        alignment_report.to_csv(output_dir / 'camera_key_alignment.csv', index=False, encoding='utf-8-sig')
        subject_splits = dataset.subject_splits
        config = {
            'dataset_root': str(root), 'split': 'test', 'subject_splits': subject_splits,
            'test_subjects': dataset.subjects, 'test_windows_total': total_test_windows,
            'test_windows_evaluated': windows_to_run,
            'is_full_test': windows_to_run == total_test_windows,
            'recordings': sorted(set(dataset.recording_ids)), 'window_length': length,
            'window_stride': stride, 'frame_step': frame_step, 'seed': seed,
            'augmentation_configs': None, 'include_faces': True,
            'perspective_normalization': True,
            'face_landmarker_task': str(Path(mediapipe_task).resolve()),
            'face_landmarker_sha256': _sha256(mediapipe_task),
            'eye_crop_shape': [128, 128, 3], 'eye_mask_shape': [128, 128],
            'model_input': 'float32 [-1,1], [B,T=32,S=4,C=3,H=128,W=128]',
            'st_gaze_face_input': 'float32 [-1,1], [B,T=32,V=2,C=3,H=128,W=128]',
            'models': {name: {'checkpoint': str(weights[name]), 'sha256': hashes[name]} for name in weights},
            'device': str(selected_device), 'deduplication': 'one prediction per recording/frame/camera/eye; select window position with maximum min(t,T-1-t)',
            'gaze_direction_convention': 'model vectors follow normalized virtual camera target convention; camera-space prediction uses R_norm^T before world/screen projection',
        }
        (output_dir / 'inference_config.json').write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
        )

        model_tags = {'EyeNet-GRU': 'eyenet_gru', 'ST-Gaze': 'st_gaze'}
        prediction_paths = {
            name: output_dir / f'raw_window_predictions_{model_tags[name]}.csv'
            for name in models
        }
        failure_path = output_dir / 'preprocessing_failures.csv'
        progress_path = output_dir / 'inference_progress.csv'
        fields = [
            'window_index', 'timestep', 'context_score', 'subject', 'take_id',
            'recording', 'frame_id', 'timestamp_sec', 'camera', 'eye', 'stream',
            'target_valid', 'target_pitch_rad', 'target_yaw_rad',
            'prediction_pitch_rad', 'prediction_yaw_rad',
            'prediction_cam_pitch_rad', 'prediction_cam_yaw_rad', 'error_deg',
        ]
        model_streams = {
            name: prediction_paths[name].open('x', newline='', encoding='utf-8')
            for name in models
        }
        writers = {name: csv.DictWriter(stream, fieldnames=fields) for name, stream in model_streams.items()}
        for writer in writers.values():
            writer.writeheader()
        failure_stream = failure_path.open('x', newline='', encoding='utf-8')
        failure_writer = csv.DictWriter(
            failure_stream,
            fieldnames=['window_index', 'recording', 'subject', 'take_id', 'frame_start', 'frame_end', 'error_type', 'error'],
        )
        failure_writer.writeheader()
        completed_windows = 0
        failed_windows = 0
        forward_times_ms = {name: [] for name in models}
        progress_rows = []
        start_time = time.perf_counter()
        from .perspective_normalization import invert_pitchyaw
        try:
            for window_index in range(windows_to_run):
                recording = dataset.recording_ids[window_index]
                row_indices = dataset.windows[window_index]
                window_rows = dataset.rows.iloc[row_indices]
                first = window_rows.iloc[0]
                last = window_rows.iloc[-1]
                try:
                    sample = dataset[window_index]
                except Exception as exc:
                    failure_writer.writerow({
                        'window_index': window_index, 'recording': recording,
                        'subject': str(first.subject), 'take_id': int(first.take_id),
                        'frame_start': int(first.frame_id), 'frame_end': int(last.frame_id),
                        'error_type': type(exc).__name__, 'error': str(exc),
                    })
                    failed_windows += 1
                    sample = None
                if sample is not None:
                    image_batch = sample['images'].unsqueeze(0).to(selected_device)
                    head_batch = sample['head_angles'].unsqueeze(0).to(selected_device)
                    faces_batch = sample['faces'].unsqueeze(0).to(selected_device)
                    target_batch = sample['targets'].to(selected_device)
                    valid_batch = sample['valid'].bool().to(selected_device)
                    r_norms_np = sample['norm_rotations'].numpy() if 'norm_rotations' in sample else None
                    window_rows_out = {name: None for name in models}
                    for name, model in models.items():
                        if selected_device.type == 'cuda':
                            torch.cuda.synchronize(selected_device)
                        t0 = time.perf_counter()
                        with torch.inference_mode():
                            if name == 'ST-Gaze':
                                prediction = model(image_batch, head_batch, faces_batch)
                            else:
                                prediction = model(image_batch, head_batch)
                        if selected_device.type == 'cuda':
                            torch.cuda.synchronize(selected_device)
                        forward_times_ms[name].append((time.perf_counter() - t0) * 1000.0)
                        if prediction.shape != (1, length, 4, 2):
                            raise ValueError(f'{name} returned shape {tuple(prediction.shape)}, expected {(1, length, 4, 2)}')
                        if not torch.isfinite(prediction).all():
                            raise ValueError(f'{name} returned NaN or Inf')
                        target_vector = pitchyaw_to_vector(target_batch)
                        prediction_vector = pitchyaw_to_vector(prediction)
                        angular = torch.acos(
                            (target_vector * prediction_vector).sum(dim=-1).clamp(-1.0, 1.0)
                        ) * (180.0 / math.pi)
                        window_rows_out[name] = (prediction[0].detach().cpu().numpy(), angular[0].detach().cpu().numpy())
                    for name in models:
                        pred_np, error_np = window_rows_out[name]
                        for timestep in range(length):
                            meta = window_rows.iloc[timestep]
                            frame_ids = sample['frame_pairs'][timestep].tolist()
                            times = sample['timestamps'][timestep].tolist()
                            for stream in range(4):
                                camera_index = stream // 2
                                eye_index = stream % 2
                                is_valid = bool(valid_batch[timestep, stream].item()) and bool(
                                    np.isfinite(sample['targets'][timestep, stream].numpy()).all()
                                )
                                target_pitch, target_yaw = sample['targets'][timestep, stream].tolist()
                                pred_norm_ang = pred_np[timestep, stream]
                                pred_cam_ang = (
                                    invert_pitchyaw(pred_norm_ang, r_norms_np[timestep, stream])
                                    if r_norms_np is not None
                                    else pred_norm_ang
                                )
                                error = float(error_np[timestep, stream]) if is_valid else ''
                                writers[name].writerow({
                                    'window_index': window_index,
                                    'timestep': timestep,
                                    'context_score': min(timestep, length - 1 - timestep),
                                    'subject': str(meta.subject), 'take_id': int(meta.take_id),
                                    'recording': recording, 'frame_id': int(frame_ids[camera_index]),
                                    'timestamp_sec': float(times[camera_index]),
                                    'camera': ('left', 'right')[camera_index],
                                    'eye': ('left', 'right')[eye_index], 'stream': stream,
                                    'target_valid': is_valid,
                                    'target_pitch_rad': float(target_pitch) if np.isfinite(target_pitch) else '',
                                    'target_yaw_rad': float(target_yaw) if np.isfinite(target_yaw) else '',
                                    'prediction_pitch_rad': float(pred_norm_ang[0]),
                                    'prediction_yaw_rad': float(pred_norm_ang[1]),
                                    'prediction_cam_pitch_rad': float(pred_cam_ang[0]),
                                    'prediction_cam_yaw_rad': float(pred_cam_ang[1]),
                                    'error_deg': error,
                                })
                    completed_windows += 1

                if (window_index + 1) % batch_progress_interval == 0 or window_index + 1 == windows_to_run:
                    for stream in model_streams.values():
                        stream.flush()
                    failure_stream.flush()
                    elapsed = time.perf_counter() - start_time
                    row = {
                        'windows_processed': window_index + 1,
                        'windows_total': windows_to_run,
                        'windows_successful': completed_windows,
                        'windows_failed': failed_windows,
                        'elapsed_sec': elapsed,
                        'windows_per_sec': (window_index + 1) / elapsed if elapsed else np.nan,
                    }
                    progress_rows.append(row)
                    pd.DataFrame(progress_rows).to_csv(progress_path, index=False, encoding='utf-8-sig')
                    message = (
                        f"windows={window_index + 1}/{windows_to_run} successful={completed_windows} "
                        f"failed={failed_windows} elapsed_sec={elapsed:.1f}"
                    )
                    log_event(output_dir, 'tier2_inference', message, filename='inference.log')
                    print(message, flush=True)
        finally:
            for stream in model_streams.values():
                stream.close()
            failure_stream.close()

        unique_predictions = {}
        metric_rows = []
        for name in models:
            raw = pd.read_csv(prediction_paths[name])
            if raw.empty:
                unique = raw
            else:
                raw = raw.sort_values(
                    ['recording', 'frame_id', 'camera', 'eye', 'context_score', 'window_index'],
                    ascending=[True, True, True, True, False, True], kind='stable',
                )
                unique = raw.drop_duplicates(
                    ['recording', 'frame_id', 'camera', 'eye'], keep='first'
                ).copy()
            unique_path = output_dir / f'unique_frame_predictions_{model_tags[name]}.csv'
            unique.to_csv(unique_path, index=False, encoding='utf-8-sig')
            unique_predictions[name] = unique
            metric_rows.append(_metric_row(
                name, unique, windows_to_run, completed_windows, failed_windows,
                forward_times_ms[name], weights[name], hashes[name],
            ))
        pd.DataFrame(metric_rows).to_csv(
            output_dir / 'metrics_summary.csv', index=False, encoding='utf-8-sig'
        )
        screen_metrics = compute_aligned_screen_metrics(
            unique_predictions, dataset, keys_root, alignment
        )
        screen_metrics.to_csv(
            output_dir / 'screen_metric_subsets.csv', index=False, encoding='utf-8-sig'
        )
        log_event(
            output_dir, 'tier2_inference',
            f'completed windows={windows_to_run}/{total_test_windows} '
            f'successful={completed_windows} failed={failed_windows}',
            filename='inference.log',
        )
        return {
            'metrics_summary': output_dir / 'metrics_summary.csv',
            'camera_key_alignment': output_dir / 'camera_key_alignment.csv',
            'screen_metric_subsets': output_dir / 'screen_metric_subsets.csv',
            'preprocessing_failures': failure_path,
            'dataset': dataset,
            'metric_rows': metric_rows,
        }
    finally:
        extractor.close()


def main():
    import argparse

    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description='Evaluate local Tier 2 video gaze checkpoints on SYNTHETIC_OWN test.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--project-root', default=str(project))
    parser.add_argument('--mediapipe-task', default=str(project / 'DATA' / 'SYNTHETIC_OWN' / 'models' / 'face_landmarker.task'))
    parser.add_argument('--keys-root', default='D:/Programs/Epic Games')
    parser.add_argument('--eyenet-weights', default=str(project / 'mvp' / 'models' / 'weights' / 'eve' / 'eve_eyenet_GRU.pt'))
    parser.add_argument('--st-gaze-weights', default=str(project / 'mvp' / 'third_party' / 'st_gaze' / 'weights' / 'efficientnet_b3' / 'best.pth'))
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch-progress-interval', type=int, default=10)
    parser.add_argument('--max-windows', type=int, default=None,
                        help='Run only the first N windows for a smoke check; default evaluates the full test split.')
    args = parser.parse_args()
    result = run_tier2_synthetic_test(
        project_root=args.project_root, output_dir=args.output_dir,
        mediapipe_task=args.mediapipe_task, keys_root=args.keys_root,
        eyenet_weights=args.eyenet_weights, st_gaze_weights=args.st_gaze_weights,
        device=args.device, batch_progress_interval=args.batch_progress_interval,
        max_windows=args.max_windows,
    )
    print('Metrics:', result['metrics_summary'])
    print('Camera calibration audit:', result['camera_key_alignment'])
    print('Screen metric subsets:', result['screen_metric_subsets'])


if __name__ == '__main__':
    main()

