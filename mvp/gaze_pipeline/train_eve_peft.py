"""Shared multisource compiled-dataset training routine for notebooks and CLI."""
import argparse
import csv
from datetime import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy.io
import torch
from torch.utils.data import DataLoader, Subset

from .augmentation_selection import load_preset
from .crop_cache import SQLiteCropCache
from .eve_video_training import (
    gaze_loss,
    load_pretrained_with_adapter,
    make_eve_dataset,
    pitchyaw_to_vector,
)
from .multisource_video_data import (
    PhotoGazeDataset,
    SyntheticOwnVideoDataset,
    deterministic_subject_splits,
    extract_dataset_subject_ids,
)
from .perspective_normalization import camera_K_from_exif, estimate_camera_K
from .training_checkpoint import (
    StatefulRandomSampler,
    SubjectBalancedStatefulSampler,
    TrainingCheckpointManager,
    initialize_metrics_csv,
)
from .training_logging import log_event
from .training_metrics import summarize_prediction_csv


DEFAULT_SOURCE_MIX = {
    "EVE": 0.25,
    "SYNTHETIC_OWN_VIDEO": 0.25,
    "MPIIFACEGAZE": 0.25,
    "COLUMBIAGAZE": 0.25,
}

EXCLUDED_SOURCES = ("GAZE360", "RTGENE", "SYNTHETIC_OWN_STILL")


def compute_source_mix(dataset_sizes: dict[str, int], temperature: float = 0.0) -> dict[str, float]:
    """Compute source sampling probabilities: uniform (temperature <= 0) or p_i proportional to N_i^(1/T)."""
    if not dataset_sizes:
        raise ValueError("dataset_sizes must be non-empty")
    if temperature < 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    if temperature == 0.0:
        weight = 1.0 / len(dataset_sizes)
        return {name: weight for name in dataset_sizes}
    # Temperature-scaled sampling (Arivazhagan et al., 2019): p_i = N_i^(1/T) / sum_j N_j^(1/T).
    raw_weights = {}
    for name, size in dataset_sizes.items():
        if int(size) < 1:
            raise ValueError(f"dataset size for {name!r} must be >= 1, got {size!r}")
        raw_weights[name] = float(int(size)) ** (1.0 / float(temperature))
    total = sum(raw_weights.values())
    return {name: val / total for name, val in raw_weights.items()}


def resolve_eve_zip_path(data_dir: Path | None = None) -> Path:
    """Prefer directly attached USB/SATA SSD on I:\\ and fall back to network share if needed."""
    candidates = [
        Path("I:/Саша/ВКР/eve_dataset.zip"),
        Path("//192.168.1.23/ExternalSSD/Саша/ВКР/eve_dataset.zip"),
    ]
    if data_dir is not None:
        candidates.append(Path(data_dir) / "eve_dataset.zip")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"EVE archive eve_dataset.zip not found in any expected location: {[str(c) for c in candidates]}"
    )


def train_epoch(model, loader, optimizer, device, epoch, output_csv, max_batches=None, accumulation_steps=1):
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    model.train()
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output_csv.exists()
    count = 0
    with output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch", "batch", "source", "loss", "valid_labels", "micro_batches",
                "augmentation_seeds", "augmentation_names", "recordings",
            ],
        )
        if new_file:
            writer.writeheader()
        iterator = iter(loader)
        index = 0
        while max_batches is None or index < max_batches:
            group = list(itertools.islice(iterator, accumulation_steps))
            if not group:
                break
            batch = group[0]
            valid_counts = []
            for item in group:
                target = item["targets"]
                mask = item["valid"].bool() & torch.isfinite(target).all(dim=-1)
                valid_counts.append(int(mask.sum().item()))
            total_valid = sum(valid_counts)
            if total_valid == 0:
                raise ValueError("gradient-accumulation group has no valid gaze labels")
            optimizer.zero_grad(set_to_none=True)
            weighted_loss = 0.0
            for item, valid_count in zip(group, valid_counts):
                if valid_count == 0:
                    continue
                images = item["images"].to(device)
                head = item["head_angles"].to(device)
                targets = item["targets"].to(device)
                valid = item["valid"].to(device)
                faces = item["faces"].to(device) if "faces" in item else None
                prediction = model(images, head, faces) if faces is not None else model(images, head)
                if not torch.isfinite(prediction).all():
                    raise ValueError("non-finite prediction")
                loss = gaze_loss(prediction, targets, valid)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite loss")
                (loss * (valid_count / total_valid)).backward()
                weighted_loss += float(loss.detach().item()) * (valid_count / total_valid)
            optimizer.step()
            writer.writerow({
                "epoch": epoch, "batch": index, "source": batch.get("source", "EVE"),
                "loss": weighted_loss, "valid_labels": total_valid, "micro_batches": len(group),
                "augmentation_seeds": batch.get("augmentation_seed", []),
                "augmentation_names": batch.get("augmentation_names", []),
                "recordings": batch.get("recording", []),
            })
            f.flush()
            log_event(
                output_csv.parent,
                "train_eve_peft",
                f"epoch={epoch} batch={index} loss={weighted_loss} valid_labels={total_valid} micro_batches={len(group)}",
            )
            count += 1
            index += 1
    return count


def build_source_schedule(source_mix, steps, seed=42):
    """Return a deterministic shuffled source schedule and exact integer quotas."""
    if not source_mix:
        raise ValueError("source_mix must be non-empty")
    if steps < 1:
        raise ValueError("steps must be positive")
    source_names = list(source_mix)
    weights = torch.tensor([float(source_mix[name]) for name in source_names], dtype=torch.float64)
    if not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("source_mix weights must be finite and positive")
    weights = weights / weights.sum()
    raw = weights * steps
    quotas = torch.floor(raw).to(torch.int64)
    remainder = steps - int(quotas.sum())
    if remainder:
        priority = torch.argsort(raw - quotas.to(torch.float64), descending=True)
        quotas[priority[:remainder]] += 1
    schedule = [name for name, quota in zip(source_names, quotas.tolist()) for _ in range(quota)]
    np.random.default_rng(seed).shuffle(schedule)
    return schedule, {name: schedule.count(name) for name in source_names}


def train_mixed_epoch(
    model,
    loaders,
    optimizer,
    device,
    epoch,
    output_csv,
    source_mix,
    steps,
    accumulation_steps=1,
    seed=42,
    use_faces=False,
    start_update_index=0,
    global_step_start=0,
    checkpoint_callback=None,
    step_callback=None,
):
    """Train one optimizer epoch from separate source loaders with exact source quotas."""
    if not loaders or set(loaders) != set(source_mix):
        raise ValueError("loaders and source_mix must contain the same non-empty source names")
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    schedule, source_updates = build_source_schedule(source_mix, steps, seed + epoch)
    if not 0 <= start_update_index <= len(schedule):
        raise ValueError("start_update_index is outside the source schedule")
    if start_update_index == 0:
        for loader in loaders.values():
            if hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(epoch)
    iterators = {name: iter(loader) for name, loader in loaders.items()}

    model.train()
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output_csv.exists()
    count = 0
    global_step = int(global_step_start)
    with output_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch", "batch", "source", "loss", "valid_labels", "micro_batches",
                "augmentation_seeds", "augmentation_names", "recordings",
            ],
        )
        if new_file:
            writer.writeheader()
        for update_index in range(start_update_index, len(schedule)):
            step_t0 = time.perf_counter()
            source = schedule[update_index]
            group = []
            for _ in range(accumulation_steps):
                try:
                    batch = next(iterators[source])
                except StopIteration:
                    iterators[source] = iter(loaders[source])
                    try:
                        batch = next(iterators[source])
                    except StopIteration as exc:
                        raise ValueError(f"{source} loader is empty") from exc
                group.append(batch)
            valid_counts = []
            for batch in group:
                target = batch["targets"]
                valid = batch["valid"].bool() & torch.isfinite(target).all(dim=-1)
                valid_counts.append(int(valid.sum().item()))
            total_valid = sum(valid_counts)
            if total_valid == 0:
                raise ValueError(f"{source} accumulation group has no valid gaze labels")

            optimizer.zero_grad(set_to_none=True)
            weighted_loss = 0.0
            for batch, valid_count in zip(group, valid_counts):
                if valid_count == 0:
                    continue
                images = batch["images"].to(device)
                head = batch["head_angles"].to(device)
                targets = batch["targets"].to(device)
                valid = batch["valid"].to(device)
                faces = batch["faces"].to(device) if use_faces else None
                if use_faces and faces is None:
                    raise ValueError(f"{source} batch lacks face crops required by this model")
                prediction = model(images, head, faces) if use_faces else model(images, head)
                if not torch.isfinite(prediction).all():
                    raise ValueError(f"{source} model output contains non-finite values")
                loss = gaze_loss(prediction, targets, valid)
                if not torch.isfinite(loss):
                    raise ValueError(f"{source} loss contains non-finite values")
                fraction = valid_count / total_valid
                (loss * fraction).backward()
                weighted_loss += float(loss.detach().item()) * fraction
            optimizer.step()
            step_dt = time.perf_counter() - step_t0
            writer.writerow({
                "epoch": epoch,
                "batch": update_index,
                "source": source,
                "loss": weighted_loss,
                "valid_labels": total_valid,
                "micro_batches": len(group),
                "augmentation_seeds": repr([batch.get("augmentation_seed") for batch in group]),
                "augmentation_names": repr([batch.get("augmentation_names") for batch in group]),
                "recordings": repr([batch.get("recording") for batch in group]),
            })
            f.flush()
            log_event(
                output_csv.parent,
                "train_multisource",
                f"epoch={epoch} batch={update_index} step={global_step + 1} source={source} "
                f"loss={weighted_loss:.6f} valid_labels={total_valid} micro_batches={len(group)} dt_s={step_dt:.2f}",
            )
            face_miss_recordings = []
            for batch in group:
                face_flags = batch.get("face_detection_valid")
                if face_flags is None:
                    continue
                flags = torch.as_tensor(face_flags).bool().reshape(-1).tolist()
                recordings = batch.get("recording")
                if isinstance(recordings, str):
                    recordings = [recordings]
                face_miss_recordings.extend(
                    str(recording) for recording, detected in zip(recordings, flags) if not detected
                )
            if face_miss_recordings:
                log_event(
                    output_csv.parent,
                    "train_multisource",
                    f"epoch={epoch} batch={update_index} MediaPipe_face_miss_recordings={face_miss_recordings!r}",
                )
            count += 1
            global_step += 1
            if checkpoint_callback is not None:
                os.fsync(f.fileno())
                checkpoint_callback({
                    "epoch": epoch,
                    "next_update_index": update_index + 1,
                    "global_step": global_step,
                    "last_source": source,
                    "last_loss": weighted_loss,
                    "metrics_offset": f.tell(),
                })
            if step_callback is not None and step_callback(global_step):
                return {"optimizer_steps": count, "source_updates": source_updates, "stopped_early": True}
    return {"optimizer_steps": count, "source_updates": source_updates}


@torch.no_grad()
def evaluate_validation_macro_deg(model, validation_loaders, device, max_batches=20, use_faces=False):
    """Fast GPU angular error evaluation across all validation sources for Early Stopping."""
    was_training = model.training
    model.eval()
    per_source = {}
    try:
        for name, loader in validation_loaders.items():
            total_err = 0.0
            total_valid = 0
            for batch_idx, batch in enumerate(loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                images = batch["images"].to(device)
                head = batch["head_angles"].to(device)
                targets = batch["targets"].to(device)
                faces = batch["faces"].to(device) if use_faces else None
                prediction = model(images, head, faces) if use_faces else model(images, head)
                valid = batch["valid"].to(device) & torch.isfinite(targets).all(dim=-1)
                if not valid.any():
                    continue
                pv = pitchyaw_to_vector(prediction[valid])
                tv = pitchyaw_to_vector(targets[valid])
                errors = torch.acos((pv * tv).sum(dim=-1).clamp(-1.0, 1.0)) * (180.0 / math.pi)
                total_err += float(errors.sum().item())
                total_valid += int(errors.numel())
            if total_valid == 0:
                raise ValueError(f"Validation source {name} produced zero valid predictions")
            per_source[name] = total_err / total_valid
    finally:
        model.train(was_training)
    macro_mean = sum(per_source.values()) / len(per_source)
    return float(macro_mean), per_source


@torch.no_grad()
def evaluate(model, loader, device, output_csv, max_batches=None, use_faces=False, evaluated_indices=None):
    """Record each valid prediction and its angular error on held-out participants."""
    model.eval()
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        raise FileExistsError(output_csv)
    count = 0
    dataset_offset = 0
    with output_csv.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "recording", "frame_left", "frame_right", "timestamp_left", "timestamp_right",
                "stream", "target_pitch", "target_yaw", "prediction_pitch", "prediction_yaw", "error_deg",
            ],
        )
        writer.writeheader()
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch_size = int(batch["images"].shape[0])
            images = batch["images"].to(device)
            head = batch["head_angles"].to(device)
            targets = batch["targets"].to(device)
            faces = batch["faces"].to(device) if use_faces else None
            if use_faces and faces is None:
                raise ValueError("validation batch lacks face crops required by this model")
            prediction = model(images, head, faces) if use_faces else model(images, head)
            valid = batch["valid"].to(device) & torch.isfinite(targets).all(dim=-1)
            pv = pitchyaw_to_vector(prediction)
            tv = pitchyaw_to_vector(targets)
            errors = torch.acos((pv * tv).sum(dim=-1).clamp(-1, 1)) * (180 / math.pi)
            for b, t, s in valid.nonzero(as_tuple=False).tolist():
                writer.writerow({
                    "recording": batch["recording"][b],
                    "frame_left": batch["frame_pairs"][b, t, 0].item(),
                    "frame_right": batch["frame_pairs"][b, t, 1].item(),
                    "timestamp_left": batch["timestamps"][b, t, 0].item(),
                    "timestamp_right": batch["timestamps"][b, t, 1].item(),
                    "stream": s,
                    "target_pitch": targets[b, t, s, 0].item(),
                    "target_yaw": targets[b, t, s, 1].item(),
                    "prediction_pitch": prediction[b, t, s, 0].item(),
                    "prediction_yaw": prediction[b, t, s, 1].item(),
                    "error_deg": errors[b, t, s].item(),
                })
                count += 1
            if evaluated_indices is not None:
                evaluated_indices.extend(range(dataset_offset, dataset_offset + batch_size))
            dataset_offset += batch_size
        f.flush()
    log_event(output_csv.parent, "evaluate_multisource", f"csv={output_csv.name} valid_predictions={count}")
    return count


def restore_checkpoint(model, optimizer, path, architecture, rank):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != architecture or checkpoint.get("rank") != rank:
        raise ValueError("checkpoint architecture or adapter rank does not match current model")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def _set_epoch_recursive(dataset, epoch: int) -> None:
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
    elif hasattr(dataset, "dataset"):
        _set_epoch_recursive(dataset.dataset, epoch)
    elif hasattr(dataset, "datasets"):
        for child in dataset.datasets:
            _set_epoch_recursive(child, epoch)


def build_compiled_datasets(
    *,
    project_root: Path,
    extractor,
    augmentation_configs,
    augmentation_limit: int,
    window_length: int = 32,
    window_stride: int = 16,
    synth_frame_step: int = 2,
    seed: int = 42,
    perspective_normalization: bool = True,
    eve_zip: Path | None = None,
    crop_cache_dir: Path | None = Path(__file__).resolve().parents[2] / "DATA" / "TRAINING_CACHE",
    include_train_and_val: bool = True,
    excluded_sources: tuple[str, ...] = (),
):
    """Construct active compiled datasets (EVE, SYNTHETIC_OWN_VIDEO, MPIIFaceGaze, ColumbiaGaze minus excluded_sources)."""
    from .video_evaluation import CAMERA_K as SYNTH_CAMERA_K

    excluded_set = {str(s).strip().upper() for s in excluded_sources if str(s).strip()}
    data_root = project_root / "DATA"
    eve_root = data_root / "EVE_NORMALIZED_STEREO"
    synth_root = data_root / "SYNTHETIC_OWN"
    synth_video_root = synth_root / "test_render_calibrated" / "multicam"
    eve_archive = eve_zip if eve_zip is not None else resolve_eve_zip_path(data_root)
    eve_raw_cache = Path("D:/Programs/AGENTIC/scratch/eve_raw_training_cache")

    if crop_cache_dir is not None:
        cache_root = Path(crop_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        photo_cache = SQLiteCropCache(cache_root / "photo_crops.sqlite")
        synth_cache = SQLiteCropCache(cache_root / "synth_crops.sqlite") if "SYNTHETIC_OWN_VIDEO" not in excluded_set else None
        eve_cache = SQLiteCropCache(cache_root / "eve_crops.sqlite") if "EVE" not in excluded_set else None
    else:
        photo_cache = None
        synth_cache = None
        eve_cache = None

    mpii_cam_k = {
        mat_path.parents[1].name: np.asarray(scipy.io.loadmat(mat_path)["cameraMatrix"], dtype=np.float64)
        for mat_path in sorted((data_root / "mpiifacegaze").glob("*/Calibration/Camera.mat"))
    }

    def resolve_mpii_k(row, width, height):
        return mpii_cam_k.get(str(row["subject"]), estimate_camera_K(width, height))

    def resolve_exif_or_estimated_k(row, width, height):
        img_path = row.get("_resolved_image_path")
        if img_path:
            exif_k = camera_K_from_exif(img_path, width, height)
            if exif_k is not None:
                return exif_k
        return estimate_camera_K(width, height)

    photo_specs = {
        "MPIIFACEGAZE": {
            "metadata": data_root / "mpiifacegaze/processed/mpiifacegaze_full.parquet",
            "image_root": data_root / "mpiifacegaze",
            "image_column": "image_path",
            "subject_column": "subject",
            "subject_path_column": "subject",
            "pitch_column": "gaze_pitch_rad",
            "yaw_column": "gaze_yaw_rad",
            "pitch_sign": 1.0,
            "yaw_sign": 1.0,
            "camera_K_resolver": resolve_mpii_k,
            "target_3d_columns": ("gaze_target_x_mm", "gaze_target_y_mm", "gaze_target_z_mm"),
        },
        "COLUMBIAGAZE": {
            "metadata": data_root / "columbia_gaze/processed/columbia_gaze_full.parquet",
            "image_root": data_root / "columbia_gaze",
            "image_column": "rel_path",
            "subject_column": "subject_code",
            "subject_path_column": None,
            "pitch_column": "gaze_pitch_rad",
            "yaw_column": "gaze_yaw_rad",
            "pitch_sign": 1.0,
            "yaw_sign": -1.0,
            "camera_K_resolver": resolve_exif_or_estimated_k,
            "target_3d_columns": None,
        },
    }

    target_splits = ("train", "val", "test") if include_train_and_val else ("test",)
    photo_datasets = {split: {} for split in target_splits}
    for name, spec in photo_specs.items():
        if name in excluded_set:
            continue
        frame = pd.read_parquet(spec["metadata"])
        subjects = sorted(frame[spec["subject_column"]].astype(str).unique().tolist())
        split_map = deterministic_subject_splits(subjects, seed=seed, train_fraction=0.8, validation_fraction=0.1)
        for split in target_splits:
            chosen_ids = split_map[split]
            subset = frame[frame[spec["subject_column"]].astype(str).isin(chosen_ids)].copy()
            photo_datasets[split][name] = PhotoGazeDataset(
                name=name,
                metadata_path=subset,
                image_root=spec["image_root"],
                image_path_column=spec["image_column"],
                subject_column=spec["subject_column"],
                subject_path_column=spec["subject_path_column"],
                pitch_column=spec["pitch_column"],
                yaw_column=spec["yaw_column"],
                pitch_sign=spec["pitch_sign"],
                yaw_sign=spec["yaw_sign"],
                extractor=extractor,
                split=split,
                seed=seed,
                subject_split={split: chosen_ids},
                augmentation_configs=augmentation_configs if split == "train" else None,
                max_augmentations=augmentation_limit if split == "train" else 2,
                perspective_normalization=perspective_normalization,
                camera_K_resolver=spec["camera_K_resolver"],
                crop_cache=photo_cache,
                target_3d_columns=spec["target_3d_columns"],
            )

    synthetic_video_datasets = {}
    if "SYNTHETIC_OWN_VIDEO" not in excluded_set:
        left_meta = pd.read_parquet(synth_video_root / "cam_left/metadata.parquet", columns=["subject"])
        all_synth_subjects = sorted(left_meta["subject"].astype(str).unique().tolist())
        other_subjects = [x for x in all_synth_subjects if x.casefold() != "vivian"]
        np.random.default_rng(seed).shuffle(other_subjects)
        synth_splits = {
            "train": sorted(["vivian"] + other_subjects[:5]),
            "val": sorted(other_subjects[5:6]),
            "test": sorted(other_subjects[6:]),
        }
        synthetic_video_datasets = {
            split: SyntheticOwnVideoDataset(
                root=synth_video_root,
                extractor=extractor,
                split=split,
                subjects=synth_splits[split],
                length=window_length,
                stride=window_stride,
                frame_step=synth_frame_step,
                seed=seed,
                augmentation_configs=augmentation_configs if split == "train" else None,
                max_augmentations=augmentation_limit,
                include_faces=True,
                perspective_normalization=perspective_normalization,
                camera_K=SYNTH_CAMERA_K,
                crop_cache=synth_cache,
            )
            for split in target_splits
        }

    eve_datasets = {}
    if "EVE" not in excluded_set:
        eve_common = {
            "root": eve_root,
            "length": window_length,
            "stride": window_stride,
            "include_faces": True,
            "max_gap_periods": 2.5,
            "image_source": "mediapipe_raw",
            "eye_extractor": extractor,
            "eve_zip": eve_archive,
            "raw_cache_dir": eve_raw_cache,
            "perspective_normalization": perspective_normalization,
            "crop_cache": eve_cache,
        }
        if include_train_and_val:
            eve_datasets["train"] = make_eve_dataset(
                **eve_common,
                split="train",
                augmentation_configs=augmentation_configs,
                max_augmentations=augmentation_limit,
                seed=seed,
            )
            eve_datasets["val"] = make_eve_dataset(
                **eve_common,
                split="val",
                augmentation_configs=None,
                seed=seed,
                subject_folders=("val01", "val02", "val03"),
            )
        eve_datasets["test"] = make_eve_dataset(
            **eve_common,
            split="test",
            augmentation_configs=None,
            seed=seed,
            subject_folders=("val04", "val05"),
        )

    if include_train_and_val:
        train_datasets = {}
        validation_datasets = {}
        if "EVE" in eve_datasets or "train" in eve_datasets:
            train_datasets["EVE"] = eve_datasets["train"]
            validation_datasets["EVE"] = eve_datasets["val"]
        if "train" in synthetic_video_datasets:
            train_datasets["SYNTHETIC_OWN_VIDEO"] = synthetic_video_datasets["train"]
            validation_datasets["SYNTHETIC_OWN_VIDEO"] = synthetic_video_datasets["val"]
        train_datasets.update(photo_datasets["train"])
        validation_datasets.update(photo_datasets["val"])
    else:
        train_datasets = {}
        validation_datasets = {}

    test_datasets = {}
    if "test" in eve_datasets:
        test_datasets["EVE"] = eve_datasets["test"]
    if "test" in synthetic_video_datasets:
        test_datasets["SYNTHETIC_OWN_VIDEO"] = synthetic_video_datasets["test"]
    test_datasets.update(photo_datasets["test"])
    return train_datasets, validation_datasets, test_datasets, synth_video_root


def _measure_forward_speed(model, sample, device, *, use_faces: bool, model_name: str, tier: int, window_length: int) -> pd.DataFrame:
    images = sample["images"].unsqueeze(0).to(device)
    head = sample["head_angles"].unsqueeze(0).to(device)
    faces = sample["faces"].unsqueeze(0).to(device) if use_faces else None
    model.eval()
    for _ in range(3):
        with torch.inference_mode():
            _ = model(images, head, faces) if use_faces else model(images, head)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model(images, head, faces) if use_faces else model(images, head)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return pd.DataFrame([{
        "architecture": model_name,
        "tier": tier,
        "T": window_length,
        "streams": 4,
        "mean_ms_per_32_frame_window": float(np.mean(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "windows_per_second": float(1000.0 / np.mean(times_ms)),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
    }])


def _iter_crop_caches(*dataset_dicts):
    seen = {}
    stack = [ds for d in dataset_dicts for ds in d.values()]
    while stack:
        ds = stack.pop()
        cache = getattr(ds, "crop_cache", None)
        if cache is not None:
            seen[id(cache)] = cache
        if hasattr(ds, "datasets"):
            stack.extend(ds.datasets)
        if hasattr(ds, "dataset"):
            stack.append(ds.dataset)
    return list(seen.values())


def _flush_crop_caches(caches) -> None:
    for cache in caches:
        cache.flush()


def _close_crop_caches(caches) -> None:
    for cache in caches:
        cache.close()


def _select_evenly_spaced_indices(total: int, count: int) -> list[int]:
    """Return deterministic evenly spaced sorted unique indices inside 0..total-1."""
    if total < 1 or count < 1:
        return []
    if count >= total:
        return list(range(total))
    indices = np.linspace(0, total - 1, count, dtype=int).tolist()
    return sorted(dict.fromkeys(indices))


def _select_subject_balanced_indices(dataset, count: int) -> list[int]:
    """Deterministically select up to `count` indices balanced across all subjects and interleaved round-robin."""
    total = len(dataset)
    if total < 1 or count < 1:
        return []
    if count >= total:
        return list(range(total))
    subject_ids = extract_dataset_subject_ids(dataset)
    if len(subject_ids) != total:
        return _select_evenly_spaced_indices(total, count)
    buckets: dict[str, list[int]] = {}
    for idx, subj in enumerate(subject_ids):
        buckets.setdefault(str(subj), []).append(idx)
    subjects = sorted(buckets)
    if len(subjects) <= 1:
        return _select_evenly_spaced_indices(total, count)

    quotas = {s: 0 for s in subjects}
    remaining = count
    active = list(subjects)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active = []
        for s in active:
            if remaining <= 0:
                break
            cap = len(buckets[s]) - quotas[s]
            take = min(share, cap, remaining)
            quotas[s] += take
            remaining -= take
            if quotas[s] < len(buckets[s]):
                next_active.append(s)
        active = next_active

    per_subject_picks = [
        [buckets[s][pos] for pos in _select_evenly_spaced_indices(len(buckets[s]), quotas[s])]
        for s in subjects
        if quotas[s] > 0
    ]
    # Interleave across subjects so any batch prefix (e.g. early stopping val subset) spans all subjects equally.
    interleaved: list[int] = []
    max_len = max((len(p) for p in per_subject_picks), default=0)
    for step in range(max_len):
        for picks in per_subject_picks:
            if step < len(picks):
                interleaved.append(picks[step])
    return interleaved[:count]


def evaluate_compiled_test_suite(
    *,
    model,
    test_datasets: dict[str, object],
    synth_video_root: Path,
    run_dir: Path,
    device: torch.device,
    micro_batch_size: int,
    use_faces: bool,
    window_length: int,
    window_stride: int,
    synth_frame_step: int,
    test_piece_rows: int = 1200,
    smoke: bool = False,
    overwrite_existing: bool = False,
    reuse_existing_synth: bool = False,
) -> Path:
    """Evaluate all 4 held-out sources, build a balanced compiled piece CSV, and write the manifest."""
    from .deduplicate_video_predictions import deduplicate_prediction_csv
    from .google_sheets_sync import COMPILED_TEST_SOURCE, COMPILED_TEST_SOURCES, write_evaluation_manifest

    sample_caps = (
        {name: min(len(ds), max(2, micro_batch_size)) for name, ds in test_datasets.items()}
        if smoke
        else {
            name: (
                120 if name == "EVE"
                else (750 if name == "MPIIFACEGAZE" else len(ds))
            )
            for name, ds in test_datasets.items()
        }
    )

    test_counts = {}
    test_summaries = []
    test_evaluated_indices = {}
    source_clean_dfs = {}

    for name, ds in test_datasets.items():
        cap = sample_caps.get(name, len(ds))
        if cap < len(ds):
            eval_ds = Subset(ds, _select_subject_balanced_indices(ds, cap))
        else:
            eval_ds = ds
        loader = DataLoader(
            eval_ds,
            batch_size=micro_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        raw_path = run_dir / f"test_{name.lower()}.csv"
        unique_synth_path = run_dir / f"test_{name.lower()}_unique_central_context.csv"
        unique_synth_summary_path = run_dir / f"test_{name.lower()}_unique_central_context_summary.csv"

        if name == "SYNTHETIC_OWN_VIDEO" and reuse_existing_synth and raw_path.is_file() and unique_synth_path.is_file():
            raw_df = pd.read_csv(raw_path)
            test_counts[name] = int(len(raw_df))
            test_evaluated_indices[name] = list(range(len(eval_ds)))
            test_summaries.append(summarize_prediction_csv(raw_path, source=f"test:{name}"))
            clean_df = pd.read_csv(unique_synth_path)
            if not unique_synth_summary_path.is_file():
                pd.DataFrame([summarize_prediction_csv(unique_synth_path, source=f"test:{name}:unique_central_context")]).to_csv(
                    unique_synth_summary_path, index=False, encoding="utf-8-sig"
                )
        else:
            if overwrite_existing and raw_path.exists():
                raw_path.unlink()
            evaluated_indices = []
            test_counts[name] = evaluate(
                model, loader, device, raw_path, max_batches=None, use_faces=use_faces, evaluated_indices=evaluated_indices
            )
            test_evaluated_indices[name] = evaluated_indices
            test_summaries.append(summarize_prediction_csv(raw_path, source=f"test:{name}"))
            if name == "SYNTHETIC_OWN_VIDEO" and len(eval_ds) == len(ds):
                if overwrite_existing and unique_synth_path.exists():
                    unique_synth_path.unlink()
                if overwrite_existing and unique_synth_summary_path.exists():
                    unique_synth_summary_path.unlink()
                deduplicate_prediction_csv(
                    raw_path,
                    synth_video_root / "cam_left/metadata.parquet",
                    unique_synth_path,
                    unique_synth_summary_path,
                    window_length=window_length,
                    window_stride=window_stride,
                    frame_step=synth_frame_step,
                )
                clean_df = pd.read_csv(unique_synth_path)
            elif name in ("EVE", "SYNTHETIC_OWN_VIDEO"):
                raw_df = pd.read_csv(raw_path)
                clean_df = raw_df.drop_duplicates(
                    subset=["recording", "frame_left", "frame_right", "stream"], keep="first"
                ).reset_index(drop=True)
                unique_path = run_dir / f"test_{name.lower()}_unique.csv"
                clean_df.to_csv(unique_path, index=False, encoding="utf-8-sig")
            else:
                clean_df = pd.read_csv(raw_path)

        clean_df = clean_df[np.isfinite(clean_df["error_deg"].to_numpy(dtype=np.float64))].reset_index(drop=True)
        source_clean_dfs[name] = clean_df

    quota = min(int(test_piece_rows), *(len(df) for df in source_clean_dfs.values()))
    if quota < 1:
        raise ValueError("Every compiled test source must produce at least one valid prediction")

    active_sources = [name for name in COMPILED_TEST_SOURCES if name in source_clean_dfs]
    balanced_pieces = []
    for name in active_sources:
        df = source_clean_dfs[name]
        pick = _select_evenly_spaced_indices(len(df), quota)
        piece = df.iloc[pick].copy()
        piece["source"] = name
        balanced_pieces.append(piece)

    compiled_df = pd.concat(balanced_pieces, ignore_index=True)
    compiled_csv_path = run_dir / "test_compiled_balanced.csv"
    compiled_df.to_csv(compiled_csv_path, index=False, encoding="utf-8-sig")
    compiled_summary = summarize_prediction_csv(compiled_csv_path, source=COMPILED_TEST_SOURCE)
    compiled_summary["piece_rows_per_source"] = int(quota)
    compiled_summary["sources_included"] = ",".join(active_sources)
    pd.DataFrame([compiled_summary]).to_csv(run_dir / "test_summary_compiled_balanced.csv", index=False, encoding="utf-8-sig")

    if (run_dir / "test_synthetic_own_video_unique_central_context_summary.csv").is_file():
        synth_unique_df = pd.read_csv(run_dir / "test_synthetic_own_video_unique_central_context_summary.csv")
        synth_unique_df.to_csv(run_dir / "test_summary_unique_central_context.csv", index=False, encoding="utf-8-sig")

    test_summaries.append(compiled_summary)
    pd.DataFrame(test_summaries).to_csv(run_dir / "test_summary.csv", index=False, encoding="utf-8-sig")
    (run_dir / "test_prediction_counts.json").write_text(json.dumps(test_counts, indent=2), encoding="utf-8")
    (run_dir / "test_evaluated_window_indices.json").write_text(json.dumps(test_evaluated_indices, indent=2), encoding="utf-8")
    primary_video_source = "SYNTHETIC_OWN_VIDEO" if "SYNTHETIC_OWN_VIDEO" in test_datasets else ("EVE" if "EVE" in test_datasets else active_sources[0])
    primary_total_windows = len(test_evaluated_indices[primary_video_source])
    evaluation_scope = {
        "test_datasets": list(test_datasets),
        "primary_video_source": primary_video_source,
        "test_uses_video_only": False,
        "test_piece_rows_per_source": int(quota),
        "test_window_count_by_source": {
            **{name: len(ds) for name, ds in test_datasets.items()},
            primary_video_source: primary_total_windows,
        },
    }
    (run_dir / "evaluation_scope.json").write_text(json.dumps(evaluation_scope, indent=2), encoding="utf-8")

    return write_evaluation_manifest(
        run_dir,
        processed_window_indices=test_evaluated_indices[primary_video_source],
        total_windows=primary_total_windows,
        overwrite=overwrite_existing,
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    mvp_root = Path(__file__).resolve().parents[1]
    project_root = mvp_root.parent
    os.environ.setdefault("MPLCONFIGDIR", str(mvp_root / "models/matplotlib_cache"))
    os.environ.setdefault("TORCH_HOME", str(mvp_root / "models/torch_cache"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(mvp_root / "models/ultralytics_config"))
    os.environ.setdefault("XDG_CACHE_HOME", str(mvp_root / "models/cache"))

    from .google_sheets_sync import (
        EXPECTED_PHOTO_PITCH_SIGNS,
        EXPECTED_PHOTO_YAW_SIGNS,
        publish_metrics,
    )
    from .video_model_zoo import SUPPORTED_VIDEO_MODELS, build_video_gaze_model, model_requires_faces
    from .vision import Eyes

    parser = argparse.ArgumentParser(description="Compiled multisource video gaze trainer")
    parser.add_argument("--model", choices=SUPPORTED_VIDEO_MODELS, default="EyeNet-GRU")
    parser.add_argument("--tier", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--adapter-mode", choices=("v1", "v2"), default="v2")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--cross-view-placement", default="none")
    parser.add_argument("--cross-view-adapter-dim", type=int, default=64)
    parser.add_argument("--cross-view-fusion-type", choices=("mlp", "attention"), default="mlp")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--synth-frame-step", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-interval-seconds", type=float, default=900.0)
    parser.add_argument("--validation-max-batches", type=int, default=50)
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.05)
    parser.add_argument("--early-stopping-min-steps", type=int, default=600)
    parser.add_argument("--early-stopping-val-batches", type=int, default=40)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--resume-run-dir", default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--init-from-checkpoint", default=None)
    parser.add_argument("--eval-only-run-dir", default=None, help="Re-evaluate a completed run directory on the 4-source test suite")
    parser.add_argument("--test-piece-rows", type=int, default=1200, help="Equal test prediction rows sampled from each of the 4 datasets")
    parser.add_argument("--eve-zip", default=None)
    parser.add_argument("--crop-cache-dir", default=str(project_root / "DATA" / "TRAINING_CACHE"))
    parser.add_argument("--augmentation-preset", default=str(Path(__file__).with_name("augmentation_preset.json")))
    parser.add_argument("--no-augmentations", action="store_true")
    parser.add_argument("--no-perspective-normalization", action="store_true")
    parser.add_argument("--exclude-sources", default="", help="Comma-separated dataset names to exclude (e.g. SYNTHETIC_OWN_VIDEO)")
    parser.add_argument("--max-video-train-windows", type=int, default=0, help="Optional subject-balanced cap on video train windows per source (0 = full)")
    parser.add_argument("--mix-temperature", type=float, default=0.0, help="Dataset mixing temperature T (0 = uniform 1/K; >0 = p_i proportional to N_i^(1/T))")
    parser.add_argument("--publish-sheets", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run a 1-epoch 6-step smoke pipeline check")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.steps = 6
        args.validation_max_batches = 4
        args.early_stopping_patience = 0
    if args.epochs < 1 or args.steps < 1:
        raise ValueError("epochs and steps must be positive")
    if args.early_stopping_patience < 0 or args.eval_every_steps < 1:
        raise ValueError("early_stopping_patience must be >= 0 and eval_every_steps must be >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_only_dir = Path(args.eval_only_run_dir) if args.eval_only_run_dir else None
    cli_excluded = tuple(s.strip().upper() for s in str(args.exclude_sources).split(",") if s.strip())
    if eval_only_dir is not None:
        config_path = eval_only_dir / "training_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing training_config.json in {eval_only_dir}")
        saved_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        args.model = str(saved_cfg["model"])
        args.tier = int(saved_cfg["tier"])
        args.backbone = str(saved_cfg.get("selected_backbone") or "resnet18")
        args.adapter_mode = str(saved_cfg.get("adapter_mode") or "v1")
        args.weights = saved_cfg.get("weights")
        args.length = int(saved_cfg["window_length"])
        args.stride = int(saved_cfg["window_stride"])
        args.synth_frame_step = int(saved_cfg["synthetic_frame_step"])
        args.cross_view_placement = str(saved_cfg.get("cross_view_placement") or "none")
        args.cross_view_adapter_dim = int(saved_cfg.get("cross_view_adapter_dim", 64))
        args.cross_view_fusion_type = str(saved_cfg.get("cross_view_fusion_type") or "mlp")
        args.rank = int(saved_cfg.get("lora_rank", 8))
        args.alpha = int(saved_cfg.get("lora_alpha", 8))
        args.seed = int(saved_cfg.get("seed", 42))
        perspective_norm = bool(saved_cfg.get("perspective_normalization", True))
        saved_mix = saved_cfg.get("source_mix") or {}
        if saved_mix:
            cli_excluded = tuple(s for s in DEFAULT_SOURCE_MIX if s not in saved_mix)
        run_dir = eval_only_dir
    else:
        perspective_norm = not args.no_perspective_normalization
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(
            args.resume_run_dir
            or (Path(args.resume_checkpoint).parent if args.resume_checkpoint else None)
            or args.run_dir
            or (mvp_root / "experiments" / "video_training_runs" / f"{stamp}_{args.model.replace(' ', '_').replace('/', '_')}")
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dir.mkdir(parents=True, exist_ok=True)
    log_event(
        run_dir,
        "train_multisource",
        f"startup model={args.model} tier={args.tier} backbone={args.backbone} adapter_mode={args.adapter_mode} "
        f"cv={args.cross_view_placement} dim={args.cross_view_adapter_dim} fusion={args.cross_view_fusion_type} "
        f"epochs={args.epochs} steps={args.steps} es_patience={args.early_stopping_patience} "
        f"eval_every={args.eval_every_steps} excluded={list(cli_excluded)} eval_only={eval_only_dir is not None}",
    )

    preset = None if (args.no_augmentations or eval_only_dir is not None) else load_preset(args.augmentation_preset)
    augmentation_configs = None if preset is None else preset["configs"]
    augmentation_limit = 0 if preset is None else int(preset["max_transforms"])
    extractor = Eyes(project_root / "DATA" / "SYNTHETIC_OWN" / "models" / "face_landmarker.task", size=(128, 128), context_scale=1.2)

    eve_zip_path = Path(args.eve_zip) if args.eve_zip else resolve_eve_zip_path(project_root / "DATA")
    crop_cache_dir = None if str(args.crop_cache_dir).strip().lower() in ("none", "") else Path(args.crop_cache_dir)
    log_event(
        run_dir,
        "train_multisource",
        f"eve_zip={eve_zip_path} perspective_normalization={perspective_norm} crop_cache_dir={crop_cache_dir}",
    )

    train_datasets, validation_datasets, test_datasets, synth_video_root = build_compiled_datasets(
        project_root=project_root,
        extractor=extractor,
        augmentation_configs=augmentation_configs,
        augmentation_limit=augmentation_limit,
        window_length=args.length,
        window_stride=args.stride,
        synth_frame_step=args.synth_frame_step,
        seed=args.seed,
        perspective_normalization=perspective_norm,
        eve_zip=eve_zip_path,
        crop_cache_dir=crop_cache_dir,
        include_train_and_val=(eval_only_dir is None),
        excluded_sources=cli_excluded,
    )
    crop_caches = _iter_crop_caches(train_datasets, validation_datasets, test_datasets)

    use_faces = model_requires_faces(args.model)
    model = build_video_gaze_model(
        args.model,
        args.tier,
        weights=args.weights,
        rank=args.rank,
        alpha=args.alpha,
        backbone_dir=mvp_root / "models/weights/backbones",
        backbone_name=args.backbone,
        cross_view_placement=args.cross_view_placement,
        cross_view_adapter_dim=args.cross_view_adapter_dim,
        cross_view_fusion_type=args.cross_view_fusion_type,
        window_length=args.length,
        adapter_mode=args.adapter_mode,
    ).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log_event(
        run_dir,
        "train_multisource",
        f"model_built total_params={total_params} trainable_params={trainable_params} use_faces={use_faces}",
    )

    if eval_only_dir is not None:
        best_path = run_dir / "best_model.pt"
        ckpt_path = best_path if best_path.is_file() else (run_dir / "latest_resume.pt")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        log_event(run_dir, "evaluate_multisource", f"eval_only loaded={ckpt_path.name}")
        (run_dir / "test_synthetic_own_still.csv").unlink(missing_ok=True)
        try:
            manifest_path = evaluate_compiled_test_suite(
                model=model,
                test_datasets=test_datasets,
                synth_video_root=synth_video_root,
                run_dir=run_dir,
                device=device,
                micro_batch_size=args.micro_batch_size,
                use_faces=use_faces,
                window_length=args.length,
                window_stride=args.stride,
                synth_frame_step=args.synth_frame_step,
                test_piece_rows=args.test_piece_rows,
                smoke=args.smoke,
                overwrite_existing=True,
                reuse_existing_synth=False,
            )
        finally:
            _close_crop_caches(crop_caches)
        log_event(run_dir, "evaluate_multisource", f"manifest={manifest_path}")
        if args.publish_sheets:
            receipt = publish_metrics(run_dir)
            log_event(run_dir, "google_sheets_sync", f"published row={receipt['row']} transport={receipt['transport']}")
            print("Google Sheets updated:", receipt)
        print("Eval completed:", run_dir)
        return

    speed_source = "SYNTHETIC_OWN_VIDEO" if "SYNTHETIC_OWN_VIDEO" in validation_datasets else ("EVE" if "EVE" in validation_datasets else next(iter(validation_datasets)))
    speed_df = _measure_forward_speed(
        model,
        validation_datasets[speed_source][0],
        device,
        use_faces=use_faces,
        model_name=args.model,
        tier=args.tier,
        window_length=args.length,
    )
    speed_df.to_csv(run_dir / "model_forward_speed.csv", index=False, encoding="utf-8-sig")

    raw_train_sizes = {name: len(ds) for name, ds in train_datasets.items()}
    if args.max_video_train_windows > 0:
        for vname in ("EVE", "SYNTHETIC_OWN_VIDEO"):
            if vname in train_datasets and len(train_datasets[vname]) > args.max_video_train_windows:
                full_len = len(train_datasets[vname])
                picks = _select_subject_balanced_indices(train_datasets[vname], args.max_video_train_windows)
                train_datasets[vname] = Subset(train_datasets[vname], picks)
                log_event(
                    run_dir,
                    "train_multisource",
                    f"subject_balanced_video_cap source={vname} full={full_len} capped={len(picks)}",
                )

    train_loaders = {}
    for idx, (name, ds) in enumerate(train_datasets.items()):
        gen = torch.Generator().manual_seed(args.seed + idx)
        subject_ids = extract_dataset_subject_ids(ds)
        train_loaders[name] = DataLoader(
            ds,
            batch_size=args.micro_batch_size,
            sampler=SubjectBalancedStatefulSampler(ds, subject_ids, seed=args.seed + idx, shuffle=True),
            drop_last=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            generator=gen,
        )
    # Stratify validation sets round-robin across all validation subjects so every check measures full diversity.
    val_target_samples = (
        args.validation_max_batches * args.micro_batch_size
        if args.validation_max_batches is not None
        else None
    )
    validation_loaders = {}
    for name, ds in validation_datasets.items():
        if val_target_samples is not None and val_target_samples < len(ds):
            val_ds = Subset(ds, _select_subject_balanced_indices(ds, val_target_samples))
        else:
            val_ds = ds
        validation_loaders[name] = DataLoader(
            val_ds,
            batch_size=args.micro_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

    active_source_mix = compute_source_mix(raw_train_sizes, temperature=float(args.mix_temperature))
    _, source_updates = build_source_schedule(active_source_mix, args.steps, args.seed)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    init_from_path = Path(args.init_from_checkpoint).resolve() if args.init_from_checkpoint else None
    init_from_step = None
    if init_from_path is not None:
        if not init_from_path.is_file():
            raise FileNotFoundError(f"--init-from-checkpoint missing: {init_from_path}")
        init_payload = torch.load(init_from_path, map_location="cpu", weights_only=False)
        model.load_state_dict(init_payload["model"], strict=True)
        if "optimizer" in init_payload:
            try:
                optimizer.load_state_dict(init_payload["optimizer"])
                for group in optimizer.param_groups:
                    group["lr"] = args.lr
            except Exception as exc:
                log_event(run_dir, "train_multisource", f"init_optimizer_skipped reason={exc}")
        init_from_step = int(init_payload.get("progress", {}).get("global_step", 0))
        log_event(run_dir, "train_multisource", f"initialized_from={init_from_path} prior_step={init_from_step}")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        threshold=args.early_stopping_min_delta,
        threshold_mode="abs",
        min_lr=1e-5,
    )

    weights_sha256 = None
    if args.weights and Path(args.weights).is_file():
        digest = hashlib.sha256()
        with Path(args.weights).open("rb") as h:
            for block in iter(lambda: h.read(1024 * 1024), b""):
                digest.update(block)
        weights_sha256 = digest.hexdigest()

    training_config = {
        "model": args.model,
        "tier": args.tier,
        "weights": str(args.weights) if args.weights else None,
        "weights_sha256": weights_sha256,
        "initialized_from_checkpoint": str(init_from_path) if init_from_path else None,
        "initialized_from_step": init_from_step,
        "backbone": getattr(model, "_backbone_metadata", {}),
        "selected_backbone": args.backbone,
        "adapter_mode": args.adapter_mode,
        "window_length": args.length,
        "window_stride": args.stride,
        "synthetic_frame_step": args.synth_frame_step,
        "micro_batch_size": args.micro_batch_size,
        "gradient_accumulation": args.grad_accumulation,
        "effective_batch_size": args.micro_batch_size * args.grad_accumulation,
        "train_steps_per_epoch": args.steps,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "mix_temperature": float(args.mix_temperature),
        "source_mix": active_source_mix,
        "source_updates_per_epoch": source_updates,
        "sampler_policy": "subject_balanced_round_robin",
        "validation_policy": "subject_balanced_round_robin",
        "photo_pitch_signs": dict(EXPECTED_PHOTO_PITCH_SIGNS),
        "photo_yaw_signs": dict(EXPECTED_PHOTO_YAW_SIGNS),
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "cross_view_placement": args.cross_view_placement,
        "cross_view_adapter_dim": args.cross_view_adapter_dim,
        "cross_view_fusion_type": args.cross_view_fusion_type,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "early_stopping_min_steps": args.early_stopping_min_steps,
        "eval_every_steps": args.eval_every_steps,
        "early_stopping_val_batches": args.early_stopping_val_batches,
        "augmentation_preset": None if args.no_augmentations else str(args.augmentation_preset),
        "augmentation_limit": augmentation_limit,
        "seed": args.seed,
        "device": str(device),
        "max_validation_batches_per_source": args.validation_max_batches,
        "perspective_normalization": perspective_norm,
        "excluded_sources": list(dict.fromkeys((*EXCLUDED_SOURCES, *cli_excluded))),
    }
    (run_dir / "training_config.json").write_text(json.dumps(training_config, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = initialize_metrics_csv(
        run_dir / "train_metrics.csv",
        [
            "epoch", "batch", "source", "loss", "valid_labels", "micro_batches",
            "augmentation_seeds", "augmentation_names", "recordings",
        ],
    )
    es_history_path = initialize_metrics_csv(
        run_dir / "early_stopping_history.csv",
        [
            "global_step", "macro_val_mean_deg", "val_eve_deg", "val_synth_vid_deg",
            "val_mpii_deg", "val_columbia_deg", "improved", "no_improve_checks",
        ],
    )
    best_model_path = run_dir / "best_model.pt"

    mutable_keys = {
        "micro_batch_size", "gradient_accumulation", "effective_batch_size",
        "train_steps_per_epoch", "epochs", "early_stopping_patience",
        "early_stopping_min_delta", "early_stopping_min_steps", "eval_every_steps",
    }
    checkpoint_manager = TrainingCheckpointManager(
        run_dir=run_dir,
        model=model,
        optimizer=optimizer,
        loaders=train_loaders,
        metadata=training_config,
        interval_seconds=args.checkpoint_interval_seconds,
        mutable_metadata_keys=mutable_keys,
    )

    if args.resume_checkpoint is not None or (args.resume_run_dir is not None and checkpoint_manager.latest_path.is_file()):
        resume_path = args.resume_checkpoint or checkpoint_manager.latest_path
        resume_progress = checkpoint_manager.restore(resume_path, metrics_path=metrics_path)
        checkpoint_manager.maybe_save(resume_progress, metrics_path)
        start_epoch = int(resume_progress["epoch"])
        first_update = int(resume_progress["next_update_index"])
        global_step = int(resume_progress["global_step"])
        log_event(run_dir, "train_multisource", f"restored from={resume_path} progress={resume_progress}")
    else:
        start_epoch = 0
        first_update = 0
        global_step = 0
        checkpoint_manager.save({"epoch": 0, "next_update_index": 0, "global_step": 0}, metrics_path, reason="initial")

    best_val_deg = float("inf")
    best_step = global_step
    no_improve_checks = 0
    if es_history_path.is_file():
        with es_history_path.open(encoding="utf-8-sig", newline="") as handle:
            es_rows = [r for r in csv.DictReader(handle) if int(r["global_step"]) <= global_step]
        for row in es_rows:
            val_deg = float(row["macro_val_mean_deg"])
            if val_deg < best_val_deg:
                best_val_deg = val_deg
                best_step = int(row["global_step"])
        if es_rows:
            no_improve_checks = int(es_rows[-1]["no_improve_checks"])

    def _record_val_check(step_num: int) -> bool:
        nonlocal best_val_deg, best_step, no_improve_checks
        macro_deg, per_src = evaluate_validation_macro_deg(
            model, validation_loaders, device, max_batches=args.early_stopping_val_batches, use_faces=use_faces
        )
        improved = macro_deg < (best_val_deg - args.early_stopping_min_delta)
        if improved:
            best_val_deg = macro_deg
            best_step = step_num
            no_improve_checks = 0
            checkpoint_manager._atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "global_step": step_num,
                    "macro_val_mean_deg": best_val_deg,
                    "per_source": per_src,
                },
                best_model_path,
            )
        else:
            no_improve_checks += 1
        if step_num > 0:
            scheduler.step(macro_deg)
        current_lr = optimizer.param_groups[0]["lr"]
        with es_history_path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow([
                step_num, f"{macro_deg:.6f}",
                f"{per_src.get('EVE', float('nan')):.6f}",
                f"{per_src.get('SYNTHETIC_OWN_VIDEO', float('nan')):.6f}",
                f"{per_src.get('MPIIFACEGAZE', float('nan')):.6f}",
                f"{per_src.get('COLUMBIAGAZE', float('nan')):.6f}",
                int(improved), no_improve_checks,
            ])
            handle.flush()
            os.fsync(handle.fileno())
        log_event(
            run_dir,
            "early_stopping_eval",
            f"step={step_num} macro={macro_deg:.4f} best={best_val_deg:.4f}@{best_step} "
            f"improved={improved} patience={no_improve_checks}/{args.early_stopping_patience} lr={current_lr:.2e} "
            f"eve={per_src.get('EVE', 0):.2f} synth={per_src.get('SYNTHETIC_OWN_VIDEO', 0):.2f} "
            f"mpii={per_src.get('MPIIFACEGAZE', 0):.2f} columbia={per_src.get('COLUMBIAGAZE', 0):.2f}",
        )
        return bool(
            args.early_stopping_patience > 0
            and step_num >= args.early_stopping_min_steps
            and no_improve_checks >= args.early_stopping_patience
        )

    if args.early_stopping_patience > 0 and global_step == 0 and not best_model_path.is_file():
        _record_val_check(0)

    watchdog_stop_file = run_dir / ".checkpoint_watchdog.stop"
    watchdog_stop_file.unlink(missing_ok=True)
    watchdog_log_dir = Path("D:/Programs/AGENTIC/logs")
    watchdog_log_dir.mkdir(parents=True, exist_ok=True)
    watchdog_process = subprocess.Popen(
        [
            sys.executable, "-m", "gaze_pipeline.checkpoint_watchdog",
            "--run-dir", str(run_dir),
            "--interval-seconds", str(int(args.checkpoint_interval_seconds)),
            "--stop-file", str(watchdog_stop_file),
            "--log-file", str(watchdog_log_dir / f"{run_dir.name}_checkpoint_watchdog.log"),
            "--owner-pid", str(os.getpid()),
        ],
        cwd=str(mvp_root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    stopped_early = False
    completed_epochs = start_epoch
    try:
        for epoch in range(start_epoch, args.epochs):
            for ds in train_datasets.values():
                _set_epoch_recursive(ds, epoch)

            def save_if_due(progress):
                if watchdog_process.poll() is not None:
                    raise RuntimeError("wall-clock checkpoint watchdog exited during training")
                saved = checkpoint_manager.maybe_save(progress, metrics_path)
                if saved is not None:
                    _flush_crop_caches(crop_caches)
                    log_event(run_dir, "train_multisource", f"wallclock_checkpoint path={saved.name} progress={progress}")

            def check_early_stop(step_num: int) -> bool:
                if args.early_stopping_patience <= 0 or step_num <= 0:
                    return False
                if step_num % args.eval_every_steps != 0:
                    return False
                return _record_val_check(step_num)

            res = train_mixed_epoch(
                model=model,
                loaders=train_loaders,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                output_csv=metrics_path,
                source_mix=active_source_mix,
                steps=args.steps,
                accumulation_steps=args.grad_accumulation,
                seed=args.seed,
                use_faces=use_faces,
                start_update_index=first_update if epoch == start_epoch else 0,
                global_step_start=global_step,
                checkpoint_callback=save_if_due,
                step_callback=check_early_stop,
            )
            global_step += res["optimizer_steps"]
            _flush_crop_caches(crop_caches)
            if res.get("stopped_early"):
                stopped_early = True
                completed_epochs = epoch
                log_event(run_dir, "early_stopping_triggered", f"stopped_at_step={global_step} best_step={best_step} best_val_deg={best_val_deg:.4f}")
                break
            completed_epochs = epoch + 1
            ckpt = checkpoint_manager.save(
                {"epoch": epoch + 1, "next_update_index": 0, "global_step": global_step},
                metrics_path,
                reason="epoch_end",
            )
            log_event(run_dir, "train_multisource", f"epoch_end epoch={epoch + 1} global_step={global_step} ckpt={ckpt.name}")

        if args.early_stopping_patience > 0 and best_model_path.is_file():
            if not stopped_early and global_step > 0 and (global_step % args.eval_every_steps != 0):
                _record_val_check(global_step)
            best_payload = torch.load(best_model_path, map_location="cpu", weights_only=False)
            model.load_state_dict(best_payload["model"], strict=True)
            log_event(
                run_dir,
                "early_stopping_restored",
                f"restored best_step={best_step} best_val_macro_deg={best_val_deg:.4f} final_step={global_step}",
            )
            checkpoint_manager.save(
                {
                    "epoch": completed_epochs,
                    "next_update_index": 0,
                    "global_step": global_step,
                    "early_stopped": stopped_early,
                    "best_step": best_step,
                    "best_val_macro_deg": best_val_deg,
                },
                metrics_path,
                reason="early_stopping_best" if stopped_early else "final_best_restored",
            )
    finally:
        _flush_crop_caches(crop_caches)
        watchdog_stop_file.write_text("stop\n", encoding="utf-8")
        try:
            watchdog_process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            watchdog_process.terminate()
            watchdog_process.wait(timeout=10)
        watchdog_stop_file.unlink(missing_ok=True)

    validation_counts = {}
    validation_summaries = []
    for name, loader in validation_loaders.items():
        path = run_dir / f"validation_{name.lower()}.csv"
        validation_counts[name] = evaluate(
            model, loader, device, path, max_batches=args.validation_max_batches, use_faces=use_faces
        )
        summary = summarize_prediction_csv(path, source=f"val:{name}")
        validation_summaries.append({
            **summary,
            "batches_evaluated": min(len(loader), args.validation_max_batches) if args.validation_max_batches else len(loader),
            "batches_limit": args.validation_max_batches,
        })
        log_event(
            run_dir,
            "val_summary",
            f"source={name} mean={summary['mean_angular_error_deg']:.4f} median={summary['median_angular_error_deg']:.4f} r2={summary['r2_gaze_vector_mean']:.4f}",
        )
    _flush_crop_caches(crop_caches)
    (run_dir / "validation_prediction_counts.json").write_text(json.dumps(validation_counts, indent=2), encoding="utf-8")
    pd.DataFrame(validation_summaries).to_csv(run_dir / "validation_summary.csv", index=False, encoding="utf-8-sig")

    try:
        manifest_path = evaluate_compiled_test_suite(
            model=model,
            test_datasets=test_datasets,
            synth_video_root=synth_video_root,
            run_dir=run_dir,
            device=device,
            micro_batch_size=args.micro_batch_size,
            use_faces=use_faces,
            window_length=args.length,
            window_stride=args.stride,
            synth_frame_step=args.synth_frame_step,
            test_piece_rows=args.test_piece_rows,
            smoke=args.smoke,
            overwrite_existing=False,
            reuse_existing_synth=False,
        )
    finally:
        _close_crop_caches(crop_caches)
    log_event(run_dir, "evaluate_multisource", f"manifest={manifest_path}")

    if args.publish_sheets:
        receipt = publish_metrics(run_dir)
        log_event(run_dir, "google_sheets_sync", f"published row={receipt['row']} transport={receipt['transport']}")
        print("Google Sheets updated:", receipt)
    print("Run completed:", run_dir)


if __name__ == "__main__":
    main()
