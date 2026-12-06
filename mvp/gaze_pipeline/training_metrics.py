"""Code-generated angular-error summaries for the shared gaze evaluator."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .eve_video_training import pitchyaw_to_vector


def summarize_prediction_csv(prediction_csv: str | Path, source: str | None = None):
    """Return angular and unit-vector R² metrics from an evaluate() prediction CSV."""
    prediction_csv = Path(prediction_csv)
    frame = pd.read_csv(prediction_csv)
    required = {
        "target_pitch", "target_yaw", "prediction_pitch", "prediction_yaw", "error_deg",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"prediction CSV is missing columns: {sorted(missing)}")
    finite = np.isfinite(frame[list(required)].to_numpy(dtype=np.float64)).all(axis=1)
    valid = frame.loc[finite].copy()
    if valid.empty:
        raise ValueError(f"prediction CSV has no finite labelled rows: {prediction_csv}")
    target_angles = torch.from_numpy(np.array(
        valid[["target_pitch", "target_yaw"]].to_numpy(dtype=np.float64),
        dtype=np.float64, copy=True,
    ))
    prediction_angles = torch.from_numpy(np.array(
        valid[["prediction_pitch", "prediction_yaw"]].to_numpy(dtype=np.float64),
        dtype=np.float64, copy=True,
    ))
    target_vectors = pitchyaw_to_vector(target_angles).numpy()
    prediction_vectors = pitchyaw_to_vector(prediction_angles).numpy()
    r2_values = []
    for axis in range(3):
        truth = target_vectors[:, axis]
        predicted = prediction_vectors[:, axis]
        total = float(np.square(truth - truth.mean()).sum())
        residual = float(np.square(truth - predicted).sum())
        r2_values.append(float(1.0 - residual / total) if total > 1e-12 else float("nan"))
    errors = valid["error_deg"].to_numpy(dtype=np.float64)
    return {
        "source": source or prediction_csv.stem,
        "prediction_csv": str(prediction_csv.resolve()),
        "prediction_rows_total": int(len(frame)),
        "prediction_rows_valid": int(len(valid)),
        "mean_angular_error_deg": float(errors.mean()),
        "median_angular_error_deg": float(np.median(errors)),
        "std_angular_error_deg": float(errors.std(ddof=0)),
        "p95_angular_error_deg": float(np.percentile(errors, 95)),
        "r2_gaze_x": r2_values[0],
        "r2_gaze_y": r2_values[1],
        "r2_gaze_z": r2_values[2],
        "r2_gaze_vector_mean": float(np.nanmean(r2_values)),
    }
