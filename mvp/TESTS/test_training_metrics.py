import sys
from pathlib import Path

import pandas as pd
import pytest

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.training_metrics import summarize_prediction_csv


def test_training_summary_uses_only_finite_prediction_rows(tmp_path):
    predictions = pd.DataFrame({
        "target_pitch": [0.0, 0.1, 0.2, float("nan")],
        "target_yaw": [0.0, 0.2, -0.1, 0.0],
        "prediction_pitch": [0.0, 0.1, 0.2, 0.0],
        "prediction_yaw": [0.0, 0.2, -0.1, 0.0],
        "error_deg": [0.0, 0.0, 0.0, float("nan")],
    })
    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)

    summary = summarize_prediction_csv(path, source="test:SYNTHETIC_OWN_VIDEO")

    assert summary["source"] == "test:SYNTHETIC_OWN_VIDEO"
    assert summary["prediction_rows_total"] == 4
    assert summary["prediction_rows_valid"] == 3
    assert summary["mean_angular_error_deg"] == 0
    assert summary["median_angular_error_deg"] == 0
    assert summary["r2_gaze_vector_mean"] == pytest.approx(1.0)


def test_training_summary_rejects_empty_valid_set(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame({
        "target_pitch": [float("nan")], "target_yaw": [0.0],
        "prediction_pitch": [0.0], "prediction_yaw": [0.0], "error_deg": [1.0],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no finite labelled rows"):
        summarize_prediction_csv(path)
