import pandas as pd
import pytest

from gaze_pipeline.deduplicate_video_predictions import deduplicate_video_predictions


def _overlapping_fixture():
    metadata = pd.DataFrame({
        "subject": ["s1"] * 8,
        "take_id": [1] * 8,
        "frame_id": list(range(8)),
    })
    rows = []
    for start in (0, 2, 4):
        for timestep in range(4):
            frame_id = start + timestep
            if frame_id >= len(metadata):
                continue
            rows.append({
                "recording": "s1_take01",
                "frame_left": frame_id,
                "frame_right": frame_id,
                "stream": 0,
                "prediction_pitch": float(start),
            })
    return pd.DataFrame(rows), metadata


def test_selects_single_prediction_with_maximum_central_context():
    predictions, metadata = _overlapping_fixture()
    result, stats = deduplicate_video_predictions(
        predictions,
        metadata,
        window_length=4,
        window_stride=2,
        frame_step=1,
    )

    assert len(result) == 8
    assert not result.duplicated(["recording", "frame_left", "frame_right", "stream"]).any()
    assert stats == {
        "input_prediction_rows": 12,
        "unique_frame_stream_rows": 8,
        "removed_overlapping_rows": 4,
        "overlapping_frame_stream_groups": 4,
    }
    # Frame 3 is at t=3 in window 0 (score 0) and t=1 in window 2 (score 1).
    frame_three = result.loc[result["frame_left"] == 3].iloc[0]
    assert frame_three["window_start_sample_index"] == 2
    assert frame_three["timestep"] == 1
    assert frame_three["context_score"] == 1


def test_rejects_prediction_rows_that_do_not_match_window_membership():
    predictions, metadata = _overlapping_fixture()
    duplicate_frame_rows = predictions.index[predictions["frame_left"] == 3]
    predictions = predictions.drop(duplicate_frame_rows[0]).reset_index(drop=True)
    with pytest.raises(ValueError, match="window membership mismatch"):
        deduplicate_video_predictions(
            predictions,
            metadata,
            window_length=4,
            window_stride=2,
            frame_step=1,
        )
