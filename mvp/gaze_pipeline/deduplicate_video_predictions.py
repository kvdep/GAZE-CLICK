"""Select one central-context prediction per labelled video frame and stream."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .training_metrics import summarize_prediction_csv


PREDICTION_KEY = ["recording", "frame_left", "frame_right", "stream"]


def build_frame_window_contexts(
    metadata: pd.DataFrame,
    *,
    window_length: int,
    window_stride: int,
    frame_step: int,
) -> dict[tuple[str, int], list[dict[str, int]]]:
    """Recreate valid window memberships using SyntheticOwnVideoDataset rules."""
    if window_length < 1 or window_stride < 1 or frame_step < 1:
        raise ValueError("window_length, window_stride, and frame_step must be positive")
    required = {"subject", "take_id", "frame_id"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata lacks columns: {sorted(missing)}")

    contexts: dict[tuple[str, int], list[dict[str, int]]] = defaultdict(list)
    for (subject, take_id), group in metadata.groupby(["subject", "take_id"], sort=True):
        recording = f"{str(subject)}_take{int(take_id):02d}"
        frame_ids = (
            group.sort_values("frame_id", kind="stable")["frame_id"]
            .to_numpy(dtype=np.int64)[::frame_step]
        )
        for start in range(0, len(frame_ids) - window_length + 1, window_stride):
            window_frame_ids = frame_ids[start:start + window_length]
            if not np.all(np.diff(window_frame_ids) == frame_step):
                continue
            for timestep, frame_id in enumerate(window_frame_ids):
                contexts[(recording, int(frame_id))].append({
                    "window_start_sample_index": int(start),
                    "timestep": int(timestep),
                    "context_score": int(min(timestep, window_length - 1 - timestep)),
                })
    return dict(contexts)


def deduplicate_video_predictions(
    predictions: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    window_length: int,
    window_stride: int,
    frame_step: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep the most central valid window prediction for every frame and stream.

    Input row order must be the sequential DataLoader order used by the video
    evaluator: windows sorted by recording/start, then timestep, then stream.
    This matches ``SyntheticOwnVideoDataset`` and ``shuffle=False`` test loading.
    """
    missing = set(PREDICTION_KEY) - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction CSV lacks key columns: {sorted(missing)}")
    if not np.array_equal(
        predictions["frame_left"].to_numpy(), predictions["frame_right"].to_numpy()
    ):
        raise ValueError("video predictions must use the same frame id for both camera labels")

    contexts = build_frame_window_contexts(
        metadata,
        window_length=window_length,
        window_stride=window_stride,
        frame_step=frame_step,
    )
    selected_rows: list[int] = []
    selected_context: dict[int, dict[str, int]] = {}
    grouped = predictions.groupby(PREDICTION_KEY, sort=False, dropna=False).indices
    for key, positions_array in grouped.items():
        recording, frame_left, _frame_right, _stream = key
        frame_id = int(frame_left)
        candidate_contexts = contexts.get((str(recording), frame_id), [])
        positions = [int(position) for position in positions_array]
        if len(positions) != len(candidate_contexts):
            raise ValueError(
                f"window membership mismatch for {key}: CSV has {len(positions)} rows, "
                f"metadata predicts {len(candidate_contexts)} windows"
            )
        if not positions:
            continue
        best_index = max(
            range(len(candidate_contexts)),
            key=lambda index: candidate_contexts[index]["context_score"],
        )
        row_position = positions[best_index]
        selected_rows.append(row_position)
        selected_context[row_position] = {
            **candidate_contexts[best_index],
            "overlap_count": len(candidate_contexts),
        }

    selected_rows.sort()
    result = predictions.iloc[selected_rows].copy().reset_index(drop=True)
    result["window_start_sample_index"] = [
        selected_context[position]["window_start_sample_index"] for position in selected_rows
    ]
    result["timestep"] = [selected_context[position]["timestep"] for position in selected_rows]
    result["context_score"] = [
        selected_context[position]["context_score"] for position in selected_rows
    ]
    result["overlap_count"] = [
        selected_context[position]["overlap_count"] for position in selected_rows
    ]
    stats = {
        "input_prediction_rows": int(len(predictions)),
        "unique_frame_stream_rows": int(len(result)),
        "removed_overlapping_rows": int(len(predictions) - len(result)),
        "overlapping_frame_stream_groups": int(
            sum(len(positions) > 1 for positions in grouped.values())
        ),
    }
    return result, stats


def deduplicate_prediction_csv(
    prediction_csv: str | Path,
    metadata_parquet: str | Path,
    output_csv: str | Path,
    summary_csv: str | Path,
    *,
    window_length: int,
    window_stride: int,
    frame_step: int,
) -> dict[str, int]:
    """Write new deduplicated CSV and generated metric summary; keep input intact."""
    prediction_csv = Path(prediction_csv)
    metadata_parquet = Path(metadata_parquet)
    output_csv = Path(output_csv)
    summary_csv = Path(summary_csv)
    if output_csv.exists() or summary_csv.exists():
        raise FileExistsError("refusing to overwrite an existing deduplicated result")
    predictions = pd.read_csv(prediction_csv)
    metadata = pd.read_parquet(metadata_parquet, columns=["subject", "take_id", "frame_id"])
    result, stats = deduplicate_video_predictions(
        predictions,
        metadata,
        window_length=window_length,
        window_stride=window_stride,
        frame_step=frame_step,
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False, encoding="utf-8-sig")
    summary = summarize_prediction_csv(output_csv, source="test:SYNTHETIC_OWN_VIDEO:unique_central_context")
    summary.update(stats)
    summary.update({
        "window_length": int(window_length),
        "window_stride": int(window_stride),
        "frame_step": int(frame_step),
        "deduplication_policy": "maximum min(t, T-1-t) within the valid overlapping windows",
    })
    pd.DataFrame([summary]).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--window-length", type=int, required=True)
    parser.add_argument("--window-stride", type=int, required=True)
    parser.add_argument("--frame-step", type=int, required=True)
    args = parser.parse_args()
    stats = deduplicate_prediction_csv(
        args.predictions,
        args.metadata,
        args.output,
        args.summary,
        window_length=args.window_length,
        window_stride=args.window_stride,
        frame_step=args.frame_step,
    )
    print(pd.DataFrame([stats]).to_string(index=False))
    print(f"deduplicated predictions: {Path(args.output).resolve()}")
    print(f"generated metric summary: {Path(args.summary).resolve()}")


if __name__ == "__main__":
    main()
