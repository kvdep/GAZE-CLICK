"""Programmatic verification and Google Sheets leaderboard publishing for evaluated runs."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd
import torch

from .training_metrics import summarize_prediction_csv

SHEET_ID = "1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo"
SHEET_GID = 0
LOG_SHEET_GID = 1483585971
CREDENTIALS_ENV = "GAZE_GOOGLE_SHEETS_CREDENTIALS_FILE"
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
SYNTHETIC_VIDEO_SOURCE = "test:SYNTHETIC_OWN_VIDEO:unique_central_context"
COMPILED_TEST_SOURCE = "test:COMPILED_BALANCED"
COMPILED_TEST_SOURCES = (
    "EVE",
    "SYNTHETIC_OWN_VIDEO",
    "MPIIFACEGAZE",
    "COLUMBIAGAZE",
)
EXPECTED_PHOTO_PITCH_SIGNS = {
    "MPIIFACEGAZE": 1.0,
    "COLUMBIAGAZE": 1.0,
}
EXPECTED_PHOTO_YAW_SIGNS = {
    "MPIIFACEGAZE": 1.0,
    "COLUMBIAGAZE": -1.0,
}
HEADERS = {
    "model": "Название модели / Архитектура",
    "input": "input",
    "mean": "Ошибка 5: Тестовый датасет (Mean deg)",
    "median": "Ошибка 6: Тестовый датасет (Median deg)",
    "r2": "Ошибка 8: Тестовый датасет (Корреляция R2)",
}
EXTRA_HEADERS = {
    "applicability": "Применимость",
    "gpu_ms": "Задержка GPU (мс)",
    "vram_mb": "Потребление VRAM (МБ)",
    "weights": "Место, где лежат веса",
}
LOG_HEADERS = (
    "Дата / Время",
    "Run ID",
    "Модель / Архитектура",
    "Tier",
    "Backbone",
    "Адаптеры / CrossView",
    "Вход",
    "Источники",
    "Шаги (Best / Stop / Max)",
    "Время обучения (мин)",
    "COMPILED Mean (°)",
    "COMPILED Median (°)",
    "COMPILED P95 (°)",
    "COMPILED R²",
    "EVE Mean (°)",
    "EVE Median (°)",
    "MPII Mean (°)",
    "Columbia Mean (°)",
    "Synth Mean (°)",
    "Best Val Macro (°)",
    "Best Val EVE (°)",
    "GPU Инф. (мс)",
    "FPS (окон/с)",
    "VRAM Инф. (МБ)",
    "Train RAM / VRAM пик (МБ)",
    "Параметры (Train / Total)",
    "Гиперпараметры",
    "Обновил BEST?",
    "Описание эксперимента, что изменилось и куда двигаться",
)
TIER2_SHEET_NAMES = {
    "EyeNet-GRU": "EyeNet-GRU (ResNet-18 + GRU)",
    "ST-Gaze": "ST-Gaze (без SCPT)",
    "HDU_CS / EVE_SCPT": "HDU_CS / EVE_SCPT (EyeNet + SCPT)",
    "ST-Gaze + SCPT": "ST-Gaze + SCPT (Personnic & Bâce)",
    "EyeTAG": "EyeTAG (Kinematic Prior + CCAF)",
    "DGAGaze": "DGAGaze (ResNet-18 + GATA)",
    "STAGE": "STAGE (SAM Attention + Gaussian Proc)",
}


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_video_input_label(window_length: int) -> str:
    """Format Russian frame-count string as 'видео (n кадр/кадра/кадров)'."""
    n = int(window_length)
    mod100 = n % 100
    mod10 = n % 10
    if 11 <= mod100 <= 14:
        unit = "кадров"
    elif mod10 == 1:
        unit = "кадр"
    elif mod10 in (2, 3, 4):
        unit = "кадра"
    else:
        unit = "кадров"
    return f"видео ({n} {unit})"


def resolve_sheet_row_spec(config: dict[str, object]) -> dict[str, str]:
    """Map any training_config.json model/tier/backbone/cross-view setup to its Google Sheet row."""
    model = str(config.get("model", "")).strip()
    tier = int(config.get("tier", -1))
    backbone = str(config.get("selected_backbone") or "").strip()
    window_length = int(config.get("window_length", 32))
    if model not in TIER2_SHEET_NAMES or tier not in (0, 1, 2):
        raise ValueError(f"Unsupported model/tier for Google Sheets mapping: model={model!r}, tier={tier!r}")

    if tier == 2:
        name = TIER2_SHEET_NAMES[model]
    elif tier == 1:
        if not backbone:
            raise ValueError("Tier 1 configuration must specify selected_backbone")
        backbone_label = f"YOLO{backbone[4:]}" if backbone.lower().startswith("yolo") else backbone
        name = f"{model} (Tier 1, {backbone_label} + adapter)"
    else:
        name = f"{model} (Tier 0, scratch)"

    cv_placement = str(config.get("cross_view_placement") or "none").strip()
    if cv_placement and cv_placement != "none":
        cv_fusion = str(config.get("cross_view_fusion_type") or "mlp").strip()
        cv_dim = int(config.get("cross_view_adapter_dim", 64))
        name = f"{name} [CV-{cv_fusion} {cv_placement} d={cv_dim}]"

    return {"model_name": name, "input": format_video_input_label(window_length)}


def write_evaluation_manifest(
    run_dir: str | Path,
    processed_window_indices: list[int],
    total_windows: int,
    *,
    overwrite: bool = False,
) -> Path:
    """Write evaluation_complete.json only after full sequential test coverage and SHA-256 checks."""
    run_dir = Path(run_dir)
    ids = [int(index) for index in processed_window_indices]
    total_windows = int(total_windows)
    if total_windows < 1 or sorted(ids) != list(range(total_windows)):
        raise ValueError("processed_window_indices do not form the complete exact range 0..total_windows-1")

    scope_path = run_dir / "evaluation_scope.json"
    synth_summary_path = run_dir / "test_summary_unique_central_context.csv"
    synth_predictions_path = run_dir / "test_synthetic_own_video_unique_central_context.csv"
    compiled_summary_path = run_dir / "test_summary_compiled_balanced.csv"
    compiled_predictions_path = run_dir / "test_compiled_balanced.csv"
    counts_path = run_dir / "test_prediction_counts.json"
    checkpoint_path = run_dir / "latest_resume.pt"
    train_metrics_path = run_dir / "train_metrics.csv"
    config_path = run_dir / "training_config.json"

    is_multisource = compiled_summary_path.is_file() and compiled_predictions_path.is_file()
    required = [
        scope_path, counts_path, checkpoint_path, train_metrics_path, config_path,
        *(
            (compiled_summary_path, compiled_predictions_path)
            if is_multisource
            else (synth_summary_path, synth_predictions_path)
        ),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required evaluation outputs: {missing}")

    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    primary_video_source = str(scope.get("primary_video_source") or "SYNTHETIC_OWN_VIDEO")
    if scope.get("test_window_count_by_source", {}).get(primary_video_source) != total_windows:
        raise ValueError("evaluation_scope.json does not match evaluated video test windows")

    if synth_predictions_path.is_file() and synth_summary_path.is_file():
        synth_df = pd.read_csv(synth_summary_path)
        synth_sel = synth_df[synth_df["source"].eq(SYNTHETIC_VIDEO_SOURCE)]
        if len(synth_sel) != 1:
            raise ValueError("test_summary_unique_central_context.csv must have exactly one SYNTHETIC_OWN_VIDEO row")
        synth_row = synth_sel.iloc[0]
        raw_synth_count = int(json.loads(counts_path.read_text(encoding="utf-8"))["SYNTHETIC_OWN_VIDEO"])
        unique_df = pd.read_csv(synth_predictions_path)
        if (
            int(synth_row["prediction_rows_valid"]) != len(unique_df)
            or int(synth_row["unique_frame_stream_rows"]) != len(unique_df)
            or int(synth_row["input_prediction_rows"]) != raw_synth_count
        ):
            raise ValueError("Deduplicated prediction counts do not match evaluation summary")
        if unique_df.duplicated(["recording", "frame_left", "frame_right", "stream"]).any():
            raise ValueError("Unique predictions CSV contains duplicate recording/frame/stream keys")

    checkpoint_early_stopped = False
    ckpt_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_progress = ckpt_payload.get("progress", {})
    if ckpt_progress.get("early_stopped"):
        checkpoint_early_stopped = True

    if is_multisource:
        cfg_sources = set((cfg.get("source_mix") or {}).keys())
        expected_sources = cfg_sources if cfg_sources else set(COMPILED_TEST_SOURCES)
        if not expected_sources.issubset(set(COMPILED_TEST_SOURCES)) or len(expected_sources) < 2:
            raise ValueError(f"Unsupported active source set in training_config.json: {sorted(expected_sources)}")
        if set(scope.get("test_datasets", [])) != expected_sources:
            raise ValueError(f"evaluation_scope.json test_datasets must match active sources {sorted(expected_sources)}")
        compiled_df = pd.read_csv(compiled_predictions_path)
        if "source" not in compiled_df.columns:
            raise ValueError("test_compiled_balanced.csv must include a 'source' column")
        src_counts = compiled_df["source"].value_counts()
        if set(src_counts.index) != expected_sources or src_counts.nunique() != 1 or int(src_counts.iloc[0]) < 1:
            raise ValueError(f"test_compiled_balanced.csv must contain equal non-zero slices per source; got {src_counts.to_dict()}")
        summary_df = pd.read_csv(compiled_summary_path)
        selected = summary_df[summary_df["source"].eq(COMPILED_TEST_SOURCE)]
        if len(selected) != 1 or int(selected.iloc[0]["prediction_rows_valid"]) != len(compiled_df):
            raise ValueError("test_summary_compiled_balanced.csv does not match test_compiled_balanced.csv")
        payload = {
            "version": 2,
            "dataset": "COMPILED_MULTISOURCE",
            "test_sources": sorted(expected_sources),
            "piece_rows_per_source": int(src_counts.iloc[0]),
            "windows_expected": total_windows,
            "windows_processed": len(ids),
            "window_indices_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "early_stopped": checkpoint_early_stopped,
            "completed_steps": int(ckpt_progress.get("global_step", 0)) if ckpt_progress else None,
            "best_step": ckpt_progress.get("best_step"),
            "summary_sha256": file_sha256(compiled_summary_path),
            "predictions_sha256": file_sha256(compiled_predictions_path),
            "counts_sha256": file_sha256(counts_path),
            "scope_sha256": file_sha256(scope_path),
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "training_config_sha256": file_sha256(config_path),
            "train_metrics_sha256": file_sha256(train_metrics_path),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
    else:
        if scope.get("test_uses_video_only") is not True:
            raise ValueError("evaluation_scope.json does not match evaluated video test windows")
        payload = {
            "version": 1,
            "dataset": "SYNTHETIC_OWN_VIDEO",
            "windows_expected": total_windows,
            "windows_processed": len(ids),
            "window_indices_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "early_stopped": checkpoint_early_stopped,
            "completed_steps": int(ckpt_progress.get("global_step", 0)) if ckpt_progress else None,
            "best_step": ckpt_progress.get("best_step"),
            "summary_sha256": file_sha256(synth_summary_path),
            "predictions_sha256": file_sha256(synth_predictions_path),
            "counts_sha256": file_sha256(counts_path),
            "scope_sha256": file_sha256(scope_path),
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "training_config_sha256": file_sha256(config_path),
            "train_metrics_sha256": file_sha256(train_metrics_path),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    manifest_path = run_dir / "evaluation_complete.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest_path}")
    mode = "w" if overwrite else "x"
    with manifest_path.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return manifest_path


def prepare_metrics(
    run_dir: str | Path,
    model_name: str | None = None,
) -> tuple[dict[str, float], dict[str, object], dict[str, str]]:
    """Verify training completion, pitch conventions, SHA-256 hashes, and recomputed CSV metrics."""
    run_dir = Path(run_dir)
    config_path = run_dir / "training_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("photo_pitch_signs") != EXPECTED_PHOTO_PITCH_SIGNS:
        raise ValueError("photo_pitch_signs in training_config.json do not match verified conventions")
    if "photo_yaw_signs" in config:
        yaw_signs = config.get("photo_yaw_signs") or {}
        if not all(yaw_signs.get(k) == v for k, v in EXPECTED_PHOTO_YAW_SIGNS.items()):
            raise ValueError("photo_yaw_signs in training_config.json do not match verified conventions")
        if "SYNTHETIC_OWN_STILL" in yaw_signs and yaw_signs["SYNTHETIC_OWN_STILL"] != -1.0:
            raise ValueError("photo_yaw_signs in training_config.json do not match verified conventions")

    manifest_path = run_dir / "evaluation_complete.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing evaluation manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest.get("version")
    if version == 1:
        expected_dataset = "SYNTHETIC_OWN_VIDEO"
        expected_source = SYNTHETIC_VIDEO_SOURCE
        tracked = {
            "summary_sha256": "test_summary_unique_central_context.csv",
            "predictions_sha256": "test_synthetic_own_video_unique_central_context.csv",
            "counts_sha256": "test_prediction_counts.json",
            "scope_sha256": "evaluation_scope.json",
            "checkpoint_sha256": "latest_resume.pt",
            "training_config_sha256": "training_config.json",
            "train_metrics_sha256": "train_metrics.csv",
        }
    elif version == 2:
        expected_dataset = "COMPILED_MULTISOURCE"
        expected_source = COMPILED_TEST_SOURCE
        tracked = {
            "summary_sha256": "test_summary_compiled_balanced.csv",
            "predictions_sha256": "test_compiled_balanced.csv",
            "counts_sha256": "test_prediction_counts.json",
            "scope_sha256": "evaluation_scope.json",
            "checkpoint_sha256": "latest_resume.pt",
            "training_config_sha256": "training_config.json",
            "train_metrics_sha256": "train_metrics.csv",
        }
    else:
        raise ValueError(f"Incomplete or unsupported evaluation_complete.json version: {version!r}")

    if (
        manifest.get("dataset") != expected_dataset
        or manifest.get("windows_processed") != manifest.get("windows_expected")
    ):
        raise ValueError("Incomplete or unsupported evaluation_complete.json manifest")

    for key, filename in tracked.items():
        if manifest.get(key) != file_sha256(run_dir / filename):
            raise ValueError(f"SHA-256 mismatch for {filename}")

    if version == 2:
        cfg_sources = set((config.get("source_mix") or {}).keys())
        expected_sources = cfg_sources if cfg_sources else set(COMPILED_TEST_SOURCES)
        if not expected_sources.issubset(set(COMPILED_TEST_SOURCES)) or len(expected_sources) < 2:
            raise ValueError(f"Unsupported active source set in training_config.json: {sorted(expected_sources)}")
        if set(manifest.get("test_sources", [])) != expected_sources:
            raise ValueError(f"evaluation_complete.json does not cover active test sources {sorted(expected_sources)}")
        compiled_df = pd.read_csv(run_dir / tracked["predictions_sha256"])
        counts = compiled_df["source"].value_counts()
        if set(counts.index) != expected_sources or counts.nunique() != 1:
            raise ValueError("test_compiled_balanced.csv does not contain equal slices per source")

    checkpoint = torch.load(run_dir / "latest_resume.pt", map_location="cpu", weights_only=False)
    max_expected_steps = int(config["train_steps_per_epoch"]) * int(config["epochs"])
    progress = checkpoint.get("progress", {})
    if progress.get("early_stopped"):
        completed_steps = int(progress.get("global_step", -1))
        min_steps = int(config.get("early_stopping_min_steps", 0))
        if not (0 < completed_steps <= max_expected_steps) or completed_steps < min_steps:
            raise ValueError("Early-stopped checkpoint global_step is invalid or below early_stopping_min_steps")
        expected_steps = completed_steps
    else:
        expected_steps = max_expected_steps
        if (
            int(progress.get("global_step", -1)) != expected_steps
            or int(progress.get("epoch", -1)) != int(config["epochs"])
        ):
            raise ValueError("Checkpoint training progress does not match completed epochs and steps")
    checkpoint_metadata = json.loads(json.dumps(checkpoint.get("metadata"), ensure_ascii=False))
    if checkpoint_metadata != config:
        raise ValueError("Checkpoint metadata differs from training_config.json")

    with (run_dir / "train_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        train_rows = list(csv.DictReader(handle))
    if len(train_rows) != expected_steps:
        raise ValueError("train_metrics.csv row count does not match completed optimizer steps")

    summary_df = pd.read_csv(run_dir / tracked["summary_sha256"])
    selected = summary_df[summary_df["source"].eq(expected_source)]
    if len(selected) != 1:
        raise ValueError(f"{tracked['summary_sha256']} must contain one {expected_source} row")
    row = selected.iloc[0]
    recomputed = summarize_prediction_csv(run_dir / tracked["predictions_sha256"], source=expected_source)
    metric_columns = {
        "mean": "mean_angular_error_deg",
        "median": "median_angular_error_deg",
        "r2": "r2_gaze_vector_mean",
    }
    values: dict[str, float] = {}
    for key, column in metric_columns.items():
        recorded = float(row[column])
        actual = float(recomputed[column])
        if not math.isfinite(recorded) or not math.isfinite(actual) or abs(recorded - actual) > 1e-6:
            raise ValueError(f"Summary metric {column} disagrees with recomputed prediction CSV")
        values[key] = actual

    spec = resolve_sheet_row_spec(config)
    if model_name is not None and model_name != spec["model_name"]:
        raise ValueError(f"Explicit model_name {model_name!r} disagrees with config target {spec['model_name']!r}")
    return values, manifest, spec


def col_letter(index: int) -> str:
    """Convert 0-based column index to A1 column letter."""
    if index < 0:
        raise ValueError("column index must be non-negative")
    n = index + 1
    out = ""
    while n:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def read_public_sheet(sheet_id: str = SHEET_ID, gid: int = SHEET_GID) -> list[list[str]]:
    """Fetch public CSV export of the Google Sheet without proxy interference."""
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}&cache_bust={time.time_ns()}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with build_opener(ProxyHandler({})).open(req, timeout=30) as resp:
        body = resp.read().decode("utf-8-sig")
    return list(csv.reader(io.StringIO(body)))


def find_header_columns(rows: list[list[str]]) -> dict[str, int]:
    """Locate required column indices from the sheet header row."""
    if not rows:
        raise ValueError("Google Sheet is empty")
    header = rows[0]
    for column_title in HEADERS.values():
        if header.count(column_title) != 1:
            raise ValueError(f"Column is missing or duplicated in Google Sheet: {column_title!r}")
    return {key: header.index(column_title) for key, column_title in HEADERS.items()}


def find_model_row(rows: list[list[str]], model_name: str) -> tuple[int | None, dict[str, int]]:
    """Find 1-based sheet row number for model_name, or None if not present yet."""
    cols = find_header_columns(rows)
    model_col = cols["model"]
    found = [
        idx for idx, row in enumerate(rows[1:], start=2)
        if len(row) > model_col and row[model_col].strip() == model_name
    ]
    if len(found) > 1:
        raise ValueError(f"Expected at most one row for {model_name!r}, found {len(found)}")
    return (found[0] if found else None), cols


def _sheets_service(credentials_env: str = CREDENTIALS_ENV):
    from google.auth import load_credentials_from_file
    from googleapiclient.discovery import build

    cred_path = os.environ.get(credentials_env)
    if not cred_path:
        raise RuntimeError(f"Environment variable {credentials_env} is not set")
    path = Path(cred_path)
    if path.resolve().drive.upper() != "D:" or not path.is_file():
        raise RuntimeError(f"Credentials file must exist on D: drive: {path}")
    credentials, _ = load_credentials_from_file(str(path), scopes=SCOPES)
    return build("sheets", "v4", credentials=credentials, cache_discovery=False)


def _read_speed_metrics(run_dir: Path) -> dict[str, float]:
    speed_path = run_dir / "model_forward_speed.csv"
    if not speed_path.is_file():
        return {}
    df = pd.read_csv(speed_path)
    if df.empty:
        return {}
    row = df.iloc[0]
    out: dict[str, float] = {}
    if "mean_ms_per_32_frame_window" in row and math.isfinite(float(row["mean_ms_per_32_frame_window"])):
        out["gpu_ms"] = float(row["mean_ms_per_32_frame_window"])
    if "windows_per_second" in row and math.isfinite(float(row["windows_per_second"])):
        out["fps"] = float(row["windows_per_second"])
    if "peak_gpu_memory_bytes" in row and float(row["peak_gpu_memory_bytes"]) > 0:
        out["vram_mb"] = float(row["peak_gpu_memory_bytes"]) / (1024.0 * 1024.0)
    return out


def _format_cell_display(key: str, value: float) -> str:
    if key in ("mean", "median"):
        return f"{value:.2f}°"
    if key == "r2":
        return f"{value:.3f}"
    return f"{value:.2f}"


def _parse_numeric_cell(text: str) -> float:
    return float(str(text).strip().rstrip("°").replace(",", "."))


def should_update_best_row(
    existing_mean_text: str,
    new_mean_deg: float,
    *,
    force: bool = False,
) -> bool:
    """Return True only when BEST row is empty/non-numeric or new_mean_deg strictly improves it."""
    if force:
        return True
    cleaned = str(existing_mean_text or "").strip()
    if not cleaned or cleaned in ("—", "-", "N/A"):
        return True
    try:
        current = _parse_numeric_cell(cleaned)
    except ValueError:
        return True
    if not math.isfinite(current):
        return True
    return float(new_mean_deg) < current - 1e-9


def _parse_train_log_telemetry(run_dir: Path) -> dict[str, object]:
    """Extract duration, peak RAM/VRAM, parameter counts, and EVE cap strictly from run logs."""
    log_dir = run_dir / "logs"
    log_files = sorted(log_dir.glob("*.log")) if log_dir.is_dir() else []
    if not log_files:
        log_files = sorted(run_dir.glob("*.log"))
    out: dict[str, object] = {}
    if not log_files:
        return out

    timestamps: list[datetime] = []
    peak_ram = 0
    peak_vram_alloc = 0
    peak_vram_res = 0
    total_params: int | None = None
    trainable_params: int | None = None
    eve_cap: str | None = None

    ts_re = re.compile(r"\[(\d{4}:\d{2}:\d{2}:\d{2}:\d{2}:\d{2})\]")
    ram_re = re.compile(r"\[ram=(\d+)\s+bytes\]")
    va_re = re.compile(r"\[vram_peak_allocated=(\d+)\s+bytes\]")
    vr_re = re.compile(r"\[vram_peak_reserved=(\d+)\s+bytes\]")
    param_re = re.compile(r"total_params=(\d+)\s+trainable_params=(\d+)")
    cap_re = re.compile(r"subject_balanced_video_cap\s+source=EVE\s+full=(\d+)\s+capped=(\d+)")

    for lf in log_files:
        for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
            m_ts = ts_re.search(line)
            if m_ts:
                try:
                    timestamps.append(datetime.strptime(m_ts.group(1), "%Y:%m:%d:%H:%M:%S"))
                except ValueError:
                    pass
            m_ram = ram_re.search(line)
            if m_ram:
                peak_ram = max(peak_ram, int(m_ram.group(1)))
            m_va = va_re.search(line)
            if m_va:
                peak_vram_alloc = max(peak_vram_alloc, int(m_va.group(1)))
            m_vr = vr_re.search(line)
            if m_vr:
                peak_vram_res = max(peak_vram_res, int(m_vr.group(1)))
            m_p = param_re.search(line)
            if m_p:
                total_params = int(m_p.group(1))
                trainable_params = int(m_p.group(2))
            m_c = cap_re.search(line)
            if m_c:
                eve_cap = f"{m_c.group(2)}/{m_c.group(1)}"

    # Sum only contiguous active intervals (gap <= 20 min) so later --eval-only runs do not inflate training duration
    if len(timestamps) >= 2:
        timestamps.sort()
        active_sec = 0.0
        for prev_ts, cur_ts in zip(timestamps, timestamps[1:]):
            dt_sec = (cur_ts - prev_ts).total_seconds()
            if 0.0 <= dt_sec <= 1200.0:
                active_sec += dt_sec
        out["duration_min"] = active_sec / 60.0
    if peak_ram > 0:
        out["peak_ram_mb"] = peak_ram / (1024.0 * 1024.0)
    if peak_vram_alloc > 0:
        out["peak_vram_alloc_mb"] = peak_vram_alloc / (1024.0 * 1024.0)
    if peak_vram_res > 0:
        out["peak_vram_reserved_mb"] = peak_vram_res / (1024.0 * 1024.0)
    if total_params is not None:
        out["total_params"] = total_params
    if trainable_params is not None:
        out["trainable_params"] = trainable_params
    if eve_cap is not None:
        out["eve_cap"] = eve_cap
    return out


def _fmt_deg(val: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.2f}°"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.{digits}f}"


def _format_param_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def extract_run_log_record(
    run_dir: str | Path,
    *,
    best_updated: bool | None = None,
    experiment_note: str | None = None,
    next_step_note: str | None = None,
) -> dict[str, str]:
    """Build a complete LOG-tab dictionary strictly from verified CSV/JSON/log artifacts on disk."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    manifest_path = run_dir / "evaluation_complete.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    spec = resolve_sheet_row_spec(config)
    speed = _read_speed_metrics(run_dir)
    log_tel = _parse_train_log_telemetry(run_dir)

    created_raw = str(manifest.get("created_at") or "").strip()
    if created_raw:
        created_fmt = created_raw.replace("T", " ")[:19]
    else:
        created_fmt = datetime.fromtimestamp((run_dir / "training_config.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    tier = int(config.get("tier", -1))
    backbone = str(config.get("selected_backbone") or "—")
    adapter_parts: list[str] = []
    if config.get("adapter_mode"):
        adapter_parts.append(f"adapter={config['adapter_mode']}")
    if tier == 2 and config.get("lora_rank"):
        adapter_parts.append(f"LoRA r={config['lora_rank']}")
    cv_place = str(config.get("cross_view_placement") or "none")
    if cv_place != "none":
        adapter_parts.append(
            f"CV-{config.get('cross_view_fusion_type', 'mlp')} {cv_place} d={config.get('cross_view_adapter_dim', 64)}"
        )
    else:
        adapter_parts.append("без CV")

    sources_list = sorted((config.get("source_mix") or {}).keys())
    src_short = {"EVE": "EVE", "MPIIFACEGAZE": "MPII", "COLUMBIAGAZE": "COL", "SYNTHETIC_OWN_VIDEO": "SYNTH"}
    sources_str = "+".join(src_short.get(s, s) for s in sources_list) if sources_list else "—"

    max_steps = int(config.get("train_steps_per_epoch", 0)) * int(config.get("epochs", 1))
    stop_step = manifest.get("completed_steps")
    best_step = manifest.get("best_step")
    early_stopped = manifest.get("early_stopped")

    best_val_macro: float | None = None
    best_val_eve: float | None = None
    es_path = run_dir / "early_stopping_history.csv"
    if es_path.is_file():
        es_df = pd.read_csv(es_path)
        if not es_df.empty and "macro_val_mean_deg" in es_df.columns:
            idx_min = int(es_df["macro_val_mean_deg"].idxmin())
            best_row = es_df.iloc[idx_min]
            best_val_macro = float(best_row["macro_val_mean_deg"])
            if "global_step" in es_df.columns and best_step is None:
                best_step = int(best_row["global_step"])
            if "val_eve_deg" in es_df.columns and pd.notna(best_row["val_eve_deg"]):
                best_val_eve = float(best_row["val_eve_deg"])

    steps_str = f"{best_step if best_step is not None else '—'} / {stop_step if stop_step is not None else '—'} / {max_steps}"
    if early_stopped is True:
        steps_str += " (ES)"
    elif early_stopped is False:
        steps_str += " (max)"

    # Per-dataset and compiled metrics from CSVs only
    compiled_mean = compiled_med = compiled_p95 = compiled_r2 = None
    per_src_mean: dict[str, float] = {}
    eve_med: float | None = None

    compiled_sum_path = run_dir / "test_summary_compiled_balanced.csv"
    if compiled_sum_path.is_file():
        cdf = pd.read_csv(compiled_sum_path)
        sel = cdf[cdf["source"].eq(COMPILED_TEST_SOURCE)]
        if len(sel) == 1:
            r0 = sel.iloc[0]
            compiled_mean = float(r0["mean_angular_error_deg"])
            compiled_med = float(r0["median_angular_error_deg"])
            if "p95_angular_error_deg" in r0 and pd.notna(r0["p95_angular_error_deg"]):
                compiled_p95 = float(r0["p95_angular_error_deg"])
            compiled_r2 = float(r0["r2_gaze_vector_mean"])

    test_sum_path = run_dir / "test_summary.csv"
    if test_sum_path.is_file():
        tdf = pd.read_csv(test_sum_path)
        for _, trow in tdf.iterrows():
            src_name = str(trow.get("source", ""))
            if src_name.startswith("test:"):
                clean_src = src_name.split(":", 1)[1]
                per_src_mean[clean_src] = float(trow["mean_angular_error_deg"])
                if clean_src == "EVE":
                    eve_med = float(trow["median_angular_error_deg"])

    # Fallback: derive per-source means directly from test_compiled_balanced.csv if test_summary.csv is absent
    compiled_pred_path = run_dir / "test_compiled_balanced.csv"
    if not per_src_mean and compiled_pred_path.is_file():
        pdf = pd.read_csv(compiled_pred_path)
        if "source" in pdf.columns and "error_deg" in pdf.columns:
            for src_val, grp in pdf.groupby("source"):
                per_src_mean[str(src_val)] = float(grp["error_deg"].mean())
                if str(src_val) == "EVE":
                    eve_med = float(grp["error_deg"].median())

    if "peak_ram_mb" in log_tel or "peak_vram_alloc_mb" in log_tel:
        ram_s = f"{log_tel['peak_ram_mb']:.0f}" if "peak_ram_mb" in log_tel else "—"
        vram_a = f"{log_tel['peak_vram_alloc_mb']:.0f}" if "peak_vram_alloc_mb" in log_tel else "—"
        vram_r = f" (res {log_tel['peak_vram_reserved_mb']:.0f})" if "peak_vram_reserved_mb" in log_tel else ""
        res_str = f"RAM {ram_s} / VRAM {vram_a}{vram_r}"
    else:
        res_str = "—"

    if "trainable_params" in log_tel and "total_params" in log_tel:
        tr_p = int(log_tel["trainable_params"])
        tot_p = int(log_tel["total_params"])
        pct = 100.0 * tr_p / max(1, tot_p)
        params_str = f"{_format_param_count(tr_p)} / {_format_param_count(tot_p)} ({pct:.2f}%)"
    else:
        params_str = "—"

    hp_parts = [
        f"lr={config.get('learning_rate', '—')}",
        f"bs={config.get('effective_batch_size', '—')}",
        f"T={config.get('window_length', '—')}",
        f"es_pat={config.get('early_stopping_patience', '—')}",
    ]
    if "eve_cap" in log_tel:
        hp_parts.append(f"eve_win={log_tel['eve_cap']}")
    mix_temp = float(config.get("mix_temperature") or 0.0)
    if mix_temp > 0.0:
        hp_parts.append(f"mix_T={mix_temp:g}")
    if config.get("perspective_normalization"):
        hp_parts.append("W=v2")
    hp_str = ", ".join(hp_parts)

    # Factual narrative note derived from config & measured metrics unless caller passed custom notes
    if experiment_note is None:
        parts = [f"Прогон {spec['model_name']} на смеси {sources_str}."]
        if "SYNTHETIC_OWN_VIDEO" in (config.get("excluded_sources") or []):
            parts.append("Без SYNTHETIC_OWN_VIDEO (исключён из-за бага рендера UE5) + геометрия W v2_rigid_contour_foreshort.")
        elif "SYNTHETIC_OWN_VIDEO" in sources_list:
            parts.append("Старая смесь с багованным SYNTHETIC_OWN_VIDEO (до исключения/фикса UE5).")
        if early_stopped is True:
            parts.append(f"Сошёлся по Early Stopping (best@{best_step}, stop@{stop_step}).")
        elif early_stopped is False:
            parts.append(f"Дошёл до потолка {stop_step} шагов без срабатывания Early Stopping.")
        experiment_note = " ".join(parts)

    if next_step_note is None:
        hints: list[str] = []
        eve_test = per_src_mean.get("EVE")
        if early_stopped is False:
            hints.append("Продолжить обучение с чекпоинта до Early Stopping (модель ещё улучшалась).")
        if best_val_eve is not None and eve_test is not None and (eve_test - best_val_eve) > 2.5:
            hints.append(
                f"Заметен перекос EVE val={best_val_eve:.2f}° vs test={eve_test:.2f}°: расширить лимит train-окон EVE (с 2340 до 8000–12000)."
            )
        if cv_place == "none" and tier == 2:
            hints.append("Сравнить с CrossViewFusionAdapter (after_gru d=64/128) и схемами смешивания T=2 / Group DRO.")
        if not hints:
            hints.append("Зафиксирован эталон; далее проверить схемы смешивания T=2 / Curriculum / Group DRO и перерендеренный SYNTH.")
        next_step_note = " ".join(hints)

    full_note = f"{experiment_note} | Далее: {next_step_note}".replace("\t", " ").replace("\n", " ")

    best_flag = "—" if best_updated is None else ("да" if best_updated else "нет (хуже лучшего)")

    return {
        "Дата / Время": created_fmt,
        "Run ID": run_dir.name,
        "Модель / Архитектура": spec["model_name"],
        "Tier": f"Tier {tier}",
        "Backbone": backbone,
        "Адаптеры / CrossView": "; ".join(adapter_parts),
        "Вход": spec["input"],
        "Источники": sources_str,
        "Шаги (Best / Stop / Max)": steps_str,
        "Время обучения (мин)": _fmt_num(log_tel.get("duration_min"), 1),
        "COMPILED Mean (°)": _fmt_deg(compiled_mean),
        "COMPILED Median (°)": _fmt_deg(compiled_med),
        "COMPILED P95 (°)": _fmt_deg(compiled_p95),
        "COMPILED R²": _fmt_num(compiled_r2, 3),
        "EVE Mean (°)": _fmt_deg(per_src_mean.get("EVE")),
        "EVE Median (°)": _fmt_deg(eve_med),
        "MPII Mean (°)": _fmt_deg(per_src_mean.get("MPIIFACEGAZE")),
        "Columbia Mean (°)": _fmt_deg(per_src_mean.get("COLUMBIAGAZE")),
        "Synth Mean (°)": _fmt_deg(per_src_mean.get("SYNTHETIC_OWN_VIDEO")),
        "Best Val Macro (°)": _fmt_deg(best_val_macro),
        "Best Val EVE (°)": _fmt_deg(best_val_eve),
        "GPU Инф. (мс)": _fmt_num(speed.get("gpu_ms"), 2),
        "FPS (окон/с)": _fmt_num(speed.get("fps"), 1),
        "VRAM Инф. (МБ)": _fmt_num(speed.get("vram_mb"), 1),
        "Train RAM / VRAM пик (МБ)": res_str,
        "Параметры (Train / Total)": params_str,
        "Гиперпараметры": hp_str,
        "Обновил BEST?": best_flag,
        "Описание эксперимента, что изменилось и куда двигаться": full_note,
    }


def build_log_row_values(record: dict[str, str]) -> list[str]:
    """Order a LOG record dictionary into the exact LOG_HEADERS column sequence."""
    return [str(record.get(col, "—")).replace("\t", " ").replace("\r", " ").replace("\n", " ") for col in LOG_HEADERS]


def append_log_rows_via_browser(
    rows_to_append: list[list[str]],
    *,
    sheet_id: str = SHEET_ID,
    log_gid: int = LOG_SHEET_GID,
) -> dict[str, object]:
    """Append chronological rows to the LOG tab via headless Chrome TSV paste with read-back check."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    existing = read_public_sheet(sheet_id, log_gid)
    has_header = bool(existing and any(c.strip() for c in existing[0]))
    existing_run_ids: set[str] = set()
    if has_header:
        run_id_col = existing[0].index("Run ID") if "Run ID" in existing[0] else 1
        for r in existing[1:]:
            if len(r) > run_id_col and r[run_id_col].strip():
                existing_run_ids.add(r[run_id_col].strip())

    # Deduplicate by Run ID (column 1) and keep chronological order by column 0
    fresh_rows = [r for r in rows_to_append if len(r) > 1 and r[1].strip() not in existing_run_ids]
    fresh_rows.sort(key=lambda r: r[0])
    if not fresh_rows and has_header:
        return {"action": "skip_duplicate", "appended": 0, "log_gid": log_gid}

    payload_rows = ([list(LOG_HEADERS)] + fresh_rows) if not has_header else fresh_rows
    start_row = 1 if not has_header else (len([r for r in existing if any(c.strip() for c in r)]) + 1)
    tsv_text = "\n".join("\t".join(str(cell) for cell in row) for row in payload_rows)

    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/edit?gid={log_gid}#gid={log_gid}"
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-proxy-server")
    opts.add_experimental_option(
        "prefs",
        {"profile.content_settings.exceptions.clipboard": {"[*.]google.com,*": {"setting": 1}}},
    )
    driver = webdriver.Chrome(options=opts)
    try:
        driver.execute_cdp_cmd(
            "Browser.grantPermissions",
            {"permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"], "origin": "https://docs.google.com"},
        )
        driver.get(url)
        time.sleep(8)

        name_box = driver.find_element(By.ID, "t-name-box")
        name_box.click()
        name_box.clear()
        name_box.send_keys(f"A{start_row}")
        name_box.send_keys(Keys.ENTER)
        time.sleep(0.5)
        driver.execute_script("navigator.clipboard.writeText(arguments[0]);", tsv_text)
        time.sleep(0.3)
        driver.execute_cdp_cmd(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "modifiers": 2, "windowsVirtualKeyCode": 86, "key": "v", "code": "KeyV"},
        )
        driver.execute_cdp_cmd(
            "Input.dispatchKeyEvent",
            {"type": "keyUp", "modifiers": 2, "windowsVirtualKeyCode": 86, "key": "v", "code": "KeyV"},
        )
        time.sleep(6)
    finally:
        driver.quit()

    after = read_public_sheet(sheet_id, log_gid)
    if not after or after[0][:3] != list(LOG_HEADERS[:3]):
        raise RuntimeError("LOG tab read-back verification failed: header mismatch")
    after_ids = {r[1].strip() for r in after[1:] if len(r) > 1 and r[1].strip()}
    missing_ids = [r[1] for r in fresh_rows if r[1].strip() not in after_ids]
    if missing_ids:
        raise RuntimeError(f"LOG tab read-back verification missing Run IDs: {missing_ids}")
    return {
        "action": "init_and_append" if not has_header else "append",
        "start_row": start_row,
        "appended": len(fresh_rows),
        "total_log_rows": len(after) - 1,
        "log_gid": log_gid,
    }


def _publish_via_browser(
    *,
    sheet_id: str,
    sheet_gid: int,
    target_model: str,
    spec: dict[str, str],
    values: dict[str, float],
    speed_values: dict[str, float],
    update_best_only_if_improved: bool = True,
    force_best_update: bool = False,
) -> tuple[str, int, dict[str, str], int]:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    first = read_public_sheet(sheet_id, sheet_gid)
    row_num, cols = find_model_row(first, target_model)
    header = first[0]
    extra_cols = {k: header.index(title) for k, title in EXTRA_HEADERS.items() if title in header}

    if row_num is not None:
        row_list = first[row_num - 1]
        old_values = {
            k: (row_list[cols[k]] if len(row_list) > cols[k] else "")
            for k in ("mean", "median", "r2")
        }
        if update_best_only_if_improved and not should_update_best_row(
            old_values["mean"], values["mean"], force=force_best_update
        ):
            return "kept_existing_best", row_num, old_values, 0
    else:
        old_values = {k: "" for k in ("mean", "median", "r2")}

    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/edit?gid={sheet_gid}#gid={sheet_gid}"
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-proxy-server")
    opts.add_experimental_option(
        "prefs",
        {"profile.content_settings.exceptions.clipboard": {"[*.]google.com,*": {"setting": 1}}},
    )
    driver = webdriver.Chrome(options=opts)
    try:
        driver.execute_cdp_cmd(
            "Browser.grantPermissions",
            {"permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"], "origin": "https://docs.google.com"},
        )
        driver.get(url)
        time.sleep(8)

        def write_cell(cell_ref: str, text_value: str) -> None:
            name_box = driver.find_element(By.ID, "t-name-box")
            name_box.click()
            name_box.clear()
            name_box.send_keys(cell_ref)
            name_box.send_keys(Keys.ENTER)
            time.sleep(0.4)
            driver.execute_script("navigator.clipboard.writeText(arguments[0]);", text_value)
            time.sleep(0.2)
            driver.execute_cdp_cmd(
                "Input.dispatchKeyEvent",
                {"type": "keyDown", "modifiers": 2, "windowsVirtualKeyCode": 86, "key": "v", "code": "KeyV"},
            )
            driver.execute_cdp_cmd(
                "Input.dispatchKeyEvent",
                {"type": "keyUp", "modifiers": 2, "windowsVirtualKeyCode": 86, "key": "v", "code": "KeyV"},
            )
            time.sleep(0.6)

        if row_num is None:
            row_num = len(first) + 1
            action = "append"
            if "applicability" in extra_cols:
                write_cell(f"{col_letter(extra_cols['applicability'])}{row_num}", "да")
            write_cell(f"{col_letter(cols['model'])}{row_num}", target_model)
            write_cell(f"{col_letter(cols['input'])}{row_num}", spec["input"])
            cells_written = 2 + int("applicability" in extra_cols)
        else:
            action = "update"
            write_cell(f"{col_letter(cols['input'])}{row_num}", spec["input"])
            cells_written = 1

        for key in ("mean", "median", "r2"):
            write_cell(f"{col_letter(cols[key])}{row_num}", _format_cell_display(key, values[key]))
            cells_written += 1
        for key in ("gpu_ms", "vram_mb"):
            if key in speed_values and key in extra_cols:
                write_cell(f"{col_letter(extra_cols[key])}{row_num}", _format_cell_display(key, speed_values[key]))
                cells_written += 1

        time.sleep(4)
    finally:
        driver.quit()

    after = read_public_sheet(sheet_id, sheet_gid)
    verified_row, _ = find_model_row(after, target_model)
    if verified_row != row_num:
        raise RuntimeError(f"Browser Sheet verification could not find row {row_num} for {target_model!r}")
    row_data = after[verified_row - 1]
    for key in ("mean", "median", "r2"):
        tol = 5e-3 if key == "r2" else 2e-2
        actual_val = _parse_numeric_cell(row_data[cols[key]])
        if not math.isclose(actual_val, values[key], abs_tol=tol):
            raise RuntimeError(f"Browser verification mismatch on {key}: {actual_val} vs {values[key]}")
    return action, row_num, old_values, cells_written


def publish_metrics(
    run_dir: str | Path,
    model_name: str | None = None,
    *,
    sheet_id: str = SHEET_ID,
    sheet_gid: int = SHEET_GID,
    log_gid: int | None = LOG_SHEET_GID,
    credentials_env: str = CREDENTIALS_ENV,
    update_best_only_if_improved: bool = True,
    force_best_update: bool = False,
    experiment_note: str | None = None,
    next_step_note: str | None = None,
) -> dict[str, object]:
    """Verify run metrics, update BEST tab only on improvement, and log every run to LOG tab."""
    run_dir = Path(run_dir)
    values, manifest, spec = prepare_metrics(run_dir, model_name=model_name)
    speed_values = _read_speed_metrics(run_dir)
    target_model = spec["model_name"]

    cred_path = os.environ.get(credentials_env)
    if not cred_path:
        action, row_num, old_values, updated_cells = _publish_via_browser(
            sheet_id=sheet_id,
            sheet_gid=sheet_gid,
            target_model=target_model,
            spec=spec,
            values=values,
            speed_values=speed_values,
            update_best_only_if_improved=update_best_only_if_improved,
            force_best_update=force_best_update,
        )
        transport = "chrome_selenium"
    else:
        service = _sheets_service(credentials_env=credentials_env)
        api = service.spreadsheets()
        meta = api.get(spreadsheetId=sheet_id, fields="sheets(properties(sheetId,title))").execute()
        selected_sheets = [x["properties"]["title"] for x in meta["sheets"] if int(x["properties"]["sheetId"]) == sheet_gid]
        if len(selected_sheets) != 1:
            raise ValueError(f"Expected exactly one sheet tab with gid={sheet_gid}")
        title = selected_sheets[0]
        quoted = "'" + title.replace("'", "''") + "'"

        def read_rows() -> list[list[str]]:
            return api.values().get(
                spreadsheetId=sheet_id,
                range=f"{quoted}!A:ZZ",
                valueRenderOption="FORMATTED_VALUE",
            ).execute().get("values", [])

        def existing_cell(grid: list[list[str]], r_num: int, col_idx: int) -> str:
            return grid[r_num - 1][col_idx] if len(grid[r_num - 1]) > col_idx else ""

        first = read_rows()
        row_num, cols = find_model_row(first, target_model)
        second = read_rows()
        row_num2, cols2 = find_model_row(second, target_model)
        if row_num != row_num2 or cols != cols2:
            raise RuntimeError("Sheet structure changed during pre-write read check")
        header = first[0]
        extra_cols = {k: header.index(t) for k, t in EXTRA_HEADERS.items() if t in header}

        if row_num is None:
            new_row = [""] * len(header)
            if "applicability" in extra_cols:
                new_row[extra_cols["applicability"]] = "да"
            new_row[cols["model"]] = target_model
            new_row[cols["input"]] = spec["input"]
            new_row[cols["mean"]] = values["mean"]
            new_row[cols["median"]] = values["median"]
            new_row[cols["r2"]] = values["r2"]
            for key in ("gpu_ms", "vram_mb"):
                if key in speed_values and key in extra_cols:
                    new_row[extra_cols[key]] = round(speed_values[key], 2)
            append_resp = api.values().append(
                spreadsheetId=sheet_id,
                range=f"{quoted}!A1",
                valueInputOption="RAW",
                insertDataOption="INSERT_ROWS",
                body={"values": [new_row]},
            ).execute()
            after = read_rows()
            row_num, cols = find_model_row(after, target_model)
            if row_num is None:
                raise RuntimeError(f"Appended row for {target_model!r} was not found on read-back")
            old_values = {k: "" for k in ("mean", "median", "r2")}
            updated_cells = append_resp.get("updates", {}).get("updatedCells", 0)
            action = "append"
        else:
            old_values = {k: existing_cell(first, row_num, cols[k]) for k in ("mean", "median", "r2")}
            if any(existing_cell(second, row_num, cols[k]) != old_values[k] for k in old_values):
                raise RuntimeError("Target row changed concurrently during pre-write check")
            if update_best_only_if_improved and not should_update_best_row(
                old_values["mean"], values["mean"], force=force_best_update
            ):
                updated_cells = 0
                action = "kept_existing_best"
            else:
                batch_data = [
                    {"range": f"{quoted}!{col_letter(cols[k])}{row_num}", "values": [[values[k]]]}
                    for k in ("mean", "median", "r2")
                ]
                for key in ("gpu_ms", "vram_mb"):
                    if key in speed_values and key in extra_cols:
                        batch_data.append(
                            {"range": f"{quoted}!{col_letter(extra_cols[key])}{row_num}", "values": [[round(speed_values[key], 2)]]}
                        )
                update_resp = api.values().batchUpdate(
                    spreadsheetId=sheet_id,
                    body={"valueInputOption": "RAW", "data": batch_data},
                ).execute()
                updated_cells = update_resp.get("totalUpdatedCells", 0)
                action = "update"

        if action != "kept_existing_best":
            check_ranges = [f"{quoted}!{col_letter(cols[k])}{row_num}" for k in ("mean", "median", "r2")]
            check = api.values().batchGet(
                spreadsheetId=sheet_id,
                ranges=check_ranges,
                valueRenderOption="UNFORMATTED_VALUE",
            ).execute()
            actual = [float(item["values"][0][0]) for item in check["valueRanges"]]
            if any(
                not math.isclose(actual[idx], values[k], rel_tol=1e-10, abs_tol=1e-10)
                for idx, k in enumerate(("mean", "median", "r2"))
            ):
                raise RuntimeError("Read-back verification failed after Google Sheets write")
        transport = "sheets_api_v4"

    best_updated = action in ("append", "update")
    log_receipt: dict[str, object] | None = None
    if log_gid is not None and not cred_path:
        log_record = extract_run_log_record(
            run_dir,
            best_updated=best_updated,
            experiment_note=experiment_note,
            next_step_note=next_step_note,
        )
        log_receipt = append_log_rows_via_browser(
            [build_log_row_values(log_record)],
            sheet_id=sheet_id,
            log_gid=log_gid,
        )

    receipt = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "transport": transport,
        "action": action,
        "best_updated": best_updated,
        "model": target_model,
        "sheet_id": sheet_id,
        "gid": sheet_gid,
        "row": row_num,
        "old": old_values,
        "new": {**values, **speed_values},
        "summary_sha256": manifest["summary_sha256"],
        "updated_cells": updated_cells,
        "log_receipt": log_receipt,
        "verification": "passed",
    }
    receipt_dir = run_dir / "sheet_update_receipts"
    receipt_dir.mkdir(exist_ok=True)
    receipt_path = receipt_dir / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    with receipt_path.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
    return receipt
