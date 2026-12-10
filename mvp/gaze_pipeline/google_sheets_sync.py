"""Programmatic verification and Google Sheets leaderboard publishing for evaluated runs."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd
import torch

from .training_metrics import summarize_prediction_csv

SHEET_ID = "1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo"
SHEET_GID = 0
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
}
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


def _publish_via_browser(
    *,
    sheet_id: str,
    sheet_gid: int,
    target_model: str,
    spec: dict[str, str],
    values: dict[str, float],
    speed_values: dict[str, float],
) -> tuple[str, int, dict[str, str], int]:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    first = read_public_sheet(sheet_id, sheet_gid)
    row_num, cols = find_model_row(first, target_model)
    header = first[0]
    extra_cols = {k: header.index(title) for k, title in EXTRA_HEADERS.items() if title in header}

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
            old_values = {k: "" for k in ("mean", "median", "r2")}
            if "applicability" in extra_cols:
                write_cell(f"{col_letter(extra_cols['applicability'])}{row_num}", "да")
            write_cell(f"{col_letter(cols['model'])}{row_num}", target_model)
            write_cell(f"{col_letter(cols['input'])}{row_num}", spec["input"])
            cells_written = 2 + int("applicability" in extra_cols)
        else:
            action = "update"
            row_list = first[row_num - 1]
            old_values = {
                k: (row_list[cols[k]] if len(row_list) > cols[k] else "")
                for k in ("mean", "median", "r2")
            }
            write_cell(f"{col_letter(cols['input'])}{row_num}", spec["input"])
            cells_written = 1

        for key in ("mean", "median", "r2"):
            write_cell(f"{col_letter(cols[key])}{row_num}", _format_cell_display(key, values[key]))
            cells_written += 1
        for key, val in speed_values.items():
            if key in extra_cols:
                write_cell(f"{col_letter(extra_cols[key])}{row_num}", _format_cell_display(key, val))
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
    credentials_env: str = CREDENTIALS_ENV,
) -> dict[str, object]:
    """Verify run metrics and write them programmatically via Sheets API v4 or browser fallback."""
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
            for key, val in speed_values.items():
                if key in extra_cols:
                    new_row[extra_cols[key]] = round(val, 2)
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
            batch_data = [
                {"range": f"{quoted}!{col_letter(cols[k])}{row_num}", "values": [[values[k]]]}
                for k in ("mean", "median", "r2")
            ]
            for key, val in speed_values.items():
                if key in extra_cols:
                    batch_data.append(
                        {"range": f"{quoted}!{col_letter(extra_cols[key])}{row_num}", "values": [[round(val, 2)]]}
                    )
            update_resp = api.values().batchUpdate(
                spreadsheetId=sheet_id,
                body={"valueInputOption": "RAW", "data": batch_data},
            ).execute()
            updated_cells = update_resp.get("totalUpdatedCells", 0)
            action = "update"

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

    receipt = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "transport": transport,
        "action": action,
        "model": target_model,
        "sheet_id": sheet_id,
        "gid": sheet_gid,
        "row": row_num,
        "old": old_values,
        "new": {**values, **speed_values},
        "summary_sha256": manifest["summary_sha256"],
        "updated_cells": updated_cells,
        "verification": "passed",
    }
    receipt_dir = run_dir / "sheet_update_receipts"
    receipt_dir.mkdir(exist_ok=True)
    receipt_path = receipt_dir / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    with receipt_path.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
    return receipt
