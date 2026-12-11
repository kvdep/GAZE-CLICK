import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.google_sheets_sync import (
    EXPECTED_PHOTO_PITCH_SIGNS,
    EXPECTED_PHOTO_YAW_SIGNS,
    HEADERS,
    SYNTHETIC_VIDEO_SOURCE,
    col_letter,
    find_model_row,
    prepare_metrics,
    resolve_sheet_row_spec,
    write_evaluation_manifest,
)


def _create_verified_run(run_dir: Path, *, model="EyeNet-GRU", tier=1, backbone="yolo26s"):
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": model,
        "tier": tier,
        "selected_backbone": backbone,
        "window_length": 32,
        "train_steps_per_epoch": 2,
        "epochs": 1,
        "photo_pitch_signs": dict(EXPECTED_PHOTO_PITCH_SIGNS),
        "photo_yaw_signs": dict(EXPECTED_PHOTO_YAW_SIGNS),
    }
    (run_dir / "training_config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "evaluation_scope.json").write_text(
        json.dumps({"test_uses_video_only": True, "test_window_count_by_source": {"SYNTHETIC_OWN_VIDEO": 3}}),
        encoding="utf-8",
    )
    (run_dir / "test_prediction_counts.json").write_text(json.dumps({"SYNTHETIC_OWN_VIDEO": 4}), encoding="utf-8")
    with (run_dir / "train_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "batch", "source", "loss"])
        writer.writerow([0, 0, "EVE", 0.1])
        writer.writerow([0, 1, "SYNTHETIC_OWN_VIDEO", 0.08])

    torch.save(
        {"format_version": 1, "metadata": config, "progress": {"epoch": 1, "global_step": 2}},
        run_dir / "latest_resume.pt",
    )
    preds = pd.DataFrame([
        {
            "recording": "aoi_take01", "frame_left": 0, "frame_right": 0,
            "timestamp_left": 0.0, "timestamp_right": 0.0, "stream": 0,
            "target_pitch": 0.0, "target_yaw": 0.0,
            "prediction_pitch": 0.0, "prediction_yaw": 0.1, "error_deg": 5.72957795,
        },
        {
            "recording": "aoi_take01", "frame_left": 2, "frame_right": 2,
            "timestamp_left": 0.1, "timestamp_right": 0.1, "stream": 0,
            "target_pitch": 0.1, "target_yaw": -0.1,
            "prediction_pitch": 0.1, "prediction_yaw": 0.0, "error_deg": 5.700965,
        },
    ])
    preds_path = run_dir / "test_synthetic_own_video_unique_central_context.csv"
    preds.to_csv(preds_path, index=False, encoding="utf-8-sig")

    from gaze_pipeline.training_metrics import summarize_prediction_csv

    summary = summarize_prediction_csv(preds_path, source=SYNTHETIC_VIDEO_SOURCE)
    summary["unique_frame_stream_rows"] = len(preds)
    summary["input_prediction_rows"] = 4
    pd.DataFrame([summary]).to_csv(run_dir / "test_summary_unique_central_context.csv", index=False, encoding="utf-8-sig")


def test_resolve_sheet_row_spec_covers_all_models_and_tiers():
    assert set(EXPECTED_PHOTO_PITCH_SIGNS) == {"MPIIFACEGAZE", "COLUMBIAGAZE"}
    assert resolve_sheet_row_spec({"model": "EyeNet-GRU", "tier": 2, "window_length": 32})["model_name"] == "EyeNet-GRU (ResNet-18 + GRU)"
    assert resolve_sheet_row_spec({"model": "ST-Gaze", "tier": 2, "window_length": 32})["model_name"] == "ST-Gaze (без SCPT)"
    assert resolve_sheet_row_spec({"model": "HDU_CS / EVE_SCPT", "tier": 2, "window_length": 16})["model_name"] == "HDU_CS / EVE_SCPT (EyeNet + SCPT)"
    assert resolve_sheet_row_spec({"model": "ST-Gaze + SCPT", "tier": 2, "window_length": 16})["model_name"] == "ST-Gaze + SCPT (Personnic & Bâce)"
    assert resolve_sheet_row_spec({"model": "EyeTAG", "tier": 1, "selected_backbone": "resnet18", "window_length": 32})["model_name"] == "EyeTAG (Tier 1, resnet18 + adapter)"
    assert resolve_sheet_row_spec({"model": "DGAGaze", "tier": 0, "window_length": 8})["model_name"] == "DGAGaze (Tier 0, scratch)"
    assert resolve_sheet_row_spec({"model": "STAGE", "tier": 1, "selected_backbone": "resnet18", "window_length": 7})["input"] == "видео (7 кадров)"
    assert resolve_sheet_row_spec({"model": "EyeNet-GRU", "tier": 1, "selected_backbone": "yolo26n", "window_length": 32})["model_name"] == "EyeNet-GRU (Tier 1, YOLO26n + adapter)"
    assert resolve_sheet_row_spec({"model": "EyeNet-GRU", "tier": 1, "selected_backbone": "yolo26s", "window_length": 32})["model_name"] == "EyeNet-GRU (Tier 1, YOLO26s + adapter)"
    assert resolve_sheet_row_spec({"model": "ST-Gaze", "tier": 1, "selected_backbone": "resnet18", "window_length": 32})["model_name"] == "ST-Gaze (Tier 1, resnet18 + adapter)"
    assert resolve_sheet_row_spec({"model": "EyeNet-GRU", "tier": 0, "window_length": 32})["model_name"] == "EyeNet-GRU (Tier 0, scratch)"
    assert resolve_sheet_row_spec({
        "model": "ST-Gaze", "tier": 2, "window_length": 32,
        "cross_view_placement": "after_gru", "cross_view_adapter_dim": 64, "cross_view_fusion_type": "mlp",
    })["model_name"] == "ST-Gaze (без SCPT) [CV-mlp after_gru d=64]"


def test_manifest_and_prepare_metrics_validate_and_reject_incomplete_runs(tmp_path):
    run_dir = tmp_path / "run_ok"
    _create_verified_run(run_dir, model="EyeNet-GRU", tier=1, backbone="yolo26s")

    with pytest.raises(ValueError, match="exact range"):
        write_evaluation_manifest(run_dir, [0, 2], 3)

    manifest_path = write_evaluation_manifest(run_dir, [0, 1, 2], 3)
    assert manifest_path.is_file()

    values, manifest, spec = prepare_metrics(run_dir)
    assert spec["model_name"] == "EyeNet-GRU (Tier 1, YOLO26s + adapter)"
    assert manifest["windows_processed"] == 3
    assert abs(values["mean"] - 5.715271475) < 1e-6

    bad_config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    bad_config["photo_pitch_signs"]["COLUMBIAGAZE"] = -1.0
    (run_dir / "training_config.json").write_text(json.dumps(bad_config), encoding="utf-8")
    with pytest.raises(ValueError, match="photo_pitch_signs"):
        prepare_metrics(run_dir)

    bad_config["photo_pitch_signs"]["COLUMBIAGAZE"] = 1.0
    bad_config["photo_yaw_signs"]["SYNTHETIC_OWN_STILL"] = 1.0
    (run_dir / "training_config.json").write_text(json.dumps(bad_config), encoding="utf-8")
    with pytest.raises(ValueError, match="photo_yaw_signs"):
        prepare_metrics(run_dir)


def test_find_model_row_and_col_letter():
    assert col_letter(0) == "A"
    assert col_letter(7) == "H"
    assert col_letter(26) == "AA"
    rows = [
        list(HEADERS.values()),
        ["EyeNet-GRU (Tier 1, YOLO26n + adapter)", "видео", "17.7", "17.2", "-2.3"],
    ]
    row_num, cols = find_model_row(rows, "EyeNet-GRU (Tier 1, YOLO26n + adapter)")
    assert row_num == 2
    assert cols["mean"] == 2
    missing_row, _ = find_model_row(rows, "ST-Gaze (Tier 1, resnet18 + adapter)")
    assert missing_row is None


def test_prepare_metrics_accepts_early_stopped_and_enforces_min_steps(tmp_path):
    run_dir = tmp_path / "run_es"
    _create_verified_run(run_dir, model="ST-Gaze", tier=2)
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    config["train_steps_per_epoch"] = 10
    config["epochs"] = 1
    config["early_stopping_min_steps"] = 2
    config["backbone"] = {"feature_channels": [64, 128, 256]}
    (run_dir / "training_config.json").write_text(json.dumps(config), encoding="utf-8")

    ckpt_metadata = dict(config)
    ckpt_metadata["backbone"] = {"feature_channels": (64, 128, 256)}
    torch.save(
        {
            "format_version": 1,
            "metadata": ckpt_metadata,
            "progress": {"epoch": 0, "global_step": 2, "early_stopped": True, "best_step": 1},
        },
        run_dir / "latest_resume.pt",
    )
    manifest_path = write_evaluation_manifest(run_dir, [0, 1, 2], 3)
    values, manifest, spec = prepare_metrics(run_dir)
    assert manifest["early_stopped"] is True
    assert manifest["completed_steps"] == 2
    assert spec["model_name"] == "ST-Gaze (без SCPT)"
    assert abs(values["mean"] - 5.715271475) < 1e-6

    # Reject if global_step is below early_stopping_min_steps
    config["early_stopping_min_steps"] = 5
    (run_dir / "training_config.json").write_text(json.dumps(config), encoding="utf-8")
    torch.save(
        {
            "format_version": 1,
            "metadata": config,
            "progress": {"epoch": 0, "global_step": 2, "early_stopped": True, "best_step": 1},
        },
        run_dir / "latest_resume.pt",
    )
    manifest_path.unlink()
    write_evaluation_manifest(run_dir, [0, 1, 2], 3)
    with pytest.raises(ValueError, match="early_stopping_min_steps"):
        prepare_metrics(run_dir)


def test_v2_compiled_multisource_manifest_requires_equal_slices_from_all_four_sources(tmp_path):
    from gaze_pipeline.google_sheets_sync import COMPILED_TEST_SOURCE, COMPILED_TEST_SOURCES
    from gaze_pipeline.training_metrics import summarize_prediction_csv

    assert set(COMPILED_TEST_SOURCES) == {"EVE", "SYNTHETIC_OWN_VIDEO", "MPIIFACEGAZE", "COLUMBIAGAZE"}
    assert "SYNTHETIC_OWN_STILL" not in COMPILED_TEST_SOURCES

    run_dir = tmp_path / "run_v2"
    _create_verified_run(run_dir, model="DGAGaze", tier=1, backbone="resnet18")
    (run_dir / "evaluation_scope.json").write_text(
        json.dumps({
            "test_datasets": list(COMPILED_TEST_SOURCES),
            "test_uses_video_only": False,
            "test_window_count_by_source": {"SYNTHETIC_OWN_VIDEO": 3},
        }),
        encoding="utf-8",
    )

    rows = []
    for idx, src in enumerate(COMPILED_TEST_SOURCES):
        for sample_i in range(2):
            tp = 0.1 * (1 if sample_i == 0 else -1)
            ty = 0.05 * (idx - 2)
            rows.append({
                "recording": f"{src}_rec",
                "frame_left": sample_i,
                "frame_right": sample_i,
                "timestamp_left": 0.0,
                "timestamp_right": 0.0,
                "stream": 0,
                "source": src,
                "target_pitch": tp,
                "target_yaw": ty,
                "prediction_pitch": tp,
                "prediction_yaw": ty + 0.05 * (idx + 1),
                "error_deg": 2.86478897 * (idx + 1),
            })
    compiled_path = run_dir / "test_compiled_balanced.csv"
    pd.DataFrame(rows).to_csv(compiled_path, index=False, encoding="utf-8-sig")
    summary = summarize_prediction_csv(compiled_path, source=COMPILED_TEST_SOURCE)
    pd.DataFrame([summary]).to_csv(run_dir / "test_summary_compiled_balanced.csv", index=False, encoding="utf-8-sig")

    manifest_path = write_evaluation_manifest(run_dir, [0, 1, 2], 3, overwrite=True)
    values, manifest, spec = prepare_metrics(run_dir)
    assert manifest_path.is_file()
    assert manifest["version"] == 2
    assert manifest["dataset"] == "COMPILED_MULTISOURCE"
    assert manifest["piece_rows_per_source"] == 2
    assert spec["model_name"] == "DGAGaze (Tier 1, resnet18 + adapter)"
    assert abs(values["mean"] - summary["mean_angular_error_deg"]) < 1e-6

    # Reject if one source slice has fewer rows than another (unbalanced)
    unbalanced_df = pd.DataFrame(rows[:-1])
    unbalanced_df.to_csv(compiled_path, index=False, encoding="utf-8-sig")
    unbalanced_summary = summarize_prediction_csv(compiled_path, source=COMPILED_TEST_SOURCE)
    pd.DataFrame([unbalanced_summary]).to_csv(run_dir / "test_summary_compiled_balanced.csv", index=False, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="equal non-zero slices"):
        write_evaluation_manifest(run_dir, [0, 1, 2], 3, overwrite=True)


def test_v2_compiled_multisource_supports_three_clean_human_sources(tmp_path):
    from gaze_pipeline.google_sheets_sync import COMPILED_TEST_SOURCE
    from gaze_pipeline.training_metrics import summarize_prediction_csv

    clean_sources = ("EVE", "MPIIFACEGAZE", "COLUMBIAGAZE")
    run_dir = tmp_path / "run_v2_clean3"
    _create_verified_run(run_dir, model="EyeNet-GRU", tier=2)
    # Remove synthetic-only artifacts and set active 3-source mix in both config & checkpoint metadata
    for fname in ("test_summary_unique_central_context.csv", "test_synthetic_own_video_unique_central_context.csv"):
        (run_dir / fname).unlink(missing_ok=True)
    cfg = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    cfg["source_mix"] = {s: 1.0 / len(clean_sources) for s in clean_sources}
    (run_dir / "training_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    ckpt = torch.load(run_dir / "latest_resume.pt", map_location="cpu", weights_only=False)
    ckpt["metadata"] = cfg
    torch.save(ckpt, run_dir / "latest_resume.pt")
    (run_dir / "evaluation_scope.json").write_text(
        json.dumps({
            "test_datasets": list(clean_sources),
            "primary_video_source": "EVE",
            "test_uses_video_only": False,
            "test_window_count_by_source": {"EVE": 3},
        }),
        encoding="utf-8",
    )

    rows = []
    for idx, src in enumerate(clean_sources):
        for sample_i in range(2):
            tp = 0.1 * (1 if sample_i == 0 else -1)
            ty = 0.05 * (idx - 1)
            rows.append({
                "recording": f"{src}_rec",
                "frame_left": sample_i,
                "frame_right": sample_i,
                "timestamp_left": 0.0,
                "timestamp_right": 0.0,
                "stream": 0,
                "source": src,
                "target_pitch": tp,
                "target_yaw": ty,
                "prediction_pitch": tp,
                "prediction_yaw": ty + 0.04 * (idx + 1),
                "error_deg": 2.29183118 * (idx + 1),
            })
    compiled_path = run_dir / "test_compiled_balanced.csv"
    pd.DataFrame(rows).to_csv(compiled_path, index=False, encoding="utf-8-sig")
    summary = summarize_prediction_csv(compiled_path, source=COMPILED_TEST_SOURCE)
    pd.DataFrame([summary]).to_csv(run_dir / "test_summary_compiled_balanced.csv", index=False, encoding="utf-8-sig")

    manifest_path = write_evaluation_manifest(run_dir, [0, 1, 2], 3, overwrite=True)
    values, manifest, spec = prepare_metrics(run_dir)
    assert manifest_path.is_file()
    assert set(manifest["test_sources"]) == set(clean_sources)
    assert manifest["piece_rows_per_source"] == 2
    assert spec["model_name"] == "EyeNet-GRU (ResNet-18 + GRU)"
    assert abs(values["mean"] - summary["mean_angular_error_deg"]) < 1e-6


def test_should_update_best_row_prevents_regression_overwrites():
    from gaze_pipeline.google_sheets_sync import should_update_best_row

    assert should_update_best_row("", 6.55) is True
    assert should_update_best_row("—", 6.55) is True
    assert should_update_best_row("7.03°", 6.55) is True
    assert should_update_best_row("6.27°", 6.55) is False
    assert should_update_best_row("6.27°", 6.27) is False
    assert should_update_best_row("6.27°", 6.55, force=True) is True


def test_extract_run_log_record_reads_real_csv_and_log_telemetry(tmp_path):
    from gaze_pipeline.google_sheets_sync import (
        COMPILED_TEST_SOURCE,
        LOG_HEADERS,
        build_log_row_values,
        extract_run_log_record,
    )
    from gaze_pipeline.training_metrics import summarize_prediction_csv

    run_dir = tmp_path / "20261211_test_run"
    _create_verified_run(run_dir, model="EyeNet-GRU", tier=2, backbone="resnet18")
    cfg = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    cfg.update({
        "source_mix": {"EVE": 1 / 3, "MPIIFACEGAZE": 1 / 3, "COLUMBIAGAZE": 1 / 3},
        "excluded_sources": ["SYNTHETIC_OWN_VIDEO"],
        "learning_rate": 1e-4,
        "effective_batch_size": 32,
        "lora_rank": 32,
        "cross_view_placement": "after_gru",
        "cross_view_adapter_dim": 64,
        "cross_view_fusion_type": "mlp",
        "early_stopping_patience": 8,
        "perspective_normalization": True,
    })
    (run_dir / "training_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (run_dir / "evaluation_complete.json").write_text(json.dumps({
        "version": 2,
        "created_at": "2026-12-11T04:20:14+03:00",
        "completed_steps": 2300,
        "best_step": 1500,
        "early_stopped": True,
    }), encoding="utf-8")
    (run_dir / "early_stopping_history.csv").write_text(
        "global_step,macro_val_mean_deg,val_eve_deg,val_mpii_deg,val_columbia_deg\n"
        "0,8.33,3.89,11.63,9.47\n"
        "1500,6.71,3.52,8.40,8.21\n",
        encoding="utf-8",
    )
    (run_dir / "model_forward_speed.csv").write_text(
        "mean_ms_per_32_frame_window,windows_per_second,peak_gpu_memory_bytes\n"
        "20.29,49.28,482300416\n",
        encoding="utf-8",
    )
    rows = []
    for idx, src in enumerate(("EVE", "MPIIFACEGAZE", "COLUMBIAGAZE")):
        rows.append({
            "recording": f"{src}_r", "frame_left": 0, "frame_right": 0,
            "timestamp_left": 0.0, "timestamp_right": 0.0, "stream": 0,
            "source": src, "target_pitch": 0.1, "target_yaw": 0.0,
            "prediction_pitch": 0.1, "prediction_yaw": 0.05 * (idx + 1),
            "error_deg": 2.86478897 * (idx + 1),
        })
    compiled_csv = run_dir / "test_compiled_balanced.csv"
    pd.DataFrame(rows).to_csv(compiled_csv, index=False, encoding="utf-8-sig")
    summary = summarize_prediction_csv(compiled_csv, source=COMPILED_TEST_SOURCE)
    pd.DataFrame([summary]).to_csv(run_dir / "test_summary_compiled_balanced.csv", index=False, encoding="utf-8-sig")

    log_dir = run_dir / "logs"
    log_dir.mkdir()
    (log_dir / "train.log").write_text(
        "[2026:12:11:02:36:09] [train_multisource] [ram=1048576000 bytes] [vram_peak_allocated=2147483648 bytes] [vram_peak_reserved=3221225472 bytes] model_built total_params=11473473 trainable_params=75136\n"
        "[2026:12:11:02:51:09] [evaluate_multisource] [ram=2097152000 bytes] done\n"
        "[2026:12:12:10:00:00] [evaluate_multisource] later eval-only\n",
        encoding="utf-8",
    )

    rec = extract_run_log_record(run_dir, best_updated=True)
    ordered = build_log_row_values(rec)
    assert len(ordered) == len(LOG_HEADERS)
    assert rec["Run ID"] == "20261211_test_run"
    assert rec["Время обучения (мин)"] == "15.0"
    assert rec["Best Val Macro (°)"] == "6.71°"
    assert rec["Best Val EVE (°)"] == "3.52°"
    assert rec["GPU Инф. (мс)"] == "20.29"
    assert rec["Обновил BEST?"] == "да"
    assert "75.1K / 11.47M" in rec["Параметры (Train / Total)"]
    assert "RAM 2000 / VRAM 2048" in rec["Train RAM / VRAM пик (МБ)"]





