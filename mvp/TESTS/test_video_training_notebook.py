import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = PROJECT_ROOT / "mvp" / "notebooks" / "training" / "video_gaze_peft_training.ipynb"


ARCH_NOTEBOOK_PATH = PROJECT_ROOT / "mvp" / "notebooks" / "training" / "model_architectures_and_dataflow_review.ipynb"
AGNOSTIC_NOTEBOOK_PATH = PROJECT_ROOT / "mvp" / "notebooks" / "inference" / "agnostic_gaze_inference_pipeline.ipynb"
INFERENCE_EVAL_NOTEBOOK_PATH = PROJECT_ROOT / "mvp" / "notebooks" / "inference" / "model_inference_and_real_video_eval.ipynb"
TIER2_NORM_NOTEBOOK_PATH = PROJECT_ROOT / "mvp" / "notebooks" / "inference" / "tier2_normalization_review.ipynb"
EXPERIMENT_PLAN_PATH = PROJECT_ROOT / "mvp" / "docs" / "training" / "EXPERIMENT_PLAN.md"


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_review_notebooks_have_top_level_table_of_contents_and_complete_specs():
    assert TIER2_NORM_NOTEBOOK_PATH.is_file(), "tier2_normalization_review.ipynb must live in mvp/notebooks/inference/"
    assert not (PROJECT_ROOT / "mvp" / "notebooks" / "metric_scoring" / "tier2_normalization_review.ipynb").exists()

    for nb_path in (NOTEBOOK_PATH, ARCH_NOTEBOOK_PATH, AGNOSTIC_NOTEBOOK_PATH, INFERENCE_EVAL_NOTEBOOK_PATH, TIER2_NORM_NOTEBOOK_PATH):
        assert nb_path.is_file(), f"Missing review notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        first_cell = "".join(nb["cells"][0].get("source", []))
        assert "## Оглавление" in first_cell, f"{nb_path.name} cell 0 must start with ## Оглавление"
        # Guard against corrupted LaTeX escapes (e.g. non-raw \text -> <TAB>ext or \frac -> <FF>rac).
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "markdown":
                continue
            md_txt = "".join(cell.get("source", []))
            for bad in ("\t", "\x0c", "\x08"):
                assert bad not in md_txt, f"Corrupted escape char {bad!r} in {nb_path.name}[cell {idx}]"

    arch_nb = json.loads(ARCH_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    arch_source = "\n".join("".join(c.get("source", [])) for c in arch_nb["cells"])
    for model_name in ("EyeNet-GRU", "ST-Gaze", "HDU_CS / EVE_SCPT", "ST-Gaze + SCPT", "EyeTAG", "DGAGaze", "STAGE"):
        assert model_name in arch_source, f"Architecture notebook missing {model_name}"
    for bb in ("yolo26n", "yolo26s", "convnext_tiny"):
        assert bb in arch_source, f"Architecture notebook missing backbone {bb}"
    assert "register_forward_hook" in arch_source or "trace_module_hierarchy" in arch_source
    assert "render_interactive_svg_diagram" in arch_source
    assert "attach_live_subgraphs" in arch_source
    assert "build_full_module_diagram" in arch_source
    assert "get_or_render_diagram" in arch_source
    assert "EfficientNet-B3" in arch_source and "ResNet-18" in arch_source
    assert "## Глава 6." in arch_source

    ag_nb = json.loads(AGNOSTIC_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    ag_source = "\n".join("".join(c.get("source", [])) for c in ag_nb["cells"])
    assert "AgnosticGazePipeline" in ag_source
    assert "adapter_path=" in ag_source
    assert "write_h264_mp4" in ag_source
    assert "display_playable_video" in ag_source

    assert EXPERIMENT_PLAN_PATH.is_file()
    plan_text = EXPERIMENT_PLAN_PATH.read_text(encoding="utf-8")
    assert "## Оглавление" in plan_text
    for marker in ("Temperature-Scaled Sampling", "2-Stage Curriculum", "Group DRO", "replay floor"):
        assert marker in plan_text


def test_notebook_connects_all_sources_and_keeps_dataset_adapters_separate():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    required_sources = {
        "EVE",
        "SYNTHETIC_OWN_VIDEO",
        "MPIIFACEGAZE",
        "COLUMBIAGAZE",
    }
    assert all(source in code_source for source in required_sources)
    for excluded in ("GAZE360", "RTGENE", "SYNTHETIC_OWN_STILL"):
        assert excluded not in code_source, f"Excluded source {excluded} must not appear in notebook code cells"

    eve_training = (PROJECT_ROOT / "mvp" / "gaze_pipeline" / "eve_video_training.py").read_text(encoding="utf-8")
    multisource = (PROJECT_ROOT / "mvp" / "gaze_pipeline" / "multisource_video_data.py").read_text(encoding="utf-8")
    assert "def make_eve_dataset(" in eve_training
    assert "class EVESequence" in eve_training
    assert "class SyntheticOwnVideoDataset" in multisource
    assert "class PhotoGazeDataset" in multisource
    assert "def photo_gaze_angles_to_model(" in multisource
    assert "RUN_TRAINING = False" in code_source


def test_photo_sources_use_verified_pitch_conventions_and_audit_reverse_vectors():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    notebook_source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])

    assert '"COLUMBIAGAZE": {' in notebook_source
    assert '"MPIIFACEGAZE": {' in notebook_source
    assert '"pitch_sign": 1.0' in notebook_source
    assert '"yaw_sign": -1.0' in notebook_source
    assert 'pitch_sign=spec["pitch_sign"]' in notebook_source
    assert 'yaw_sign=spec["yaw_sign"]' in notebook_source
    assert '"photo_pitch_signs"' in notebook_source
    assert '"photo_yaw_signs"' in notebook_source
    assert "source_angle_convention_audit.csv" in notebook_source
    assert '"p95_reverse_vector_error_deg"].max() < 1e-3' in notebook_source
    assert "camera_K_from_exif" in notebook_source
    assert "target_3d_columns" in notebook_source


def test_notebook_has_separate_tier2_full_test_inference_section():
    notebook = json.loads(INFERENCE_EVAL_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
    ]
    section = next(
        source for source in cells
        if source.lstrip().startswith("## ") and "Инференс Tier 2" in source
    )
    assert "без градиентов" in section
    assert "camera_key_alignment.csv" in section
    runner = next(source for source in cells if "run_tier2_synthetic_test(" in source)
    assert "RUN_TIER2_TEST_INFERENCE = False" in runner
    assert "eye_net_author" not in runner
    assert "models/weights/eve/eve_eyenet_GRU.pt" in runner
    assert "weights/efficientnet_b3/best.pth" in runner
    # Ensure Chapter 8 was cleanly moved out of video_gaze_peft_training.ipynb
    train_src = "\n".join("".join(c.get("source", [])) for c in json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"])
    assert "RUN_TIER2_TEST_INFERENCE" not in train_src


def test_manual_augmentation_lab_writes_the_preset_used_by_training():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    training_source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    augmentation_lab = json.loads(
        (PROJECT_ROOT / "mvp" / "notebooks" / "prepare_data" / "aug" / "old" / "video_augmentation_lab.ipynb").read_text(encoding="utf-8")
    )
    final_cell = "".join(augmentation_lab["cells"][-1].get("source", []))
    assert "augmentation_preset.json" in training_source
    assert "augmentation_preset.json" in final_cell
    assert "save_preset" in final_cell


def test_eve_audit_notebook_has_an_executed_random_discarded_pair_preview():
    audit = json.loads(
        (PROJECT_ROOT / "DATA" / "eve" / "eve_data_audit.ipynb").read_text(encoding="utf-8")
    )
    cell = next(
        cell
        for cell in audit["cells"]
        if cell.get("cell_type") == "code"
        and "audit_timestamp_pairs" in "".join(cell.get("source", []))
        and "Случайный проход" in "".join(cell.get("source", []))
    )
    source = "".join(cell["source"])
    assert cell.get("execution_count") is not None
    assert "np.random.default_rng().permutation" in source
    assert "_eve_discard_cursor" in source
    stream = "\n".join(
        "".join(output.get("text", []))
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    )
    assert "Случайный проход" in stream
    assert "timestamp_right - timestamp_left" in stream
    assert any(
        output.get("output_type") == "display_data" and "image/png" in output.get("data", {})
        for output in cell.get("outputs", [])
    )


def test_notebook_exports_full_dataset_and_photo_test_inventory():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert 'for split in ("train", "val", "test"):' in source
    assert "eve_split_summary.csv" in source
    assert "full_dataset_summary.csv" in source
    assert "full_dataset_totals.json" in source
    assert "unique_active_subjects_assigned_total" in source


def test_notebook_tracks_evaluation_manifest_and_sheets_sync():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "evaluate_compiled_test_suite(" in source
    assert "prepare_metrics(RUN_DIR)" in source
    assert "publish_metrics(RUN_DIR)" in source
    assert "PUBLISH_TO_GOOGLE_SHEETS = False" in source


def test_google_sheets_review_notebook_uses_shared_sync_module():
    review_path = PROJECT_ROOT / "mvp" / "notebooks" / "metric_scoring" / "google_sheets_automatic_update_review.ipynb"
    notebook = json.loads(review_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "from gaze_pipeline.google_sheets_sync import" in source
    assert "resolve_sheet_row_spec" in source
    assert "prepare_metrics" in source
    assert "publish_metrics" in source
    assert "PUBLISH_TO_GOOGLE_SHEETS = False" in source


def test_notebook_enables_perspective_normalization_stratified_val_and_demos_ring_buffer():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "PERSPECTIVE_NORMALIZATION = True" in source
    assert "_select_subject_balanced_indices" in source
    assert "ReduceLROnPlateau" in source
    assert 'ADAPTER_MODE = "v2"' in source
    assert "I:/Саша/ВКР/eve_dataset.zip" in source
    assert '"cross_view_placement": CROSS_VIEW_PLACEMENT' in source
    assert "interval_seconds=900" in source
    assert "StereoRingBuffer" in source
    assert "ring_buffer_specs.json" in source
    assert "dataset_crops_normalization_stats.csv" in source



