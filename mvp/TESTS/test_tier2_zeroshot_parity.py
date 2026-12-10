"""Regression guard: Tier 2 author EyeNet-GRU on our MediaPipe+W pipeline must match Native EVE within <= 1.0 deg."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
PROJECT = MVP.parent
sys.path.insert(0, str(MVP))

from gaze_pipeline.eve_video_training import (
    load_eyenet_author_checkpoint,
    make_eve_dataset,
    pitchyaw_to_vector,
)
from gaze_pipeline.train_eve_peft import resolve_eve_zip_path
from gaze_pipeline.video_model_zoo import DEFAULT_EYENET_WEIGHTS
from gaze_pipeline.vision import Eyes


def test_tier2_eyenet_zeroshot_matches_native_eve_parity():
    eve_root = PROJECT / "DATA/EVE_NORMALIZED_STEREO"
    raw_cache = Path("D:/Programs/AGENTIC/scratch/eve_raw_training_cache")
    mp_model = PROJECT / "DATA/SYNTHETIC_OWN/models/face_landmarker.task"
    eve_zip = resolve_eve_zip_path(PROJECT / "DATA")
    if not (eve_root.is_dir() and DEFAULT_EYENET_WEIGHTS.is_file() and mp_model.is_file() and eve_zip.is_file()):
        pytest.skip("EVE data, author EyeNet checkpoint, or MediaPipe task model unavailable")
    val01_raw = sorted((raw_cache / "val01").glob("*/webcam_l.mp4")) if (raw_cache / "val01").is_dir() else []
    if not val01_raw:
        pytest.skip("Extracted raw EVE val01 videos unavailable in scratch cache")

    # Test on the first recording of val01 that has both webcam_l.mp4 and webcam_r.mp4 cached.
    rec_folder = eve_root / "val01" / val01_raw[0].parent.name
    if not (val01_raw[0].parent / "webcam_r.mp4").is_file() or not rec_folder.is_dir():
        pytest.skip("Complete stereo raw EVE val01 recording unavailable")

    ext = Eyes(mp_model, size=(128, 128), context_scale=1.2)
    try:
        ds_native = make_eve_dataset(
            root=rec_folder, split="val", length=32, stride=16, include_faces=False,
            max_gap_periods=2.5, image_source="eve_eyes",
        )
        ds_ours = make_eve_dataset(
            root=rec_folder, split="val", length=32, stride=16, include_faces=False,
            max_gap_periods=2.5, image_source="mediapipe_raw", eye_extractor=ext,
            eve_zip=eve_zip, raw_cache_dir=raw_cache, perspective_normalization=True, crop_cache=None,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_eyenet_author_checkpoint(DEFAULT_EYENET_WEIGHTS).to(device).eval()

        def mean_err(ds):
            sample = ds[0]
            imgs = sample["images"].unsqueeze(0).to(device)
            heads = sample["head_angles"].unsqueeze(0).to(device)
            targs = sample["targets"].unsqueeze(0).to(device)
            valid = sample["valid"].unsqueeze(0).to(device) & torch.isfinite(targs).all(dim=-1)
            with torch.inference_mode():
                pred = model(imgs, heads)
            pv = pitchyaw_to_vector(pred[valid])
            tv = pitchyaw_to_vector(targs[valid])
            return float((torch.acos((pv * tv).sum(-1).clamp(-1.0, 1.0)) * 180.0 / math.pi).mean().item())

        err_native = mean_err(ds_native)
        err_ours = mean_err(ds_ours)
        assert err_ours < 5.5, f"Tier 2 zero-shot on our W-pipeline regressed to {err_ours:.2f} deg"
        assert abs(err_ours - err_native) <= 1.0, (
            f"Tier 2 zero-shot gap vs Native EVE too large: ours={err_ours:.2f} deg vs native={err_native:.2f} deg"
        )
    finally:
        ext.close()
