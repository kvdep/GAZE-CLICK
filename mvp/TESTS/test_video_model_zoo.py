"""Unit tests for all integrated video gaze models across Tier 0/1/2 and CrossViewFusionAdapter."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.video_model_zoo import (
    DEFAULT_EVE_SCPT_WEIGHTS,
    DEFAULT_EYENET_WEIGHTS,
    DEFAULT_ST_GAZE_WEIGHTS,
    SUPPORTED_VIDEO_MODELS,
    build_video_gaze_model,
    model_requires_faces,
)


@pytest.mark.parametrize("model_name", SUPPORTED_VIDEO_MODELS)
def test_video_model_zoo_tier0_and_cross_view_forward_backward(model_name: str) -> None:
    torch.manual_seed(0)
    images = torch.randn(1, 4, 4, 3, 128, 128)
    head_angles = torch.randn(1, 4, 4, 2)
    faces = torch.randn(1, 4, 2, 3, 128, 128) if model_requires_faces(model_name) else None

    base = build_video_gaze_model(model_name, tier=0, cross_view_placement="none", window_length=4).eval()
    fused = build_video_gaze_model(
        model_name,
        tier=0,
        cross_view_placement="after_gru",
        cross_view_adapter_dim=32,
        cross_view_fusion_type="mlp",
        window_length=4,
    )
    if "SCPT" in model_name:
        fused.base_model.load_state_dict(base.base_model.state_dict(), strict=False)
        fused.scpt_transform.load_state_dict(base.scpt_transform.state_dict(), strict=True)
    else:
        fused.load_state_dict(base.state_dict(), strict=False)
    fused.eval()

    with torch.no_grad():
        out_base = base(images, head_angles, faces=faces) if model_requires_faces(model_name) or hasattr(base, "scpt_transform") else base(images, head_angles)
        out_fused = fused(images, head_angles, faces=faces) if model_requires_faces(model_name) or hasattr(fused, "scpt_transform") else fused(images, head_angles)

    assert out_base.shape == (1, 4, 4, 2)
    assert out_fused.shape == (1, 4, 4, 2)
    assert torch.isfinite(out_fused).all()
    assert torch.allclose(out_base, out_fused, atol=1e-4)

    # Verify monocular (S=2) passes through cleanly too.
    mono_images = torch.randn(1, 4, 2, 3, 128, 128)
    mono_head = torch.randn(1, 4, 2, 2)
    mono_faces = torch.randn(1, 4, 1, 3, 128, 128) if faces is not None else None
    with torch.no_grad():
        out_mono = fused(mono_images, mono_head, faces=mono_faces) if model_requires_faces(model_name) or hasattr(fused, "scpt_transform") else fused(mono_images, mono_head)
    assert out_mono.shape == (1, 4, 2, 2)

    fused.train()
    pred = fused(images, head_angles, faces=faces) if model_requires_faces(model_name) or hasattr(fused, "scpt_transform") else fused(images, head_angles)
    pred.sum().backward()
    trainable_with_grad = sum(
        1 for param in fused.parameters() if param.requires_grad and param.grad is not None
    )
    assert trainable_with_grad > 0


@pytest.mark.parametrize("model_name", ("EyeTAG", "DGAGaze", "STAGE", "HDU_CS / EVE_SCPT", "ST-Gaze + SCPT"))
def test_video_model_zoo_tier1_offline_backbone_loading(model_name: str) -> None:
    model = build_video_gaze_model(
        model_name,
        tier=1,
        backbone_name="resnet18",
        cross_view_placement="before_temporal",
        cross_view_adapter_dim=16,
        window_length=6,
    ).train()
    images = torch.randn(1, 3, 4, 3, 128, 128)
    head_angles = torch.randn(1, 3, 4, 2)
    faces = torch.randn(1, 3, 2, 3, 128, 128) if model_requires_faces(model_name) else None
    out = model(images, head_angles, faces=faces) if model_requires_faces(model_name) or hasattr(model, "scpt_transform") else model(images, head_angles)
    assert out.shape == (1, 3, 4, 2)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("model_name", "weights_path"),
    [
        ("EyeNet-GRU", DEFAULT_EYENET_WEIGHTS),
        ("ST-Gaze", DEFAULT_ST_GAZE_WEIGHTS),
        ("HDU_CS / EVE_SCPT", DEFAULT_EVE_SCPT_WEIGHTS),
        ("ST-Gaze + SCPT", DEFAULT_ST_GAZE_WEIGHTS),
    ],
)
def test_video_model_zoo_tier2_author_checkpoints(model_name: str, weights_path: Path) -> None:
    if not weights_path.is_file():
        pytest.skip(f"Missing author weights: {weights_path}")
    model = build_video_gaze_model(
        model_name,
        tier=2,
        weights=weights_path,
        cross_view_placement="after_gru",
        cross_view_adapter_dim=32,
        window_length=4,
    ).eval()
    images = torch.randn(1, 4, 4, 3, 128, 128)
    head_angles = torch.randn(1, 4, 4, 2)
    faces = torch.randn(1, 4, 2, 3, 128, 128) if model_requires_faces(model_name) else None
    with torch.no_grad():
        out = model(images, head_angles, faces=faces) if model_requires_faces(model_name) or hasattr(model, "scpt_transform") else model(images, head_angles)
    assert out.shape == (1, 4, 4, 2)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("model_name", ("EyeTAG", "DGAGaze", "STAGE"))
def test_video_model_zoo_tier2_missing_weights_fails_explicitly(model_name: str) -> None:
    with pytest.raises(FileNotFoundError, match="requires an explicit local checkpoint path"):
        build_video_gaze_model(model_name, tier=2)
