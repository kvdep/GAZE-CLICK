"""Unit tests for CrossViewFusionAdapter placement and dimension scaling."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from gaze_pipeline.cross_view_adapter import (
    VALID_CROSS_VIEW_FUSION_TYPES,
    VALID_CROSS_VIEW_PLACEMENTS,
    CrossViewFusionAdapter,
)
from gaze_pipeline.eve_video_training import EyeNet, build_eyenet_tier


def test_cross_view_adapter_is_exact_identity_at_init_and_bypasses_monocular() -> None:
    torch.manual_seed(0)
    for fusion_type in VALID_CROSS_VIEW_FUSION_TYPES:
        for dim in (16, 32, 64, 128):
            adapter = CrossViewFusionAdapter(feature_dim=128, adapter_dim=dim, fusion_type=fusion_type)
            stereo = torch.randn(2, 8, 4, 128)
            assert torch.allclose(adapter(stereo), stereo, atol=1e-6)

            mono = torch.randn(2, 8, 2, 128)
            assert torch.equal(adapter(mono), mono)


def test_cross_view_adapter_routes_gradients_across_views_after_step() -> None:
    torch.manual_seed(7)
    for fusion_type in VALID_CROSS_VIEW_FUSION_TYPES:
        adapter = CrossViewFusionAdapter(feature_dim=128, adapter_dim=32, fusion_type=fusion_type)
        # Perturb output projection away from zero to simulate step > 0 cross-view mixing.
        out_layer = adapter.fc2 if fusion_type == "mlp" else adapter.out_proj
        with torch.no_grad():
            out_layer.weight.normal_(std=0.05)

        x = torch.randn(2, 4, 4, 128, requires_grad=True)
        y = adapter(x)
        # Supervise only view 0; views 1..3 must still receive non-zero gradients via fusion.
        y[:, :, 0, :].sum().backward()
        assert x.grad is not None
        assert x.grad[:, :, 1:, :].abs().max().item() > 0.0


@pytest.mark.parametrize("placement", VALID_CROSS_VIEW_PLACEMENTS)
@pytest.mark.parametrize("adapter_dim", (16, 64))
def test_eyenet_cross_view_placements_preserve_init_and_backprop(placement: str, adapter_dim: int) -> None:
    torch.manual_seed(42)
    base_model = build_eyenet_tier(0, cross_view_placement="none").eval()
    fused_model = build_eyenet_tier(
        0,
        cross_view_placement=placement,
        cross_view_adapter_dim=adapter_dim,
        cross_view_fusion_type="mlp",
    ).eval()
    fused_model.load_state_dict(base_model.state_dict(), strict=False)

    images = torch.randn(1, 6, 4, 3, 128, 128)
    head_angles = torch.randn(1, 6, 4, 2)
    with torch.no_grad():
        base_out = base_model(images, head_angles)
        fused_out = fused_model(images, head_angles)
    assert torch.allclose(base_out, fused_out, atol=1e-5)

    fused_model.train()
    out = fused_model(images, head_angles)
    out.sum().backward()
    if placement != "none":
        assert fused_model._cross_view_parameters > 0
        modules = [
            m
            for m in (
                fused_model.cross_view_before_temporal,
                fused_model.cross_view_after_temporal,
                fused_model.cross_view_after_gru,
            )
            if m is not None
        ]
        assert len(modules) == (2 if placement == "before_and_after_gru" else 1)
        for mod in modules:
            has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())
            assert has_grad
    else:
        assert fused_model._cross_view_parameters == 0


@pytest.mark.parametrize("placement", VALID_CROSS_VIEW_PLACEMENTS)
def test_st_gaze_cross_view_placements_preserve_init_and_backprop(placement: str) -> None:
    from gaze_pipeline.st_gaze_training import build_st_gaze_tier

    torch.manual_seed(42)
    base_model = build_st_gaze_tier(0, cross_view_placement="none").eval()
    fused_model = build_st_gaze_tier(
        0,
        cross_view_placement=placement,
        cross_view_adapter_dim=32,
        cross_view_fusion_type="attention",
    ).eval()
    fused_model.load_state_dict(base_model.state_dict(), strict=False)

    images = torch.randn(1, 3, 4, 3, 128, 128)
    head_angles = torch.randn(1, 3, 4, 2)
    faces = torch.randn(1, 3, 2, 3, 128, 128)
    with torch.no_grad():
        base_out = base_model(images, head_angles, faces=faces)
        fused_out = fused_model(images, head_angles, faces=faces)
    assert torch.allclose(base_out, fused_out, atol=1e-4)

    fused_model.train()
    fused_model(images, head_angles, faces=faces).sum().backward()
    if placement != "none":
        assert fused_model._cross_view_parameters > 0
        modules = [
            m
            for m in (
                fused_model.cross_view_before_temporal,
                fused_model.cross_view_after_temporal,
                fused_model.cross_view_after_gru,
            )
            if m is not None
        ]
        expected_count = 2 if placement == "before_and_after_gru" else 1
        assert len(modules) == expected_count
        for mod in modules:
            assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())
    else:
        assert fused_model._cross_view_parameters == 0

