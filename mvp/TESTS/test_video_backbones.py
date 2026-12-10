import sys
from pathlib import Path

import pytest
import torch

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

from gaze_pipeline.eve_video_training import build_eyenet_tier
from gaze_pipeline.video_backbones import (
    ConvResidualAdapter2D,
    VideoTemporalAdapter,
    build_video_gaze_encoder,
)

WEIGHTS_DIR = MVP / "models" / "weights" / "backbones"


def test_spatial_and_temporal_adapters_are_identity_at_initialization():
    torch.manual_seed(101)
    spatial = ConvResidualAdapter2D(32, bottleneck_channels=32)
    spatial_input = torch.randn(2, 32, 8, 8)
    torch.testing.assert_close(spatial(spatial_input), spatial_input, rtol=0, atol=0)

    temporal = VideoTemporalAdapter(feature_dim=16, hidden_dim=32, temporal_kernel=3)
    temporal_input = torch.randn(2, 5, 4, 16)
    torch.testing.assert_close(temporal(temporal_input), temporal_input, rtol=0, atol=0)


def test_temporal_adapter_does_not_read_future_frames():
    torch.manual_seed(102)
    adapter = VideoTemporalAdapter(feature_dim=8, hidden_dim=16, temporal_kernel=3)
    with torch.no_grad():
        adapter.temporal_depthwise.weight.fill_(0.1)
        adapter.temporal_pointwise.weight.fill_(0.1)
    first = torch.randn(1, 4, 2, 8)
    changed = first.clone()
    changed[:, 3] += 10.0

    output_first = adapter(first)
    output_changed = adapter(changed)

    torch.testing.assert_close(output_first[:, :3], output_changed[:, :3], rtol=0, atol=0)


@pytest.mark.parametrize("name, expected_channels", [
    ("yolo26n", (64, 128, 256)),
    ("yolo26s", (128, 256, 512)),
])
def test_yolo26_encoder_uses_pre_head_multiscale_features(name, expected_channels, monkeypatch):
    weights_path = WEIGHTS_DIR / f"{name}.pt"
    if not weights_path.is_file():
        pytest.skip(f"locally downloaded {name} weights are unavailable")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(MVP / "models" / "ultralytics_config"))
    encoder, metadata = build_video_gaze_encoder(name, WEIGHTS_DIR)
    encoder.eval()
    with torch.inference_mode():
        output = encoder(torch.zeros(2, 3, 128, 128))

    assert tuple(encoder.feature_channels) == expected_channels
    assert tuple(encoder.feature_strides) == (8, 16, 32)
    assert output.shape == (2, 128)
    assert metadata["weights_path"] == str(weights_path.resolve())
    assert metadata["weights_sha256"]
    assert all(not parameter.requires_grad for parameter in encoder.detector.parameters())
    assert all(parameter.requires_grad for parameter in encoder.spatial_adapters.parameters())


def test_eyenet_tier1_yolo26_runs_multicamera_temporal_input(monkeypatch):
    if not (WEIGHTS_DIR / "yolo26n.pt").is_file():
        pytest.skip("locally downloaded yolo26n weights are unavailable")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(MVP / "models" / "ultralytics_config"))
    model = build_eyenet_tier(1, backbone_dir=WEIGHTS_DIR, backbone_name="yolo26n")
    model.eval()
    images = torch.zeros(1, 2, 4, 3, 128, 128)
    head_angles = torch.zeros(1, 2, 4, 2)
    with torch.inference_mode():
        prediction = model(images, head_angles)

    assert prediction.shape == (1, 2, 4, 2)
    assert model._backbone_metadata["name"] == "yolo26n"
    assert all(not parameter.requires_grad for parameter in model.cnn_layers.detector.parameters())
    assert all(parameter.requires_grad for parameter in model.cnn_layers.spatial_adapters.parameters())
    assert all(parameter.requires_grad for parameter in model.video_adapter.parameters())


def test_spatial_grid_projection_preserves_2d_location_information():
    from gaze_pipeline.video_backbones import SpatialGridProjection

    torch.manual_seed(7)
    proj = SpatialGridProjection(channels=8, output_dim=16)
    left_dot = torch.zeros(1, 8, 4, 4)
    right_dot = torch.zeros(1, 8, 4, 4)
    left_dot[:, :, 0:2, 0:2] = 5.0
    right_dot[:, :, 0:2, 2:4] = 5.0
    # Global average pooling cannot distinguish left_dot from right_dot; SpatialGridProjection must.
    assert not torch.allclose(proj(left_dot), proj(right_dot))


def test_adapter_v2_has_larger_capacity_than_v1_while_backbone_stays_frozen(monkeypatch):
    if not (WEIGHTS_DIR / "yolo26n.pt").is_file():
        pytest.skip("locally downloaded yolo26n weights are unavailable")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(MVP / "models" / "ultralytics_config"))
    m_v1 = build_eyenet_tier(1, backbone_dir=WEIGHTS_DIR, backbone_name="yolo26n", adapter_mode="v1")
    m_v2 = build_eyenet_tier(1, backbone_dir=WEIGHTS_DIR, backbone_name="yolo26n", adapter_mode="v2")
    trainable_v1 = sum(p.numel() for p in m_v1.parameters() if p.requires_grad)
    trainable_v2 = sum(p.numel() for p in m_v2.parameters() if p.requires_grad)
    assert trainable_v2 > trainable_v1
    assert all(not p.requires_grad for p in m_v2.cnn_layers.detector.parameters())
    assert all(not p.requires_grad for p in m_v1.cnn_layers.detector.parameters())

