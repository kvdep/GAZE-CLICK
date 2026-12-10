"""ImageNet and YOLO26 feature encoders with trainable spatial adapters."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torch.nn import functional as F


class ConvResidualAdapter2D(nn.Module):
    """Residual spatial adapter with a half-width bottleneck and depthwise 3x3 filter."""

    def __init__(self, channels: int, bottleneck_channels: int | None = None):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        hidden = int(bottleneck_channels or max(channels // 2, 32))
        if hidden < 1:
            raise ValueError("bottleneck_channels must be positive")
        groups = max(group for group in range(1, min(8, hidden) + 1) if hidden % group == 0)
        self.channels = int(channels)
        self.bottleneck_channels = hidden
        self.norm_in = nn.GroupNorm(max(group for group in range(1, min(8, channels) + 1) if channels % group == 0), channels)
        self.down = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.norm_hidden = nn.GroupNorm(groups, hidden)
        self.spatial = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.up = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features):
        residual = self.norm_in(features)
        residual = F.gelu(self.norm_hidden(self.down(residual)))
        residual = F.gelu(self.spatial(residual))
        return features + self.up(residual)


class VideoTemporalAdapter(nn.Module):
    """Trainable frame and causal-time adapter after a frozen image encoder."""

    def __init__(self, feature_dim: int = 128, hidden_dim: int = 256, temporal_kernel: int = 3):
        super().__init__()
        if min(feature_dim, hidden_dim, temporal_kernel) < 1:
            raise ValueError("adapter dimensions and temporal_kernel must be positive")
        if temporal_kernel % 2 == 0:
            raise ValueError("temporal_kernel must be odd")
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.temporal_kernel = int(temporal_kernel)
        self.norm = nn.LayerNorm(feature_dim)
        self.down = nn.Linear(feature_dim, hidden_dim)
        self.up = nn.Linear(hidden_dim, feature_dim)
        self.temporal_depthwise = nn.Conv1d(
            feature_dim, feature_dim, temporal_kernel,
            groups=feature_dim, bias=False,
        )
        self.temporal_pointwise = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.temporal_pointwise.weight)

    def forward(self, features):
        if features.ndim != 4 or features.shape[-1] != self.feature_dim:
            raise ValueError(f"features must have shape B,T,S,{self.feature_dim}")
        frame_delta = self.up(F.gelu(self.down(self.norm(features))))
        batch, time, streams, channels = features.shape
        temporal = features.permute(0, 2, 3, 1).reshape(batch * streams, channels, time)
        causal_padding = self.temporal_kernel - 1
        temporal = F.pad(temporal, (causal_padding, 0))
        temporal_delta = self.temporal_pointwise(self.temporal_depthwise(temporal))
        temporal_delta = temporal_delta.reshape(batch, streams, channels, time).permute(0, 3, 1, 2)
        return features + frame_delta + temporal_delta


class SpatialGridProjection(nn.Module):
    """Preserve 2D iris/eyelid geometry via 2x2 spatial average grid + global max pool before MLP projection."""

    def __init__(self, channels: int, output_dim: int = 128, hidden_dim: int | None = None):
        super().__init__()
        in_features = int(channels) * 5
        hidden = int(hidden_dim or max(256, output_dim * 2))
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        grid = F.adaptive_avg_pool2d(feature_map, (2, 2)).flatten(1)
        peak = F.adaptive_max_pool2d(feature_map, 1).flatten(1)
        return self.net(torch.cat((grid, peak), dim=-1))


class TorchvisionGazeEncoder(nn.Module):
    """Pretrained torchvision backbone, spatial adapter, and 128-D gaze projection."""

    SUPPORTED = {
        "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
        "convnext_tiny", "mobilenet_v3_large", "shufflenet_v2_x1_0",
    }

    def __init__(self, name: str, weights_dir: str | Path, pretrained: bool = True, output_dim: int = 128, adapter_mode: str = "v2"):
        super().__init__()
        name = str(name).lower()
        if name not in self.SUPPORTED:
            raise ValueError(f"unsupported torchvision backbone {name!r}; expected one of {sorted(self.SUPPORTED)}")
        if adapter_mode not in ("v1", "v2"):
            raise ValueError(f"adapter_mode must be 'v1' or 'v2'; got {adapter_mode!r}")
        from torchvision import models

        self.name = name
        self.adapter_mode = adapter_mode
        self.weights_dir = Path(weights_dir)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        model = models.get_model(name, weights=None)
        weights = models.get_model_weights(name).DEFAULT if pretrained else None
        self.weights_name = None if weights is None else weights.name
        self.weights_url = None if weights is None else weights.url
        self.weights_path = None
        if weights is not None:
            filename = Path(urlparse(weights.url).path).name
            self.weights_path = self.weights_dir / filename
            state = torch.hub.load_state_dict_from_url(
                weights.url,
                model_dir=str(self.weights_dir),
                map_location="cpu",
                check_hash=True,
                progress=True,
            )
            model.load_state_dict(state, strict=True)

        if name.startswith("resnet"):
            self.backbone = nn.Sequential(*list(model.children())[:-2])
            channels = int(model.fc.in_features)
        elif name == "convnext_tiny":
            self.backbone = model.features
            channels = int(model.classifier[2].in_features)
        elif name == "mobilenet_v3_large":
            self.backbone = model.features
            channels = int(model.classifier[0].in_features)
        else:
            self.backbone = _ShuffleNetFeatures(model)
            channels = int(model.fc.in_features)

        self.feature_channels = channels
        if adapter_mode == "v2":
            self.spatial_adapter = ConvResidualAdapter2D(channels, bottleneck_channels=max(channels, 64))
            self.pool = None
            self.projection = SpatialGridProjection(channels, output_dim=output_dim, hidden_dim=max(256, output_dim * 2))
        else:
            self.spatial_adapter = ConvResidualAdapter2D(channels)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.projection = nn.Linear(channels, output_dim)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=True)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=True)
        if pretrained:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.weights_path is not None:
            self.backbone.eval()
        return self

    def forward(self, images):
        images_01 = (images + 1.0) * 0.5
        images_01 = (images_01 - self.rgb_mean) / self.rgb_std
        features = self.backbone(images_01)
        features = self.spatial_adapter(features)
        if self.adapter_mode == "v2":
            return self.projection(features)
        features = self.pool(features).flatten(1)
        return self.projection(features)


class _ShuffleNetFeatures(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.conv1 = model.conv1
        self.maxpool = model.maxpool
        self.stage2 = model.stage2
        self.stage3 = model.stage3
        self.stage4 = model.stage4
        self.conv5 = model.conv5

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.conv5(x)


class Yolo26GazeEncoder(nn.Module):
    """Frozen YOLO26 detector features P3/P4/P5 plus trainable multiscale adapters."""

    SUPPORTED = {"yolo26n", "yolo26s"}

    def __init__(self, name: str, weights_dir: str | Path, output_dim: int = 128, adapter_mode: str = "v2"):
        super().__init__()
        name = str(name).lower()
        if name not in self.SUPPORTED:
            raise ValueError(f"unsupported YOLO26 backbone {name!r}")
        if adapter_mode not in ("v1", "v2"):
            raise ValueError(f"adapter_mode must be 'v1' or 'v2'; got {adapter_mode!r}")
        self.name = name
        self.adapter_mode = adapter_mode
        self.weights_dir = Path(weights_dir)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.weights_path = self.weights_dir / f"{name}.pt"
        previous_cwd = Path.cwd()
        try:
            os.chdir(self.weights_dir)
            from ultralytics import YOLO
            detector_wrapper = YOLO(self.weights_path.name, task="detect")
        finally:
            os.chdir(previous_cwd)
        self.detector = detector_wrapper.model
        self.detector.eval()
        head = self.detector.model[-1]
        self._captured_features = None
        self._head_hook = head.register_forward_pre_hook(self._capture_head_features)
        for parameter in self.detector.parameters():
            parameter.requires_grad_(False)

        input_shapes = self._inspect_feature_shapes()
        self.feature_channels = tuple(shape[1] for shape in input_shapes)
        self.feature_strides = tuple(128 // shape[2] for shape in input_shapes)
        if adapter_mode == "v2":
            self.spatial_adapters = nn.ModuleList(
                ConvResidualAdapter2D(channels, bottleneck_channels=max(channels, 64))
                for channels in self.feature_channels
            )
            self.projections = nn.ModuleList(
                SpatialGridProjection(channels, output_dim=output_dim, hidden_dim=max(256, output_dim * 2))
                for channels in self.feature_channels
            )
            self.fusion = nn.Sequential(
                nn.Linear(output_dim * len(self.feature_channels), output_dim * 2),
                nn.LayerNorm(output_dim * 2),
                nn.GELU(),
                nn.Linear(output_dim * 2, output_dim),
                nn.LayerNorm(output_dim),
            )
        else:
            self.spatial_adapters = nn.ModuleList(ConvResidualAdapter2D(channels) for channels in self.feature_channels)
            self.projections = nn.ModuleList(nn.Linear(channels, output_dim) for channels in self.feature_channels)
            self.fusion = nn.Sequential(nn.Linear(output_dim * len(self.feature_channels), output_dim), nn.LayerNorm(output_dim))

    def _capture_head_features(self, module, args):
        features = args[0]
        if not isinstance(features, (tuple, list)) or len(features) != 3:
            raise RuntimeError("YOLO26 Detect input must contain the P3, P4, and P5 feature maps")
        self._captured_features = tuple(features)

    def _inspect_feature_shapes(self):
        try:
            self._captured_features = None
            with torch.inference_mode():
                self.detector(torch.zeros(1, 3, 128, 128))
            if self._captured_features is None:
                raise RuntimeError("YOLO26 Detect hook did not capture feature maps")
            return tuple(tuple(feature.shape) for feature in self._captured_features)
        finally:
            self._captured_features = None

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    def forward(self, images):
        images_01 = ((images + 1.0) * 0.5).clamp(0, 1)
        self._captured_features = None
        with torch.no_grad():
            self.detector(images_01)
            feature_maps = self._captured_features
        self._captured_features = None
        if feature_maps is None:
            raise RuntimeError("YOLO26 Detect hook did not capture feature maps")
        projected = []
        for feature, adapter, projection in zip(feature_maps, self.spatial_adapters, self.projections):
            feature = adapter(feature)
            if self.adapter_mode == "v2":
                projected.append(projection(feature))
            else:
                feature = F.adaptive_avg_pool2d(feature, 1).flatten(1)
                projected.append(projection(feature))
        return self.fusion(torch.cat(projected, dim=-1))


def build_video_gaze_encoder(
    name: str,
    weights_dir: str | Path,
    pretrained: bool = True,
    output_dim: int = 128,
    adapter_mode: str = "v2",
):
    """Build an encoder supported by this project and return its exact weight metadata."""
    normalized = str(name).lower()
    if normalized in Yolo26GazeEncoder.SUPPORTED:
        encoder = Yolo26GazeEncoder(normalized, weights_dir=weights_dir, output_dim=output_dim, adapter_mode=adapter_mode)
    else:
        encoder = TorchvisionGazeEncoder(
            normalized, weights_dir=weights_dir, pretrained=pretrained, output_dim=output_dim, adapter_mode=adapter_mode,
        )
    path = encoder.weights_path
    digest = None
    if path is not None and Path(path).is_file():
        hasher = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
    return encoder, {
        "name": encoder.name,
        "weights_path": None if path is None else str(Path(path).resolve()),
        "weights_sha256": digest,
        "feature_channels": getattr(encoder, "feature_channels", None),
        "feature_strides": getattr(encoder, "feature_strides", None),
        "pretrained": bool(pretrained),
        "adapter_mode": adapter_mode,
    }
