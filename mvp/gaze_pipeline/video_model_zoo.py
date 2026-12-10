"""Unified Tier 0/1/2 wrappers and CrossViewFusionAdapter hooks for compatible video gaze models."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet, efficientnet_b0, resnet18, resnet50
from torchvision.models.resnet import BasicBlock

from .cross_view_adapter import (
    VALID_CROSS_VIEW_PLACEMENTS,
    CrossViewFusionAdapter,
)
from .eve_video_training import EyeNet, LowRankAdapter, build_eyenet_tier
from .st_gaze_training import build_st_gaze_tier
from .video_backbones import ConvResidualAdapter2D, VideoTemporalAdapter

MVP_DIR = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = MVP_DIR / "third_party"
DEFAULT_BACKBONE_DIR = MVP_DIR / "models" / "weights" / "backbones"
DEFAULT_EYENET_WEIGHTS = MVP_DIR / "models" / "weights" / "eve" / "eve_eyenet_GRU.pt"
DEFAULT_ST_GAZE_WEIGHTS = THIRD_PARTY_DIR / "st_gaze" / "weights" / "efficientnet_b3" / "best.pth"
DEFAULT_EVE_SCPT_WEIGHTS = (
    THIRD_PARTY_DIR / "eve_scpt" / "src" / "models" / "trained_model_params" / "eye_net_without_pupil.pt"
)

IMAGENET_BACKBONE_FILES = {
    "resnet18": "resnet18-f37072fd.pth",
    "resnet34": "resnet34-b627a593.pth",
    "resnet50": "resnet50-11ad3fa6.pth",
    "resnet101": "resnet101-cd907fc2.pth",
    "resnet152": "resnet152-f82ba261.pth",
}

SUPPORTED_VIDEO_MODELS = (
    "EyeNet-GRU",
    "ST-Gaze",
    "HDU_CS / EVE_SCPT",
    "ST-Gaze + SCPT",
    "EyeTAG",
    "DGAGaze",
    "STAGE",
)

MODELS_REQUIRING_FACES = frozenset({"ST-Gaze", "ST-Gaze + SCPT", "EyeTAG"})


def model_requires_faces(model_name: str) -> bool:
    """Return True when the video architecture expects per-camera face crops alongside eyes."""
    return str(model_name).strip() in MODELS_REQUIRING_FACES


def _load_module_from_file(module_name: str, file_path: Path):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name!r} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_local_resnet_state(backbone_name: str, backbone_dir: str | Path | None) -> tuple[dict[str, torch.Tensor], Path]:
    name = str(backbone_name).lower()
    if name not in IMAGENET_BACKBONE_FILES:
        raise ValueError(f"Unsupported ImageNet ResNet backbone {backbone_name!r}")
    directory = Path(backbone_dir) if backbone_dir is not None else DEFAULT_BACKBONE_DIR
    local_file = directory / IMAGENET_BACKBONE_FILES[name]
    if local_file.is_file():
        state = torch.load(local_file, map_location="cpu", weights_only=True)
        return state, local_file
    # Fall back to torchvision cache/download if the local checkpoint is not yet cached.
    from torchvision import models

    weight_enum = models.get_model_weights(name).DEFAULT
    directory.mkdir(parents=True, exist_ok=True)
    state = torch.hub.load_state_dict_from_url(
        weight_enum.url,
        model_dir=str(directory),
        map_location="cpu",
        check_hash=True,
        progress=True,
    )
    return state, directory / Path(weight_enum.url).name


def _imagenet_norm(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return ((images + 1.0) * 0.5 - mean) / std


class SCPTGazeTransform(nn.Module):
    """Causal self-calibrated person-specific residual transform on 2D gaze angles.

    Computes a strictly causal running mean over past predictions in the window and applies
    a zero-initialized residual offset so pretrained checkpoints remain exact at step 0.
    """

    def __init__(self, gaze_dim: int = 2, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(gaze_dim * 2 + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, gaze_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_gaze: torch.Tensor, head_angles: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(1, base_gaze.shape[1] + 1, device=base_gaze.device, dtype=base_gaze.dtype)
        causal_mean = torch.cumsum(base_gaze, dim=1) / steps.view(1, -1, 1, 1)
        features = torch.cat((base_gaze, base_gaze - causal_mean, head_angles), dim=-1)
        delta = self.net(features)
        return (base_gaze + delta).clamp(-torch.pi / 2 + 1e-4, torch.pi / 2 - 1e-4)


class SCPTWrappedVideoModel(nn.Module):
    """Wraps a temporal gaze estimator with causal SCPT personal calibration refinement."""

    def __init__(self, base_model: nn.Module, freeze_base: bool = False) -> None:
        super().__init__()
        self.base_model = base_model
        self.freeze_base = bool(freeze_base)
        self.scpt_transform = SCPTGazeTransform(gaze_dim=2, hidden_dim=32)
        for param in self.scpt_transform.parameters():
            param.requires_grad_(True)
        self._cross_view_parameters = int(getattr(base_model, "_cross_view_parameters", 0))
        self._peft_adapter_parameters = int(getattr(base_model, "_peft_adapter_parameters", 0))
        if hasattr(base_model, "_backbone_metadata"):
            self._backbone_metadata = base_model._backbone_metadata

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.train(mode)
        self.scpt_transform.train(mode)
        return self

    def forward(self, images: torch.Tensor, head_angles: torch.Tensor, faces: torch.Tensor | None = None):
        if hasattr(self.base_model, "network"):
            base_gaze = self.base_model(images, head_angles, faces=faces)
        else:
            base_gaze = self.base_model(images, head_angles)
        return self.scpt_transform(base_gaze, head_angles)


def _attach_zoo_cross_view(
    module: nn.Module,
    feature_dim: int,
    placement: str,
    adapter_dim: int,
    fusion_type: str,
) -> list[nn.Module]:
    if placement not in VALID_CROSS_VIEW_PLACEMENTS:
        raise ValueError(
            f"Unsupported cross_view_placement {placement!r}; expected {VALID_CROSS_VIEW_PLACEMENTS}"
        )
    module.cross_view_placement = placement
    module.cross_view_before_temporal = None
    module.cross_view_after_temporal = None
    module.cross_view_after_gru = None
    attached: list[nn.Module] = []
    if placement == "before_temporal":
        module.cross_view_before_temporal = CrossViewFusionAdapter(
            feature_dim=feature_dim, adapter_dim=adapter_dim, fusion_type=fusion_type, num_views=4
        )
        attached.append(module.cross_view_before_temporal)
    elif placement in ("after_temporal", "before_and_after_gru"):
        module.cross_view_after_temporal = CrossViewFusionAdapter(
            feature_dim=feature_dim, adapter_dim=adapter_dim, fusion_type=fusion_type, num_views=4
        )
        attached.append(module.cross_view_after_temporal)
    if placement in ("after_gru", "before_and_after_gru"):
        module.cross_view_after_gru = CrossViewFusionAdapter(
            feature_dim=feature_dim, adapter_dim=adapter_dim, fusion_type=fusion_type, num_views=4
        )
        attached.append(module.cross_view_after_gru)
    for mod in attached:
        for param in mod.parameters():
            param.requires_grad_(True)
    module._cross_view_parameters = sum(
        param.numel() for mod in attached for param in mod.parameters() if param.requires_grad
    )
    return attached


class DGAGazeVideo(nn.Module):
    """DGAGaze (ResNet-18 + GeometryAwareAlignment + DSDA + STAGE_MLP) over S eye streams."""

    def __init__(
        self,
        pretrained_backbone: bool = False,
        backbone_dir: str | Path | None = None,
        cross_view_placement: str = "none",
        cross_view_adapter_dim: int = 64,
        cross_view_fusion_type: str = "mlp",
    ) -> None:
        super().__init__()
        dg_dir = THIRD_PARTY_DIR / "dgagaze"
        resnet_mod = _load_module_from_file("_tp_dgagaze_resnet", dg_dir / "resnet.py")
        gata_mod = _load_module_from_file("_tp_dgagaze_gata", dg_dir / "gata.py")
        sam_mod = _load_module_from_file("_tp_dgagaze_sam", dg_dir / "sam.py")
        mlp_mod = _load_module_from_file("_tp_dgagaze_mlp", dg_dir / "mlp.py")

        self.maps = 32
        self.base_model = resnet_mod.ResNet(resnet_mod.BasicBlock, [2, 2, 2, 2], maps=self.maps)
        self.spatial_adapter = ConvResidualAdapter2D(self.maps, bottleneck_channels=32) if pretrained_backbone else None
        self.geo_align = gata_mod.GeometryAwareAlignment(in_channels=self.maps, pose_hidden=64, affine_hidden=32)
        self.sam = sam_mod.DSDA(input_dim=self.maps, dim=512)
        mlp_cfg = SimpleNamespace(face_net_rnn_num_features=self.maps * 3, tanh=True)
        self.stage_mlp = mlp_mod.STAGE_MLP(config=mlp_cfg)
        self.head_proj = nn.Linear(2, self.maps * 3)
        nn.init.zeros_(self.head_proj.weight)
        nn.init.zeros_(self.head_proj.bias)

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=True)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=True)
        self._freeze_backbone = bool(pretrained_backbone)

        if pretrained_backbone:
            state, weights_path = _load_local_resnet_state("resnet18", backbone_dir)
            self.base_model.load_state_dict(state, strict=False)
            for name, param in self.base_model.named_parameters():
                if not name.startswith("conv."):
                    param.requires_grad_(False)
            self._backbone_metadata = {"name": "resnet18", "weights_path": str(weights_path)}

        _attach_zoo_cross_view(self, self.maps * 3, cross_view_placement, cross_view_adapter_dim, cross_view_fusion_type)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._freeze_backbone:
            # Keep pretrained ResNet conv/BN trunk frozen while leaving final conv head trainable.
            for name, child in self.base_model.named_children():
                if name != "conv":
                    child.eval()
        return self

    def forward(self, images: torch.Tensor, head_angles: torch.Tensor, faces: torch.Tensor | None = None):
        if images.ndim != 6 or images.shape[3:] != (3, 128, 128) or images.shape[2] < 1:
            raise ValueError("images must be B,T,S,3,128,128 with S >= 1")
        b, t, s = images.shape[:3]
        if head_angles.shape != (b, t, s, 2):
            raise ValueError("head_angles must be B,T,S,2")

        flat = _imagenet_norm(images.reshape(b * t * s, 3, 128, 128), self.rgb_mean, self.rgb_std)
        feat_maps = self.base_model(flat)
        if self.spatial_adapter is not None:
            feat_maps = self.spatial_adapter(feat_maps)
        _, c, h, w = feat_maps.shape
        feat_maps = feat_maps.reshape(b, t, s, c, h, w).permute(0, 2, 1, 3, 4, 5).reshape(b * s, t, c, h, w).contiguous()

        # Align frame t-1 -> t cleanly across all T steps (duplicating t=0 as self-reference).
        prev_seq = torch.cat((feat_maps[:, :1], feat_maps[:, :-1]), dim=1).contiguous()
        aligned_prev, _, _, _ = self.geo_align(
            prev_seq.reshape(b * s * t, c, h, w),
            feat_maps.reshape(b * s * t, c, h, w),
        )
        sam_out = self.sam(
            aligned_prev.reshape(b * s, t, c, h, w).contiguous(),
            feat_maps,
        ).reshape(b, s, t, self.maps * 3).permute(0, 2, 1, 3).contiguous()

        if self.cross_view_before_temporal is not None:
            sam_out = self.cross_view_before_temporal(sam_out)
        if self.cross_view_after_temporal is not None:
            sam_out = self.cross_view_after_temporal(sam_out)

        sam_out = sam_out + self.head_proj(head_angles)
        if self.cross_view_after_gru is not None:
            sam_out = self.cross_view_after_gru(sam_out)

        pred, _ = self.stage_mlp({"face_patch": sam_out.permute(0, 2, 1, 3).reshape(b * s, t, self.maps * 3)})
        return pred.reshape(b, s, t, 2).permute(0, 2, 1, 3)


class STAGEVideo(nn.Module):
    """STAGE (ResNet-18 L3 + Proposed_SAM + LSTM + head pose) over S eye streams."""

    def __init__(
        self,
        pretrained_backbone: bool = False,
        backbone_dir: str | Path | None = None,
        cross_view_placement: str = "none",
        cross_view_adapter_dim: int = 64,
        cross_view_fusion_type: str = "mlp",
    ) -> None:
        super().__init__()
        st_dir = THIRD_PARTY_DIR / "stage" / "models"
        sam_mod = _load_module_from_file("_tp_stage_sam", st_dir / "sam_modules.py")
        common_mod = _load_module_from_file("_tp_stage_common", st_dir / "common.py")
        self._sam_module = sam_mod

        cnn = resnet18(weights=None)
        self._freeze_backbone = bool(pretrained_backbone)
        if pretrained_backbone:
            state, weights_path = _load_local_resnet_state("resnet18", backbone_dir)
            cnn.load_state_dict(state, strict=False)
            self._backbone_metadata = {"name": "resnet18", "weights_path": str(weights_path)}

        self.conv_feature_extractor = nn.Sequential(
            cnn.conv1, cnn.bn1, cnn.relu, cnn.maxpool, cnn.layer1, cnn.layer2, cnn.layer3
        )
        if pretrained_backbone:
            for param in self.conv_feature_extractor.parameters():
                param.requires_grad_(False)
        self.spatial_adapter = ConvResidualAdapter2D(256, bottleneck_channels=128) if pretrained_backbone else None
        self.spatial_attention_difference = sam_mod.Proposed_SAM(feature_dim=256, dropout=0.1, h=8, w=8)
        self.embed = nn.Sequential(nn.Linear(512 * 3 + 2, 128), nn.ReLU())
        self.lstm = nn.LSTMCell(input_size=128, hidden_size=128)
        fc_to_gaze = nn.Sequential(
            nn.Linear(128, 128),
            nn.SELU(inplace=True),
            nn.Linear(128, 2, bias=False),
            nn.Tanh(),
        )
        nn.init.zeros_(fc_to_gaze[-2].weight)
        self.gaze_output_layer = common_mod.SequenceWise(fc_to_gaze)

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=True)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=True)

        _attach_zoo_cross_view(self, 128, cross_view_placement, cross_view_adapter_dim, cross_view_fusion_type)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._freeze_backbone:
            self.conv_feature_extractor.eval()
        return self

    def forward(self, images: torch.Tensor, head_angles: torch.Tensor, faces: torch.Tensor | None = None):
        if images.ndim != 6 or images.shape[3:] != (3, 128, 128) or images.shape[2] < 1:
            raise ValueError("images must be B,T,S,3,128,128 with S >= 1")
        b, t, s = images.shape[:3]
        if head_angles.shape != (b, t, s, 2):
            raise ValueError("head_angles must be B,T,S,2")

        self._sam_module.device = images.device
        flat = _imagenet_norm(images.reshape(b * t * s, 3, 128, 128), self.rgb_mean, self.rgb_std)
        fmap = self.conv_feature_extractor(flat)
        if self.spatial_adapter is not None:
            fmap = self.spatial_adapter(fmap)
        _, c, h, w = fmap.shape
        x_t = fmap.reshape(b, t, s, c, h, w).permute(0, 2, 1, 3, 4, 5).reshape(b * s, t, c, h, w).contiguous()
        x_t_1 = torch.cat((x_t[:, :1], x_t[:, :-1]), dim=1).contiguous()
        sam_feat = self.spatial_attention_difference(x_t_1, x_t).reshape(b, s, t, 512 * 3).permute(0, 2, 1, 3).contiguous()
        embedded = self.embed(torch.cat((sam_feat, head_angles), dim=-1))

        if self.cross_view_before_temporal is not None:
            embedded = self.cross_view_before_temporal(embedded)
        if self.cross_view_after_temporal is not None:
            embedded = self.cross_view_after_temporal(embedded)

        hx = embedded.new_zeros(b * s, 128)
        cx = embedded.new_zeros(b * s, 128)
        seq_out = []
        for idx in range(t):
            hx, cx = self.lstm(embedded[:, idx].reshape(b * s, 128), (hx, cx))
            seq_out.append(hx.reshape(b, s, 128))
        states = torch.stack(seq_out, dim=1)

        if self.cross_view_after_gru is not None:
            states = self.cross_view_after_gru(states)

        gaze = self.gaze_output_layer(states.reshape(b * t, s, 128)).reshape(b, t, s, 2)
        return (torch.pi / 2) * gaze


class EyeTAGVideo(nn.Module):
    """EyeTAG (Dual-stream face+eye backbones + causal CCAF TemporalFusion + GazeVectorHead).

    Runs the official `eyetag` `GazeEstimator` architecture causally across the entire sequence `0..T-1`
    per camera view (V = S // 2), optionally mixes left/right/stereo streams via `CrossViewFusionAdapter`,
    and converts predicted unit 3D gaze vectors into the project's reverse-ray `(pitch, yaw)` convention.
    """

    def __init__(
        self,
        pretrained_backbone: bool = False,
        backbone_dir: str | Path | None = None,
        max_frames: int = 64,
        d_model: int = 256,
        cross_view_placement: str = "none",
        cross_view_adapter_dim: int = 64,
        cross_view_fusion_type: str = "mlp",
    ) -> None:
        super().__init__()
        eyetag_root = THIRD_PARTY_DIR / "eyetag"
        if str(eyetag_root) not in sys.path:
            sys.path.insert(0, str(eyetag_root))
        from eyetag.models.model import GazeEstimator

        self.estimator = GazeEstimator(
            num_frames=max_frames,
            face_backbone_type="resnet",
            eye_backbone_type="resnet18",
            prev_mode="none",
            prev_input="abs",
            d_model=d_model,
            nhead=4,
            num_layers=2,
            dropout=0.1,
            temporal_type="causal",
            fusion_type="cross_attn",
            gaze_space="vector",
            pretrained=False,
        )
        self._freeze_backbone = bool(pretrained_backbone)
        if pretrained_backbone:
            state, weights_path = _load_local_resnet_state("resnet18", backbone_dir)
            self.estimator.face_backbone.load_state_dict(state, strict=False)
            self.estimator.eye_backbone.load_state_dict(state, strict=False)
            for mod in (self.estimator.face_backbone, self.estimator.eye_backbone):
                for param in mod.parameters():
                    param.requires_grad_(False)
            self._backbone_metadata = {"name": "resnet18", "weights_path": str(weights_path)}

        self.head_proj = nn.Linear(2, d_model)
        nn.init.zeros_(self.head_proj.weight)
        nn.init.zeros_(self.head_proj.bias)
        self.eye_side_embed = nn.Parameter(torch.zeros(1, 1, 2, d_model))

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=True)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=True)

        _attach_zoo_cross_view(self, d_model, cross_view_placement, cross_view_adapter_dim, cross_view_fusion_type)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._freeze_backbone:
            self.estimator.face_backbone.eval()
            self.estimator.eye_backbone.eval()
        return self

    def forward(self, images: torch.Tensor, head_angles: torch.Tensor, faces: torch.Tensor | None = None):
        if images.ndim != 6 or images.shape[3:] != (3, 128, 128) or images.shape[2] < 2 or images.shape[2] % 2:
            raise ValueError("images must be B,T,S,3,128,128 with even S >= 2")
        b, t, s = images.shape[:3]
        views = s // 2
        if head_angles.shape != (b, t, s, 2):
            raise ValueError("head_angles must be B,T,S,2")
        if faces is None or faces.shape != (b, t, views, 3, 128, 128):
            raise ValueError("faces must be B,T,S/2,3,128,128")

        eye_norm = _imagenet_norm(images.reshape(b * t * s, 3, 128, 128), self.rgb_mean, self.rgb_std)
        eye_norm = eye_norm.reshape(b, t, views, 2, 3, 128, 128).permute(0, 2, 3, 4, 1, 5, 6)
        left_eye = eye_norm[:, :, 0].reshape(b * views, 3, t, 128, 128)
        right_eye = eye_norm[:, :, 1].reshape(b * views, 3, t, 128, 128)

        face_norm = _imagenet_norm(faces.reshape(b * t * views, 3, 128, 128), self.rgb_mean, self.rgb_std)
        face_in = face_norm.reshape(b, t, views, 3, 128, 128).permute(0, 2, 3, 1, 4, 5).reshape(b * views, 3, t, 128, 128)

        face_feat, eye_feat = self.estimator.extract_visual(face_in, left_eye, right_eye)
        visual_tokens = self.estimator.temporal_fusion._fuse_features(face_feat, eye_feat)

        if self.cross_view_before_temporal is not None:
            per_stream_vis = (
                visual_tokens.reshape(b, views, t, -1)
                .permute(0, 2, 1, 3)
                .repeat_interleave(2, dim=2)
            )
            per_stream_vis = self.cross_view_before_temporal(per_stream_vis)
            visual_tokens = per_stream_vis.reshape(b, t, views, 2, -1).mean(dim=3).permute(0, 2, 1, 3).reshape(b * views, t, -1)

        tokens = visual_tokens + self.estimator.temporal_fusion.pos_embed[:, :t]
        mask = self.estimator.temporal_fusion.causal_mask[:t, :t]
        causal_tokens = self.estimator.temporal_fusion.temporal(tokens, tokens, tgt_mask=mask)  # (B*V, T, D)

        stream_tokens = causal_tokens.reshape(b, views, t, -1).permute(0, 2, 1, 3)  # (B, T, V, D)
        stream_tokens = stream_tokens.unsqueeze(3) + self.eye_side_embed[:, :, :2]  # (B, T, V, 2, D)
        stream_tokens = stream_tokens.reshape(b, t, s, -1)

        if self.cross_view_after_temporal is not None:
            stream_tokens = self.cross_view_after_temporal(stream_tokens)

        stream_tokens = stream_tokens + self.head_proj(head_angles)
        if self.cross_view_after_gru is not None:
            stream_tokens = self.cross_view_after_gru(stream_tokens)

        gaze_vec = self.estimator.gaze_head(stream_tokens.reshape(b * t * s, -1))["gaze_vector"].reshape(b, t, s, 3)
        pitch = torch.asin(torch.clamp(gaze_vec[..., 1], -1.0 + 1e-6, 1.0 - 1e-6))
        yaw = torch.atan2(gaze_vec[..., 0], gaze_vec[..., 2])
        return torch.stack((pitch, yaw), dim=-1)


def _load_eve_scpt_eyenet(
    tier: int,
    weights: str | Path | None,
    rank: int,
    alpha: int,
    backbone_dir: str | Path | None,
    backbone_name: str,
    cross_view_placement: str,
    cross_view_adapter_dim: int,
    cross_view_fusion_type: str,
    adapter_mode: str = "v2",
) -> SCPTWrappedVideoModel:
    if tier == 2:
        ckpt_path = Path(weights) if weights is not None else DEFAULT_EVE_SCPT_WEIGHTS
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"EVE_SCPT Tier 2 checkpoint is missing: {ckpt_path}")
        raw_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cleaned = {
            (k[8:] if k.startswith("eye_net.") else k): v
            for k, v in raw_state.items()
        }
        base = EyeNet()
        base.load_state_dict(cleaned, strict=True)
        for param in base.parameters():
            param.requires_grad_(False)
        base.fc_common[0] = LowRankAdapter(base.fc_common[0], rank, alpha)
        from .cross_view_adapter import attach_cross_view_adapters

        cv_modules = attach_cross_view_adapters(
            base,
            placement=cross_view_placement,
            adapter_dim=cross_view_adapter_dim,
            fusion_type=cross_view_fusion_type,
        )
        for mod in cv_modules:
            for param in mod.parameters():
                param.requires_grad_(True)
        base._cross_view_parameters = sum(
            param.numel() for mod in cv_modules for param in mod.parameters() if param.requires_grad
        )
        return SCPTWrappedVideoModel(base, freeze_base=False)

    base = build_eyenet_tier(
        tier,
        weights=weights,
        rank=rank,
        alpha=alpha,
        backbone_dir=backbone_dir,
        backbone_name=backbone_name,
        cross_view_placement=cross_view_placement,
        cross_view_adapter_dim=cross_view_adapter_dim,
        cross_view_fusion_type=cross_view_fusion_type,
        adapter_mode=adapter_mode,
    )
    return SCPTWrappedVideoModel(base, freeze_base=False)


def build_video_gaze_model(
    model_name: str,
    tier: int,
    *,
    weights: str | Path | None = None,
    rank: int = 8,
    alpha: int = 8,
    backbone_dir: str | Path | None = None,
    backbone_name: str = "resnet18",
    cross_view_placement: str = "none",
    cross_view_adapter_dim: int = 64,
    cross_view_fusion_type: str = "mlp",
    window_length: int = 32,
    adapter_mode: str = "v2",
) -> nn.Module:
    """Unified factory for all integrated video-gaze models across Tier 0 / 1 / 2."""
    name = str(model_name).strip()
    tier = int(tier)
    if tier not in (0, 1, 2):
        raise ValueError(f"Tier must be 0, 1, or 2; got {tier!r}")
    if name not in SUPPORTED_VIDEO_MODELS:
        raise ValueError(f"Unsupported video model {name!r}; expected one of {SUPPORTED_VIDEO_MODELS}")

    if name == "EyeNet-GRU":
        resolved_weights = weights if weights is not None else (DEFAULT_EYENET_WEIGHTS if tier == 2 else None)
        return build_eyenet_tier(
            tier,
            weights=resolved_weights,
            rank=rank,
            alpha=alpha,
            backbone_dir=backbone_dir,
            backbone_name=backbone_name,
            cross_view_placement=cross_view_placement,
            cross_view_adapter_dim=cross_view_adapter_dim,
            cross_view_fusion_type=cross_view_fusion_type,
            adapter_mode=adapter_mode,
        )

    if name == "ST-Gaze":
        resolved_weights = weights if weights is not None else (DEFAULT_ST_GAZE_WEIGHTS if tier == 2 else None)
        return build_st_gaze_tier(
            tier,
            weights=resolved_weights,
            rank=rank,
            alpha=alpha,
            backbone_name=backbone_name,
            cross_view_placement=cross_view_placement,
            cross_view_adapter_dim=cross_view_adapter_dim,
            cross_view_fusion_type=cross_view_fusion_type,
        )

    if name == "HDU_CS / EVE_SCPT":
        return _load_eve_scpt_eyenet(
            tier,
            weights,
            rank,
            alpha,
            backbone_dir,
            backbone_name,
            cross_view_placement,
            cross_view_adapter_dim,
            cross_view_fusion_type,
            adapter_mode=adapter_mode,
        )

    if name == "ST-Gaze + SCPT":
        resolved_weights = weights if weights is not None else (DEFAULT_ST_GAZE_WEIGHTS if tier == 2 else None)
        base = build_st_gaze_tier(
            tier,
            weights=resolved_weights,
            rank=rank,
            alpha=alpha,
            backbone_name=backbone_name,
            cross_view_placement=cross_view_placement,
            cross_view_adapter_dim=cross_view_adapter_dim,
            cross_view_fusion_type=cross_view_fusion_type,
        )
        return SCPTWrappedVideoModel(base, freeze_base=False)

    if tier == 2 and (weights is None or not Path(weights).is_file()):
        raise FileNotFoundError(
            f"Tier 2 for {name} requires an explicit local checkpoint path; no public Tier 2 weights are bundled"
        )

    if name == "EyeTAG":
        model = EyeTAGVideo(
            pretrained_backbone=(tier >= 1),
            backbone_dir=backbone_dir,
            max_frames=max(int(window_length), 64),
            cross_view_placement=cross_view_placement,
            cross_view_adapter_dim=cross_view_adapter_dim,
            cross_view_fusion_type=cross_view_fusion_type,
        )
    elif name == "DGAGaze":
        model = DGAGazeVideo(
            pretrained_backbone=(tier >= 1),
            backbone_dir=backbone_dir,
            cross_view_placement=cross_view_placement,
            cross_view_adapter_dim=cross_view_adapter_dim,
            cross_view_fusion_type=cross_view_fusion_type,
        )
    else:  # STAGE
        model = STAGEVideo(
            pretrained_backbone=(tier >= 1),
            backbone_dir=backbone_dir,
            cross_view_placement=cross_view_placement,
            cross_view_adapter_dim=cross_view_adapter_dim,
            cross_view_fusion_type=cross_view_fusion_type,
        )

    if tier == 2 and weights is not None:
        state = torch.load(Path(weights), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
    return model
