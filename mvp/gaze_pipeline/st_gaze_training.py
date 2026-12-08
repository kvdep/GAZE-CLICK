"""Use the authors' ST-Gaze implementation and checkpoint with LoRA and CrossViewFusionAdapter."""
import importlib
import os
import sys
from pathlib import Path

import torch
from torch import nn

from .cross_view_adapter import CrossViewFusionAdapter, attach_cross_view_adapters
from .eve_video_training import LowRankAdapter
from .video_backbones import ConvResidualAdapter2D


class STGazeVideo(nn.Module):
    """Four independent camera/eye recurrent states with optional stereo CrossViewFusionAdapter."""

    def __init__(self, network, peft=False, frozen_encoder_adapters=False, pool_before_gru=False):
        super().__init__()
        self.network = network
        self.peft = bool(peft)
        self.frozen_encoder_adapters = bool(frozen_encoder_adapters)
        self.pool_before_gru = bool(pool_before_gru)
        self.eye_feature_adapter = None
        self.face_feature_adapter = None
        self.cross_view_placement = "none"
        self.cross_view_before_temporal = None
        self.cross_view_after_temporal = None
        self.cross_view_after_gru = None
        self._cross_view_parameters = 0
        self._encoder_hook_handles = []
        if self.frozen_encoder_adapters:
            self.eye_feature_adapter = ConvResidualAdapter2D(128, bottleneck_channels=128)
            self.face_feature_adapter = ConvResidualAdapter2D(32, bottleneck_channels=32)
            self._encoder_hook_handles.append(
                self.network.eye_encoder.register_forward_hook(self._adapt_eye_features)
            )
            self._encoder_hook_handles.append(
                self.network.face_encoder.register_forward_hook(self._adapt_face_features)
            )

    def _adapt_eye_features(self, module, inputs, output):
        return self.eye_feature_adapter(output)

    def _adapt_face_features(self, module, inputs, output):
        return self.face_feature_adapter(output)

    def train(self, mode=True):
        super().train(mode)
        if self.peft:
            # Keep frozen author batch-normalization statistics fixed during PEFT.
            self.network.eval()
            self.network.fc_to_gaze[0].train(mode)
        elif self.frozen_encoder_adapters:
            self.network.train(mode)
            self.network.eye_encoder.eval()
            self.network.face_encoder.eval()
        else:
            self.network.train(mode)
        return self

    def forward(self, images, head_angles=None, faces=None):
        if images.ndim != 6 or images.shape[3:] != (3, 128, 128) or images.shape[2] < 2 or images.shape[2] % 2:
            raise ValueError("images must be B,T,S,3,128,128 with even S >= 2")
        b, t, s = images.shape[:3]
        views = s // 2
        if faces is None or faces.shape != (b, t, views, 3, 128, 128):
            raise ValueError("faces must be B,T,S/2,3,128,128")

        has_cv = any(
            m is not None
            for m in (
                self.cross_view_before_temporal,
                self.cross_view_after_temporal,
                self.cross_view_after_gru,
            )
        )
        if not has_cv:
            state = None
            predictions = []
            for index in range(t):
                eye = images[:, index].reshape(b, views, 2, 3, 128, 128).clone()
                # The authors mirror right-eye inputs and reverse predicted yaw.
                eye[:, :, 1] = eye[:, :, 1].flip(-1)
                eye = eye.reshape(b, s, 3, 128, 128)
                face = faces[:, index].repeat_interleave(2, dim=1)
                inputs = {
                    "left_eye_patch": eye.reshape(b * s, 3, 128, 128),
                    "face_patch": face.reshape(b * s, 3, 128, 128),
                }
                gaze, state = self.network(inputs, "left", state, flip=False)
                gaze = gaze.reshape(b, s, 2)
                signs = gaze.new_tensor([1, -1] * views)[None]
                gaze = torch.stack((gaze[..., 0], gaze[..., 1] * signs), dim=-1)
                predictions.append(gaze)
            return torch.stack(predictions, dim=1)

        pool_before_gru = self.pool_before_gru
        pre_cv = self.cross_view_before_temporal or self.cross_view_after_temporal
        state = None
        post_gru_steps = []
        for index in range(t):
            eye = images[:, index].reshape(b, views, 2, 3, 128, 128).clone()
            eye[:, :, 1] = eye[:, :, 1].flip(-1)
            eye = eye.reshape(b, s, 3, 128, 128)
            face = faces[:, index].repeat_interleave(2, dim=1)

            eye_features = self.network.eye_encoder(eye.reshape(b * s, 3, 128, 128))
            face_features = self.network.face_encoder(face.reshape(b * s, 3, 128, 128))
            fused = self.network.eca(torch.cat([eye_features, face_features], dim=1))
            tokens = self.network.sam(fused)  # (B*S, N_tok, feature_dim)
            if pre_cv is not None:
                pooled_pre = tokens.mean(dim=1).reshape(b, 1, s, self.network.feature_dim)
                delta = (pre_cv(pooled_pre) - pooled_pre).reshape(b * s, 1, self.network.feature_dim)
                tokens = tokens + delta

            if pool_before_gru:
                pooled_t = self.network.avgpool(tokens.transpose(1, 2)).transpose(1, 2)
                gru_out, state = self.network.gru(pooled_t, state)
                gru_vec = gru_out.squeeze(1)
            else:
                gru_out, state = self.network.gru(tokens, state)
                gru_vec = self.network.avgpool(gru_out.transpose(1, 2)).squeeze(-1)
            post_gru_steps.append(gru_vec.reshape(b, s, self.network.feature_dim))

        gru_seq = torch.stack(post_gru_steps, dim=1)  # (B, T, S, feature_dim)
        if self.cross_view_after_gru is not None:
            gru_seq = self.cross_view_after_gru(gru_seq)

        gaze = (torch.pi / 2) * self.network.fc_to_gaze(gru_seq)
        signs = gaze.new_tensor([1, -1] * views)[None, None, :]
        return torch.stack((gaze[..., 0], gaze[..., 1] * signs), dim=-1)


def _attach_st_gaze_cross_view(
    model: STGazeVideo,
    placement: str,
    adapter_dim: int,
    fusion_type: str,
) -> list[nn.Module]:
    feat_dim = int(model.network.feature_dim)
    modules = attach_cross_view_adapters(
        model,
        placement=placement,
        adapter_dim=adapter_dim,
        fusion_type=fusion_type,
        num_views=4,
    )
    # Re-create with exact ST-Gaze feature_dim when feature_dim != 128.
    rebuilt: list[nn.Module] = []
    if feat_dim != 128 and modules:
        if model.cross_view_before_temporal is not None:
            model.cross_view_before_temporal = CrossViewFusionAdapter(
                feature_dim=feat_dim, adapter_dim=adapter_dim, fusion_type=fusion_type, num_views=4
            )
            rebuilt.append(model.cross_view_before_temporal)
        if model.cross_view_after_temporal is not None:
            model.cross_view_after_temporal = CrossViewFusionAdapter(
                feature_dim=feat_dim, adapter_dim=adapter_dim, fusion_type=fusion_type, num_views=4
            )
            rebuilt.append(model.cross_view_after_temporal)
        if model.cross_view_after_gru is not None:
            model.cross_view_after_gru = CrossViewFusionAdapter(
                feature_dim=feat_dim, adapter_dim=adapter_dim, fusion_type=fusion_type, num_views=4
            )
            rebuilt.append(model.cross_view_after_gru)
    else:
        rebuilt = modules

    for mod in rebuilt:
        for param in mod.parameters():
            param.requires_grad_(True)
    model._cross_view_parameters = sum(
        param.numel() for mod in rebuilt for param in mod.parameters() if param.requires_grad
    )
    return rebuilt


def load_st_gaze_with_adapter(
    weights,
    rank=8,
    alpha=8,
    cross_view_placement="none",
    cross_view_adapter_dim=64,
    cross_view_fusion_type="mlp",
):
    mvp = Path(__file__).resolve().parents[1]
    repo = mvp / "third_party/st_gaze"
    if not (repo / "models/st_gaze_net.py").is_file():
        raise FileNotFoundError("ST-Gaze authors source is missing")
    existing = sys.modules.get("config")
    if existing is not None and repo not in Path(getattr(existing, "__file__", "")).resolve().parents:
        raise RuntimeError("another package named config is loaded; start a fresh kernel")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    old_argv = sys.argv
    old_bytecode = sys.dont_write_bytecode
    try:
        # Authors' config reads argv[0] as a file when initialising.
        sys.argv = [str(repo / "training.py")]
        sys.dont_write_bytecode = True
        source = importlib.import_module("third_party.st_gaze.models.st_gaze_net")
    finally:
        sys.argv = old_argv
        sys.dont_write_bytecode = old_bytecode
    network = source.STGazeNet()
    network.load_state_dict(torch.load(Path(weights), map_location="cpu", weights_only=True), strict=True)
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    network.fc_to_gaze[0] = LowRankAdapter(network.fc_to_gaze[0], rank, alpha)
    model = STGazeVideo(network, peft=True, pool_before_gru=False)
    _attach_st_gaze_cross_view(model, cross_view_placement, cross_view_adapter_dim, cross_view_fusion_type)
    return model


def load_st_gaze_author_checkpoint(weights):
    """Load the complete author ST-Gaze checkpoint for inference without a fresh adapter."""
    mvp = Path(__file__).resolve().parents[1]
    repo = mvp / "third_party/st_gaze"
    if not (repo / "models/st_gaze_net.py").is_file():
        raise FileNotFoundError("ST-Gaze authors source is missing")
    existing = sys.modules.get("config")
    if existing is not None and repo not in Path(getattr(existing, "__file__", "")).resolve().parents:
        raise RuntimeError("another package named config is loaded; start a fresh kernel")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    old_argv = sys.argv
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.argv = [str(repo / "training.py")]
        sys.dont_write_bytecode = True
        source = importlib.import_module("third_party.st_gaze.models.st_gaze_net")
    finally:
        sys.argv = old_argv
        sys.dont_write_bytecode = old_bytecode
    network = source.STGazeNet()
    network.load_state_dict(torch.load(Path(weights), map_location="cpu", weights_only=True), strict=True)
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return STGazeVideo(network, peft=False, pool_before_gru=False)


def _seed_torch_cache_from_backbones(mvp: Path, backbone_name: str) -> Path:
    import shutil
    from torchvision import models

    weight_enum = models.get_model_weights(backbone_name).DEFAULT
    filename = Path(weight_enum.url).name
    cache_checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    cache_checkpoints.mkdir(parents=True, exist_ok=True)
    cached_file = cache_checkpoints / filename
    local_file = mvp / "models/weights/backbones" / filename
    if not cached_file.is_file() and local_file.is_file():
        shutil.copy2(local_file, cached_file)
    return cached_file


def build_st_gaze_tier(
    tier,
    weights=None,
    rank=8,
    alpha=8,
    backbone_name="resnet18",
    cross_view_placement="none",
    cross_view_adapter_dim=64,
    cross_view_fusion_type="mlp",
):
    """Build native ST-Gaze Tier 0/1 or load author weights for Tier 2 with optional CrossViewFusionAdapter."""
    if tier not in (0, 1, 2):
        raise ValueError("ST-Gaze tier must be 0, 1, or 2")
    mvp = Path(__file__).resolve().parents[1]
    repo = mvp / "third_party/st_gaze"
    if not (repo / "models/st_gaze_net.py").is_file():
        raise FileNotFoundError("ST-Gaze authors source is missing")
    os.environ["TORCH_HOME"] = str(mvp / "models/torch_cache")
    existing = sys.modules.get("config")
    if existing is not None and repo not in Path(getattr(existing, "__file__", "")).resolve().parents:
        raise RuntimeError("another package named config is loaded; start a fresh kernel")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    old_argv = sys.argv
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.argv = [str(repo / "training.py")]
        sys.dont_write_bytecode = True
        source = importlib.import_module("third_party.st_gaze.models.st_gaze_net")
        cfg_mod = importlib.import_module("third_party.st_gaze.config")
        pool_before_gru = bool(cfg_mod.DefaultConfig().st_net_pool_before_gru)
    finally:
        sys.argv = old_argv
        sys.dont_write_bytecode = old_bytecode

    if tier == 0:
        network = source.STGazeNet(model_name="efficientnet_b3")
        model = STGazeVideo(network, peft=False, pool_before_gru=pool_before_gru)
        _attach_st_gaze_cross_view(model, cross_view_placement, cross_view_adapter_dim, cross_view_fusion_type)
        return model
    if tier == 1:
        if backbone_name not in ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152"):
            raise ValueError("ST-Gaze Tier 1 requires a native ImageNet ResNet encoder")
        weight_path = _seed_torch_cache_from_backbones(mvp, backbone_name)
        network = source.STGazeNet(model_name=backbone_name)
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        model = STGazeVideo(network, peft=False, frozen_encoder_adapters=True, pool_before_gru=pool_before_gru)
        for name, parameter in model.network.named_parameters():
            if not name.startswith(("eye_encoder.", "face_encoder.")):
                parameter.requires_grad_(True)
        for adapter in (model.eye_feature_adapter, model.face_feature_adapter):
            for parameter in adapter.parameters():
                parameter.requires_grad_(True)
        _attach_st_gaze_cross_view(model, cross_view_placement, cross_view_adapter_dim, cross_view_fusion_type)
        from torchvision import models

        weight_enum = models.get_model_weights(backbone_name).DEFAULT
        model._backbone_metadata = {
            "name": backbone_name,
            "weights_name": weight_enum.name,
            "weights_url": weight_enum.url,
            "weights_path": str(weight_path),
        }
        return model
    if weights is None or not Path(weights).is_file():
        raise FileNotFoundError("Tier 2 requires the verified author ST-Gaze checkpoint")
    return load_st_gaze_with_adapter(
        weights,
        rank=rank,
        alpha=alpha,
        cross_view_placement=cross_view_placement,
        cross_view_adapter_dim=cross_view_adapter_dim,
        cross_view_fusion_type=cross_view_fusion_type,
    )
