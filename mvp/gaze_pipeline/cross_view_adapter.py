"""Cross-view fusion adapter for synchronizing stereo webcam & dual-eye features across S=4 views."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


VALID_CROSS_VIEW_PLACEMENTS = (
    "none",
    "before_temporal",
    "after_temporal",
    "after_gru",
    "before_and_after_gru",
)
VALID_CROSS_VIEW_FUSION_TYPES = ("mlp", "attention")


class CrossViewFusionAdapter(nn.Module):
    """Residual bottleneck or self-attention adapter across the stereo stream axis `S`.

    Expected view ordering for `S = 4`:
      0: webcam_l / left eye
      1: webcam_l / right eye
      2: webcam_r / left eye
      3: webcam_r / right eye

    Output projection weights are zero-initialized so the adapter acts as an
    exact identity transform at step 0 and never breaks pretrained weights.
    Streams with `S != num_views` (for example monocular photo pairs `S = 2`)
    pass through unmodified.
    """

    def __init__(
        self,
        feature_dim: int = 128,
        adapter_dim: int = 64,
        fusion_type: str = "mlp",
        num_views: int = 4,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or adapter_dim < 1 or num_views < 2:
            raise ValueError("feature_dim, adapter_dim must be >= 1 and num_views >= 2")
        if fusion_type not in VALID_CROSS_VIEW_FUSION_TYPES:
            raise ValueError(f"Unsupported fusion_type: {fusion_type!r}")

        self.feature_dim = int(feature_dim)
        self.adapter_dim = int(adapter_dim)
        self.fusion_type = str(fusion_type)
        self.num_views = int(num_views)

        self.norm = nn.LayerNorm(self.feature_dim)
        self.view_embed = nn.Parameter(torch.empty(1, 1, self.num_views, self.feature_dim))
        nn.init.normal_(self.view_embed, mean=0.0, std=0.02)

        if self.fusion_type == "mlp":
            joined_dim = self.num_views * self.feature_dim
            self.fc1 = nn.Linear(joined_dim, self.adapter_dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(self.adapter_dim, joined_dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            self.q_proj = nn.Linear(self.feature_dim, self.adapter_dim)
            self.k_proj = nn.Linear(self.feature_dim, self.adapter_dim)
            self.v_proj = nn.Linear(self.feature_dim, self.adapter_dim)
            self.out_proj = nn.Linear(self.adapter_dim, self.feature_dim)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"Expected (B, T, S, C) tensor, got shape {tuple(features.shape)}")
        b, t, s, c = features.shape
        if c != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {c}")
        if s != self.num_views:
            # Monocular streams (S=2) bypass stereo cross-view mixing cleanly.
            return features

        x_norm = self.norm(features) + self.view_embed
        if self.fusion_type == "mlp":
            joined = x_norm.reshape(b * t, self.num_views * self.feature_dim)
            delta = self.fc2(self.act(self.fc1(joined))).reshape(b, t, self.num_views, self.feature_dim)
            return features + delta

        flat = x_norm.reshape(b * t, self.num_views, self.feature_dim)
        q = self.q_proj(flat)
        k = self.k_proj(flat)
        v = self.v_proj(flat)
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.adapter_dim)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        attended = torch.matmul(attn_weights, v)
        delta = self.out_proj(attended).reshape(b, t, self.num_views, self.feature_dim)
        return features + delta


def attach_cross_view_adapters(
    model: nn.Module,
    placement: str = "none",
    adapter_dim: int = 64,
    fusion_type: str = "mlp",
    num_views: int = 4,
) -> list[nn.Module]:
    """Attach CrossViewFusionAdapter instances to EyeNet according to placement policy."""
    if placement not in VALID_CROSS_VIEW_PLACEMENTS:
        raise ValueError(
            f"Unsupported placement {placement!r}; expected one of {VALID_CROSS_VIEW_PLACEMENTS}"
        )

    model.cross_view_placement = placement
    model.cross_view_before_temporal = None
    model.cross_view_after_temporal = None
    model.cross_view_after_gru = None

    attached: list[nn.Module] = []
    if placement == "before_temporal":
        model.cross_view_before_temporal = CrossViewFusionAdapter(
            feature_dim=128,
            adapter_dim=adapter_dim,
            fusion_type=fusion_type,
            num_views=num_views,
        )
        attached.append(model.cross_view_before_temporal)
    elif placement in ("after_temporal", "before_and_after_gru"):
        model.cross_view_after_temporal = CrossViewFusionAdapter(
            feature_dim=128,
            adapter_dim=adapter_dim,
            fusion_type=fusion_type,
            num_views=num_views,
        )
        attached.append(model.cross_view_after_temporal)

    if placement in ("after_gru", "before_and_after_gru"):
        model.cross_view_after_gru = CrossViewFusionAdapter(
            feature_dim=128,
            adapter_dim=adapter_dim,
            fusion_type=fusion_type,
            num_views=num_views,
        )
        attached.append(model.cross_view_after_gru)

    return attached
