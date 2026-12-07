"""Equidistant K=16 slab sampling, slice attention pooling, and dual-backbone knee classifier."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class EquidistantSlabSampler:
    """Standardize variable-length DICOM MRI volumes into K equidistant slice slabs."""

    def __init__(self, num_slices: int = 16) -> None:
        if num_slices < 1:
            raise ValueError("num_slices must be >= 1.")
        self.num_slices = num_slices

    def sample_indices(self, depth: int) -> np.ndarray:
        if depth < 1:
            raise ValueError("Volume depth must be >= 1.")
        return np.linspace(0, depth - 1, self.num_slices, dtype=np.int64)

    def __call__(self, volume: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Sample (D, ...) along axis 0 into (K, ...)."""
        idx = self.sample_indices(volume.shape[0])
        if isinstance(volume, torch.Tensor):
            return volume[torch.as_tensor(idx, device=volume.device)]
        return volume[idx]


class AttentionSliceAggregator(nn.Module):
    """Multi-head gated attention pooling across K=16 volumetric MRI slice embeddings."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, slice_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool (B, K, D) slice embeddings -> (study_embedding (B, D), weights (B, K))."""
        contextual, _ = self.attn(slice_tokens, slice_tokens, slice_tokens)
        tokens = self.norm(slice_tokens + contextual)
        weights = torch.softmax(self.gate(tokens).squeeze(-1), dim=1)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class _ConvFeatureEncoder(nn.Module):
    """Lightweight 2D convolutional encoder fallback for local CPU/unit testing."""

    def __init__(self, in_channels: int = 1, feat_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, feat_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(feat_dim),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)


class DualBackboneKneeClassifier(nn.Module):
    """Dual-stream slice encoder + AttentionSliceAggregator predicting 12 RSNA knee pathologies."""

    def __init__(
        self,
        num_classes: int = 12,
        in_channels: int = 1,
        global_dim: int = 128,
        local_dim: int = 128,
        fusion_dim: int = 256,
        global_backbone: nn.Module | None = None,
        local_backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.global_backbone = global_backbone or _ConvFeatureEncoder(in_channels, global_dim)
        self.local_backbone = local_backbone or _ConvFeatureEncoder(in_channels, local_dim)
        self.proj = nn.Linear(global_dim + local_dim, fusion_dim)
        self.aggregator = AttentionSliceAggregator(embed_dim=fusion_dim, num_heads=4)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, slabs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward (B, K, C, H, W) -> (logits (B, 12), slice_attention (B, K))."""
        bsz, num_slices, ch, h, w = slabs.shape
        flat = slabs.view(bsz * num_slices, ch, h, w)
        f_global = self.global_backbone(flat)
        f_local = self.local_backbone(flat)
        fused = torch.relu(self.proj(torch.cat([f_global, f_local], dim=-1))).view(bsz, num_slices, -1)
        study_vec, attn_weights = self.aggregator(fused)
        return self.classifier(study_vec), attn_weights
