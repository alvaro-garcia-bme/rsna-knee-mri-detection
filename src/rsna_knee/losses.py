"""Loss functions for severe multi-label imbalance and partially labeled MRI cohorts."""

from __future__ import annotations

import torch
import torch.nn as nn


class AsymmetricFocalLoss(nn.Module):
    """Asymmetric Focal Loss (ASL) mitigating severe pathology prevalence imbalance."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        xs_pos = probs
        xs_neg = 1.0 - probs

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            loss = loss * torch.pow(1.0 - pt, one_sided_gamma)

        return -loss.mean()


class MaskedMultiLabelBCE(nn.Module):
    """Binary cross-entropy with optional NaN/weak-label observation mask."""

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = self.bce(logits, targets)
        if mask is None:
            return loss.mean()
        valid = mask.to(dtype=loss.dtype)
        return (loss * valid).sum() / valid.sum().clamp(min=1.0)
