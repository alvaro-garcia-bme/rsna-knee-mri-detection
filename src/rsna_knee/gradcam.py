"""2D Grad-CAM attribution for slice-level knee MRI pathology localization."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM2D:
    """Compute spatial Grad-CAM heatmaps on 2D MRI slice encoders."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        self.gradients = grad_out[0]

    def generate(self, slabs: torch.Tensor, class_idx: int, slice_idx: int = 0) -> np.ndarray:
        """Return normalized [0, 1] spatial heatmap of shape (H, W) for a target slice."""
        self.model.eval()
        self.model.zero_grad()

        logits, _ = self.model(slabs)
        logits[0, class_idx].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Target layer hooks did not capture activations and gradients.")

        act = self.activations[slice_idx : slice_idx + 1]
        grad = self.gradients[slice_idx : slice_idx + 1]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=slabs.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam_up.squeeze().detach().cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()
