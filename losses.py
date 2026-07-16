"""Differentiable objectives for reconstruction and pathology heatmap supervision."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def ssim_loss(prediction: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
    """Return ``1 - SSIM`` averaged across a batch of normalized grayscale images."""
    if prediction.shape != target.shape:
        raise ValueError(f"SSIM inputs must have matching shapes, got {prediction.shape} and {target.shape}")
    if prediction.ndim != 4:
        raise ValueError(f"SSIM expects [B, C, H, W] inputs, got {prediction.ndim} dimensions")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    channels = prediction.shape[1]
    window = torch.ones(
        (channels, 1, window_size, window_size), device=prediction.device, dtype=prediction.dtype
    ) / float(window_size**2)
    padding = window_size // 2
    mean_x = F.conv2d(prediction, window, padding=padding, groups=channels)
    mean_y = F.conv2d(target, window, padding=padding, groups=channels)
    sigma_x = (F.conv2d(prediction * prediction, window, padding=padding, groups=channels) - mean_x.square()).clamp_min(0)
    sigma_y = (F.conv2d(target * target, window, padding=padding, groups=channels) - mean_y.square()).clamp_min(0)
    sigma_xy = F.conv2d(prediction * target, window, padding=padding, groups=channels) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mean_x * mean_y + c1) * (2 * sigma_xy + c2)) / (
        (mean_x.square() + mean_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1.0 - ssim.mean()


def dice_loss(prediction: Tensor, target: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Soft Dice loss for a predicted pathology probability heatmap."""
    if prediction.shape != target.shape:
        raise ValueError(f"Dice inputs must have matching shapes, got {prediction.shape} and {target.shape}")
    if prediction.ndim != 4:
        raise ValueError(f"Dice expects [B, C, H, W] inputs, got {prediction.ndim} dimensions")
    prediction = prediction.flatten(start_dim=1)
    target = target.flatten(start_dim=1)
    overlap = (prediction * target).sum(dim=1)
    score = (2.0 * overlap + epsilon) / (prediction.sum(dim=1) + target.sum(dim=1) + epsilon)
    return 1.0 - score.mean()


class MultiTaskLoss(nn.Module):
    """Composite objective: L1 + 0.5 * SSIM + Dice as specified for phase one."""

    def __init__(self, ssim_weight: float = 0.5) -> None:
        super().__init__()
        self.l1 = nn.L1Loss()
        self.ssim_weight = ssim_weight

    def forward(
        self,
        outputs: dict[str, Tensor],
        clean_target: Tensor,
        heatmap_target: Tensor,
    ) -> dict[str, Tensor]:
        """Calculate individual and total multi-task losses."""
        required_keys = {"denoised", "heatmap"}
        missing_keys = required_keys.difference(outputs)
        if missing_keys:
            raise KeyError(f"Model outputs missing required keys: {sorted(missing_keys)}")
        if outputs["denoised"].shape != clean_target.shape:
            raise ValueError(
                "Denoised output and clean target must match, got "
                f"{outputs['denoised'].shape} and {clean_target.shape}"
            )
        if outputs["heatmap"].shape != heatmap_target.shape:
            raise ValueError(
                "Heatmap output and heatmap target must match, got "
                f"{outputs['heatmap'].shape} and {heatmap_target.shape}"
            )
        l1 = self.l1(outputs["denoised"], clean_target)
        structural = ssim_loss(outputs["denoised"], clean_target)
        localization = dice_loss(outputs["heatmap"], heatmap_target)
        total = l1 + self.ssim_weight * structural + localization
        return {
            "l1": l1,
            "ssim": structural,
            "denoise": l1 + self.ssim_weight * structural,
            "localization": localization,
            "total": total,
        }
