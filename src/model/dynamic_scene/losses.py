from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange


@dataclass(frozen=True)
class RegionLoss:
    value: torch.Tensor
    foreground: torch.Tensor
    background: torch.Tensor


def resize_motion_mask(
    mask: torch.Tensor,
    target_shape: tuple[int, int, int],
) -> torch.Tensor:
    if mask.ndim == 4:
        mask = mask[:, :, None]
    if mask.ndim != 5:
        raise ValueError("Motion mask must have four or five dimensions")

    mask = rearrange(mask.float(), "b v c h w -> b c v h w")
    mask = F.adaptive_avg_pool3d(mask, target_shape)
    return rearrange(mask, "b c v h w -> b v c h w").clamp_(0, 1)


def balanced_region_loss(
    element_loss: torch.Tensor,
    motion_mask: torch.Tensor,
    *,
    foreground_weight: float,
    background_weight: float,
    dropped_dynamic: torch.Tensor | None = None,
) -> RegionLoss:
    mask = resize_motion_mask(
        motion_mask,
        (element_loss.shape[1], element_loss.shape[-2], element_loss.shape[-1]),
    ).to(device=element_loss.device, dtype=element_loss.dtype)
    pixel_loss = element_loss.mean(dim=2, keepdim=True)
    reduce_dims = (1, 2, 3, 4)

    foreground_pixels = mask.sum(reduce_dims)
    foreground = (pixel_loss * mask).sum(reduce_dims) / foreground_pixels.clamp_min(1.0)
    background_mask = 1.0 - mask
    background_pixels = background_mask.sum(reduce_dims)
    background = (pixel_loss * background_mask).sum(
        reduce_dims
    ) / background_pixels.clamp_min(1.0)

    foreground_weights = torch.full_like(foreground, foreground_weight) * (
        foreground_pixels > 0
    )
    if dropped_dynamic is not None:
        foreground_weights *= (~dropped_dynamic).to(element_loss.dtype)
    background_weights = torch.full_like(background, background_weight) * (
        background_pixels > 0
    )

    denominator = (background_weights + foreground_weights).clamp_min(1e-6)
    value = (
        background_weights * background + foreground_weights * foreground
    ) / denominator
    return RegionLoss(value=value, foreground=foreground, background=background)
