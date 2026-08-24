from __future__ import annotations

import torch
import torch.nn.functional as F


def align_motion_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Resize a one-channel motion mask to an image or video tensor."""

    if mask.ndim == reference.ndim - 1:
        mask = mask.unsqueeze(-3)
    if mask.ndim != reference.ndim:
        raise ValueError("Motion mask and reference must have compatible dimensions")
    if mask.shape[:-3] != reference.shape[:-3] or mask.shape[-3] != 1:
        raise ValueError("Motion mask must match reference leading dimensions")

    leading_shape = mask.shape[:-3]
    flat = mask.reshape(-1, 1, *mask.shape[-2:]).float()
    flat = F.interpolate(flat, size=reference.shape[-2:], mode="nearest")
    return flat.reshape(*leading_shape, 1, *reference.shape[-2:]).clamp_(0, 1)


def masked_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    max_value: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute per-example PSNR restricted to a foreground/background mask."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    prediction = prediction.clamp(0, max_value)
    target = target.clamp(0, max_value)
    mask = align_motion_mask(mask, prediction).to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    mask = mask.expand_as(prediction)
    squared_error = (prediction - target).square() * mask
    reduce_dims = tuple(range(1, prediction.ndim))
    pixels = mask.sum(reduce_dims)
    mse = squared_error.sum(reduce_dims) / pixels.clamp_min(1.0)
    psnr = 10.0 * torch.log10((max_value**2) / mse.clamp_min(eps))
    return torch.where(pixels > 0, psnr, torch.full_like(psnr, torch.nan))


def masked_image_pair(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask an image pair for region LPIPS and return valid sample indices."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    mask = align_motion_mask(mask, prediction).to(
        device=prediction.device,
        dtype=prediction.dtype,
    )
    valid = mask.flatten(1).sum(dim=1) > 0
    return prediction * mask, target * mask, valid


def static_token_cosine_distance(
    first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """Slot-aligned static-token invariance metric for fixed SceneTok queries."""

    if first.shape != second.shape:
        raise ValueError("Static token sets must have identical shapes")
    first = torch.nn.functional.normalize(first, dim=-1)
    second = torch.nn.functional.normalize(second, dim=-1)
    return (1.0 - (first * second).sum(dim=-1)).mean()
