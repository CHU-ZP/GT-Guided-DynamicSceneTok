from __future__ import annotations

import torch


def resolve_time_index(
    *,
    scene_time: torch.Tensor | None,
    time_index: torch.Tensor | None,
    num_groups: int,
    batch_views: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    if time_index is not None:
        resolved = time_index.to(device=device, dtype=torch.long)
    elif num_groups == 1:
        resolved = torch.zeros(batch_views, device=device, dtype=torch.long)
    elif scene_time is not None:
        rows = []
        for times in scene_time:
            unique, inverse = torch.unique(times, sorted=True, return_inverse=True)
            if unique.numel() != num_groups:
                raise ValueError(
                    f"Expected {num_groups} context timestamps, found {unique.numel()}"
                )
            rows.append(inverse)
        resolved = torch.stack(rows).to(device=device)
    else:
        raise ValueError("Time grouping requires time_index or scene_time")

    if tuple(resolved.shape) != batch_views:
        raise ValueError(
            f"time_index must have shape {batch_views}, got {tuple(resolved.shape)}"
        )
    if resolved.min() < 0 or resolved.max() >= num_groups:
        raise ValueError(f"time_index values must be in [0, {num_groups - 1}]")
    return resolved


def build_group_indices(time_index: torch.Tensor, num_groups: int) -> torch.Tensor:
    grouped: list[torch.Tensor] = []
    views_per_group: int | None = None

    for row in time_index:
        row_groups = []
        for group_id in range(num_groups):
            indices = torch.where(row == group_id)[0]
            if indices.numel() == 0:
                raise ValueError(f"time_index is missing group {group_id}")
            if views_per_group is None:
                views_per_group = indices.numel()
            elif indices.numel() != views_per_group:
                raise ValueError(
                    "Each time group must contain the same number of views"
                )
            row_groups.append(indices)
        grouped.append(torch.stack(row_groups))

    return torch.stack(grouped)


def gather_groups(value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if value.shape[0] != indices.shape[0]:
        raise ValueError("Value and index batch dimensions must match")
    batch = torch.arange(value.shape[0], device=value.device)[:, None, None]
    return value[batch, indices]


def gather_views(value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if value.shape[0] != indices.shape[0]:
        raise ValueError("Value and index batch dimensions must match")
    batch = torch.arange(value.shape[0], device=value.device)[:, None]
    return value[batch, indices]
