from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


@dataclass(frozen=True)
class GradientStats:
    total: float
    average: float
    standard_deviation: float
    count: int


def gradient_stats(parameters: Iterable[nn.Parameter]) -> GradientStats:
    norms = [
        parameter.grad.detach().norm(2).item()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not norms:
        return GradientStats(0.0, 0.0, 0.0, 0)

    values = torch.tensor(norms)
    return GradientStats(
        total=sum(value**2 for value in norms) ** 0.5,
        average=values.mean().item(),
        standard_deviation=values.std().item() if len(norms) > 1 else 0.0,
        count=len(norms),
    )


def first_nonfinite_gradient(
    named_parameters: Iterable[tuple[str, nn.Parameter]],
) -> str | None:
    for name, parameter in named_parameters:
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            return name
    return None


def clear_gradients(parameters: Iterable[nn.Parameter]) -> None:
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.detach().zero_()
