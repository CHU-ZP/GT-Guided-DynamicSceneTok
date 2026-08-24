from __future__ import annotations

import math

import torch
from torch import nn


class FourierSceneTimeEmbedding(nn.Module):
    def __init__(
        self,
        output_dim: int,
        num_frequencies: int = 8,
        hidden_dim: int | None = None,
        zero_init_output: bool = False,
    ) -> None:
        super().__init__()
        if num_frequencies < 1:
            raise ValueError("num_frequencies must be positive")

        hidden_dim = hidden_dim or output_dim
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(1 + 2 * num_frequencies, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        if zero_init_output:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, scene_time: torch.Tensor) -> torch.Tensor:
        scene_time = scene_time.float()
        angles = 2.0 * math.pi * scene_time[..., None] * self.frequencies
        features = torch.cat(
            (scene_time[..., None], angles.sin(), angles.cos()), dim=-1
        )
        dtype = next(self.mlp.parameters()).dtype
        return self.mlp(features.to(dtype=dtype))
