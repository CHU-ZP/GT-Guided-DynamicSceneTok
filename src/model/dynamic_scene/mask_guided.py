from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..diagonal_gaussian import DiagonalGaussianDistribution
from ..types import CameraInputs, CompressorInputs
from .config import MaskGuidedDynamicSceneCfg
from .grouping import (
    build_group_indices,
    gather_groups,
    gather_views,
    resolve_time_index,
)
from .time import FourierSceneTimeEmbedding

TokenOutput = torch.Tensor | DiagonalGaussianDistribution


@dataclass
class MaskGuidedEncoding:
    tokens: TokenOutput
    static_tokens: torch.Tensor
    dynamic_tokens: torch.Tensor
    auxiliary_losses: dict[str, torch.Tensor]


def _token_value(tokens: TokenOutput) -> torch.Tensor:
    return tokens.mean if isinstance(tokens, DiagonalGaussianDistribution) else tokens


def _combine_tokens(static: TokenOutput, dynamic: TokenOutput) -> TokenOutput:
    static_is_distribution = isinstance(static, DiagonalGaussianDistribution)
    dynamic_is_distribution = isinstance(dynamic, DiagonalGaussianDistribution)
    if static_is_distribution != dynamic_is_distribution:
        raise TypeError("Static and dynamic token projections must use the same type")
    if static_is_distribution:
        parameters = torch.cat([static.parameters, dynamic.parameters], dim=1)
        return DiagonalGaussianDistribution(parameters)
    return torch.cat([static, dynamic], dim=1)


def _flatten_time_tokens(
    tokens: TokenOutput,
    *,
    batch_size: int,
    num_groups: int,
) -> TokenOutput:
    if isinstance(tokens, DiagonalGaussianDistribution):
        parameters = rearrange(
            tokens.parameters,
            "(b t) n d -> b (t n) d",
            b=batch_size,
            t=num_groups,
        )
        return DiagonalGaussianDistribution(parameters)
    return rearrange(
        tokens,
        "(b t) n d -> b (t n) d",
        b=batch_size,
        t=num_groups,
    )


class MaskGuidedDynamicSceneConditioner(nn.Module):
    """Encode GT-masked context views as fixed-budget static/dynamic tokens."""

    def __init__(self, cfg: MaskGuidedDynamicSceneCfg, query_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.static_type_embedding = nn.Parameter(torch.zeros(1, 1, query_dim))
        self.dynamic_type_embedding = nn.Parameter(torch.empty(1, 1, query_dim))
        nn.init.normal_(self.dynamic_type_embedding, std=0.02)
        self.time_embedding = FourierSceneTimeEmbedding(
            output_dim=query_dim,
            num_frequencies=cfg.time_num_frequencies,
        )

    @property
    def num_scene_tokens(self) -> int:
        return self.cfg.total_tokens

    def _query_banks(self, compressor: Any) -> tuple[torch.Tensor, torch.Tensor]:
        required = self.cfg.num_static_tokens + self.cfg.dynamic_tokens_per_group
        available = compressor.scene_tokens.shape[1]
        if required > available:
            raise ValueError(
                f"GT-guided DynamicSceneTok needs {required} compressor queries, but only "
                f"{available} are available"
            )

        static_end = self.cfg.num_static_tokens
        dynamic_end = static_end + self.cfg.dynamic_tokens_per_group
        static = compressor.scene_tokens[:, :static_end] + self.static_type_embedding
        dynamic = (
            compressor.scene_tokens[:, static_end:dynamic_end]
            + self.dynamic_type_embedding
        )
        return static, dynamic

    @staticmethod
    def _motion_mask(inputs: CompressorInputs) -> torch.Tensor:
        if inputs.gt_motion_mask is None:
            raise ValueError("GT-guided DynamicSceneTok requires gt_motion_mask")

        mask = inputs.gt_motion_mask
        if mask.ndim == 4:
            mask = mask[:, :, None]
        if mask.ndim != 5 or mask.shape[:2] != inputs.view.shape[:2]:
            raise ValueError(
                "gt_motion_mask must match the batch and view axes of the input"
            )

        batch, views, _, height, width = inputs.view.shape
        flat = rearrange(mask.float(), "b v c h w -> (b v) c h w")
        flat = F.interpolate(flat, size=(height, width), mode="nearest")
        return rearrange(flat, "(b v) c h w -> b v c h w", b=batch, v=views)

    @staticmethod
    def _grouped_camera(pose: CameraInputs, indices: torch.Tensor) -> CameraInputs:
        return CameraInputs(
            extrinsics=rearrange(
                gather_groups(pose.extrinsics, indices),
                "b t v i j -> (b t) v i j",
            ),
            intrinsics=rearrange(
                gather_groups(pose.intrinsics, indices),
                "b t v i j -> (b t) v i j",
            ),
        )

    @staticmethod
    def _subset_inputs(
        inputs: CompressorInputs,
        indices: torch.Tensor,
    ) -> CompressorInputs:
        return CompressorInputs(
            view=gather_views(inputs.view, indices),
            pose=CameraInputs(
                extrinsics=gather_views(inputs.pose.extrinsics, indices),
                intrinsics=gather_views(inputs.pose.intrinsics, indices),
            ),
        )

    def _encode_dynamic(
        self,
        compressor: Any,
        dynamic_view: torch.Tensor,
        inputs: CompressorInputs,
        dynamic_queries: torch.Tensor,
    ) -> tuple[TokenOutput, torch.Tensor, torch.Tensor]:
        num_groups = self.cfg.num_context_time_groups
        time_index = resolve_time_index(
            scene_time=inputs.scene_time,
            time_index=inputs.time_index,
            num_groups=num_groups,
            batch_views=inputs.view.shape[:2],
            device=inputs.view.device,
        )
        group_indices = build_group_indices(time_index, num_groups)
        grouped_view = gather_groups(dynamic_view, group_indices)
        grouped_time = gather_groups(inputs.scene_time, group_indices)
        batch_size = inputs.view.shape[0]

        dynamic_inputs = CompressorInputs(
            view=rearrange(grouped_view, "b t v c h w -> (b t) v c h w"),
            pose=self._grouped_camera(inputs.pose, group_indices),
        )
        feature_condition = self.time_embedding(
            rearrange(grouped_time, "b t v -> (b t) v")
        ).to(inputs.view.dtype)
        output, _ = compressor._forward(
            inputs=dynamic_inputs,
            query_tokens=dynamic_queries,
            feature_condition=feature_condition,
        )
        values = rearrange(
            _token_value(output),
            "(b t) n d -> b t n d",
            b=batch_size,
            t=num_groups,
        )
        return (
            _flatten_time_tokens(
                output,
                batch_size=batch_size,
                num_groups=num_groups,
            ),
            values,
            group_indices,
        )

    def _static_consistency(
        self,
        compressor: Any,
        static_inputs: CompressorInputs,
        static_queries: torch.Tensor,
        group_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        num_groups = self.cfg.num_context_time_groups
        if self.cfg.static_consistency_weight <= 0 or num_groups < 2:
            return None

        pair_count = num_groups // 2
        first = group_indices[:, 0 : 2 * pair_count : 2].flatten(1)
        second = group_indices[:, 1 : 2 * pair_count : 2].flatten(1)
        first_output, _ = compressor._forward(
            inputs=self._subset_inputs(static_inputs, first),
            query_tokens=static_queries,
        )
        second_output, _ = compressor._forward(
            inputs=self._subset_inputs(static_inputs, second),
            query_tokens=static_queries,
        )
        first_value = F.normalize(_token_value(first_output), dim=-1)
        second_value = F.normalize(_token_value(second_output), dim=-1)
        return F.mse_loss(first_value, second_value)

    def _auxiliary_losses(
        self,
        *,
        compressor: Any,
        static_inputs: CompressorInputs,
        static_queries: torch.Tensor,
        dynamic_values: torch.Tensor,
        group_indices: torch.Tensor,
        motion_mask: torch.Tensor,
        enabled: bool,
    ) -> dict[str, torch.Tensor]:
        losses = {"motion_fraction": motion_mask.mean().detach()}
        if not enabled:
            return losses

        if self.cfg.temporal_smoothness_weight > 0 and dynamic_values.shape[1] >= 3:
            acceleration = (
                dynamic_values[:, 2:]
                - 2 * dynamic_values[:, 1:-1]
                + dynamic_values[:, :-2]
            )
            losses["temporal_smoothness"] = F.smooth_l1_loss(
                acceleration,
                torch.zeros_like(acceleration),
            )

        consistency = self._static_consistency(
            compressor,
            static_inputs,
            static_queries,
            group_indices,
        )
        if consistency is not None:
            losses["static_consistency"] = consistency
        return losses

    def forward(
        self,
        compressor: Any,
        inputs: CompressorInputs,
        compute_auxiliary: bool = True,
    ) -> MaskGuidedEncoding:
        if inputs.scene_time is None:
            raise ValueError(
                "GT-guided DynamicSceneTok requires normalized context scene_time"
            )

        motion_mask = self._motion_mask(inputs)
        mask = motion_mask.to(dtype=inputs.view.dtype)
        static_queries, dynamic_queries = self._query_banks(compressor)
        static_inputs = CompressorInputs(
            view=inputs.view * (1 - mask),
            pose=inputs.pose,
        )
        static_output, _ = compressor._forward(
            inputs=static_inputs,
            query_tokens=static_queries,
        )
        dynamic_output, dynamic_values, group_indices = self._encode_dynamic(
            compressor,
            inputs.view * mask,
            inputs,
            dynamic_queries,
        )
        auxiliary_losses = self._auxiliary_losses(
            compressor=compressor,
            static_inputs=static_inputs,
            static_queries=static_queries,
            dynamic_values=dynamic_values,
            group_indices=group_indices,
            motion_mask=motion_mask,
            enabled=compute_auxiliary,
        )
        return MaskGuidedEncoding(
            tokens=_combine_tokens(static_output, dynamic_output),
            static_tokens=_token_value(static_output),
            dynamic_tokens=dynamic_values,
            auxiliary_losses=auxiliary_losses,
        )

    def apply_dynamic_dropout(
        self,
        tokens: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dropped = torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        if not training or self.cfg.dynamic_dropout_prob <= 0:
            return tokens, dropped

        dropped = torch.rand(tokens.shape[0], device=tokens.device) < (
            self.cfg.dynamic_dropout_prob
        )
        if dropped.any():
            tokens = tokens.clone()
            tokens[dropped, self.cfg.num_static_tokens :] = 0
        return tokens, dropped
