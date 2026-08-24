from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.model.diagonal_gaussian import DiagonalGaussianDistribution
from src.model.dynamic_scene import MaskGuidedDynamicSceneCfg
from src.model.dynamic_scene.mask_guided import MaskGuidedDynamicSceneConditioner
from src.model.types import CameraInputs, CompressorInputs


class FakeCompressor(nn.Module):
    def __init__(
        self, query_dim: int = 6, output_dim: int = 4, projection: str = "simple"
    ) -> None:
        super().__init__()
        self.scene_tokens = nn.Parameter(torch.randn(1, 12, query_dim))
        projected_dim = output_dim * 2 if projection == "kl" else output_dim
        self.projection = nn.Linear(query_dim, projected_dim)
        self.output_dim = output_dim
        self.cfg = SimpleNamespace(scene_token_projection=projection)

    def _forward(self, inputs, query_tokens=None, feature_condition=None):
        query_tokens = self.scene_tokens if query_tokens is None else query_tokens
        batch = inputs.view.shape[0]
        queries = query_tokens.expand(batch, -1, -1)
        image_signal = inputs.view.mean(dim=(1, 2, 3, 4))[:, None, None]
        if feature_condition is not None:
            time_signal = feature_condition.mean(dim=1, keepdim=True)
        else:
            time_signal = torch.zeros(
                (batch, 1, queries.shape[-1]), dtype=queries.dtype
            )
        output = self.projection(queries + image_signal + time_signal)
        if self.cfg.scene_token_projection == "kl":
            output = DiagonalGaussianDistribution(output)
        return output, None


class MaskGuidedDynamicSceneConditionerTest(unittest.TestCase):
    def make_inputs(self) -> CompressorInputs:
        batch, views = 2, 4
        view = torch.rand(batch, views, 3, 8, 8)
        gt_motion_mask = torch.zeros(batch, views, 1, 8, 8)
        gt_motion_mask[..., 2:6, 2:6] = 1
        extrinsics = torch.eye(4)[None, None].repeat(batch, views, 1, 1)
        intrinsics = torch.eye(3)[None, None].repeat(batch, views, 1, 1)
        return CompressorInputs(
            view=view,
            pose=CameraInputs(extrinsics=extrinsics, intrinsics=intrinsics),
            gt_motion_mask=gt_motion_mask,
            scene_time=torch.tensor([[0.1, 0.1, 0.8, 0.8]]).repeat(batch, 1),
            time_index=torch.tensor([[0, 0, 1, 1]]).repeat(batch, 1),
        )

    def test_fixed_budget_and_time_grouping(self):
        compressor = FakeCompressor()
        cfg = MaskGuidedDynamicSceneCfg(
            enabled=True,
            num_static_tokens=4,
            num_dynamic_tokens=4,
            num_context_time_groups=2,
            static_consistency_weight=0.1,
        )
        conditioner = MaskGuidedDynamicSceneConditioner(cfg, query_dim=6)
        encoding = conditioner(compressor, self.make_inputs())

        self.assertEqual(encoding.tokens.shape, (2, 8, 4))
        self.assertEqual(encoding.static_tokens.shape, (2, 4, 4))
        self.assertEqual(encoding.dynamic_tokens.shape, (2, 2, 2, 4))
        self.assertIn("static_consistency", encoding.auxiliary_losses)
        self.assertFalse(
            torch.allclose(encoding.dynamic_tokens[:, 0], encoding.dynamic_tokens[:, 1])
        )

    def test_dynamic_dropout_preserves_static_tokens(self):
        cfg = MaskGuidedDynamicSceneCfg(
            enabled=True,
            num_static_tokens=4,
            num_dynamic_tokens=4,
            num_context_time_groups=2,
            dynamic_dropout_prob=1.0,
        )
        conditioner = MaskGuidedDynamicSceneConditioner(cfg, query_dim=6)
        tokens = torch.randn(2, 8, 4)
        dropped_tokens, dropped = conditioner.apply_dynamic_dropout(
            tokens, training=True
        )
        self.assertTrue(dropped.all())
        self.assertTrue(torch.equal(dropped_tokens[:, :4], tokens[:, :4]))
        self.assertEqual(dropped_tokens[:, 4:].abs().sum().item(), 0.0)

    def test_kl_projection_combines_distributions(self):
        compressor = FakeCompressor(projection="kl")
        cfg = MaskGuidedDynamicSceneCfg(
            enabled=True,
            num_static_tokens=4,
            num_dynamic_tokens=4,
            num_context_time_groups=2,
        )
        conditioner = MaskGuidedDynamicSceneConditioner(cfg, query_dim=6)
        encoding = conditioner(compressor, self.make_inputs())
        self.assertIsInstance(encoding.tokens, DiagonalGaussianDistribution)
        self.assertEqual(encoding.tokens.mean.shape, (2, 8, 4))
        self.assertEqual(encoding.tokens.sample().shape, (2, 8, 4))

    def test_gt_motion_mask_is_required(self):
        compressor = FakeCompressor()
        cfg = MaskGuidedDynamicSceneCfg(
            enabled=True,
            num_static_tokens=4,
            num_dynamic_tokens=4,
            num_context_time_groups=2,
        )
        conditioner = MaskGuidedDynamicSceneConditioner(cfg, query_dim=6)
        inputs = self.make_inputs()
        inputs.gt_motion_mask = None
        with self.assertRaisesRegex(ValueError, "requires gt_motion_mask"):
            conditioner(compressor, inputs)


if __name__ == "__main__":
    unittest.main()
