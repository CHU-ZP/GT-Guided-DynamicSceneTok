import unittest
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from src.config import load_typed_root_config
from src.model.dynamic_scene.time import FourierSceneTimeEmbedding


class PhysInOneExperimentConfigTest(unittest.TestCase):
    def test_controlled_configs_have_equal_token_budgets(self):
        config_dir = Path(__file__).parents[1] / "config"
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            base = compose(
                config_name="main",
                overrides=["+experiment=physinone_scenetok_base"],
            )
            gt_guided = compose(
                config_name="main",
                overrides=["+experiment=gt_guided_dynamic_scenetok_physinone"],
            )
            time_only = compose(
                config_name="main",
                overrides=["+experiment=time_scenetok_physinone"],
            )
            time_region = compose(
                config_name="main",
                overrides=["+experiment=time_scenetok_region_loss_physinone"],
            )

        self.assertEqual(gt_guided.dataset.view_sampler.num_context_views, 16)
        self.assertEqual(gt_guided.dataset.view_sampler.num_target_views, 8)
        self.assertEqual(base.model.compressor.num_scene_tokens, 1024)
        self.assertEqual(gt_guided.model.compressor.num_scene_tokens, 1024)
        self.assertEqual(time_only.model.compressor.num_scene_tokens, 1024)
        self.assertEqual(time_region.model.compressor.num_scene_tokens, 1024)
        self.assertEqual(
            gt_guided.model.mask_guided_dynamic_scene.num_static_tokens
            + gt_guided.model.mask_guided_dynamic_scene.num_dynamic_tokens,
            1024,
        )
        self.assertTrue(gt_guided.model.mask_guided_dynamic_scene.enabled)
        self.assertFalse(time_only.model.mask_guided_dynamic_scene.enabled)
        self.assertFalse(time_region.model.mask_guided_dynamic_scene.enabled)
        self.assertFalse(gt_guided.model.compressor.scene_time_conditioning)
        self.assertFalse(base.model.compressor.scene_time_conditioning)
        self.assertFalse(base.model.denoiser.scene_time_conditioning)
        self.assertTrue(time_only.model.compressor.scene_time_conditioning)
        self.assertTrue(time_region.model.compressor.scene_time_conditioning)
        self.assertTrue(gt_guided.model.denoiser.scene_time_conditioning)
        self.assertTrue(time_only.model.denoiser.scene_time_conditioning)
        self.assertTrue(time_region.model.denoiser.scene_time_conditioning)
        self.assertTrue(time_region.model.region_loss.enabled)
        self.assertTrue(gt_guided.model.region_loss.enabled)
        self.assertFalse(time_only.model.region_loss.enabled)
        self.assertEqual(
            time_region.model.region_loss.foreground_weight,
            gt_guided.model.region_loss.foreground_weight,
        )
        self.assertTrue(gt_guided.freeze.compressor)
        self.assertTrue(time_only.freeze.compressor)
        self.assertIsNone(load_typed_root_config(gt_guided).dataset.root)
        self.assertIsNone(load_typed_root_config(time_only).dataset.root)
        self.assertIsNone(load_typed_root_config(time_region).dataset.root)

    def test_zero_initialized_time_adapter_preserves_checkpoint_behavior(self):
        adapter = FourierSceneTimeEmbedding(
            output_dim=12,
            num_frequencies=4,
            zero_init_output=True,
        )
        output = adapter(torch.linspace(0, 1, 5)[None])
        self.assertTrue(torch.equal(output, torch.zeros_like(output)))


if __name__ == "__main__":
    unittest.main()
