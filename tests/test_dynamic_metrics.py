import unittest

import torch

from src.evaluation.dynamic_metrics import (
    align_motion_mask,
    masked_image_pair,
    masked_psnr,
    static_token_cosine_distance,
)


class DynamicMetricsTest(unittest.TestCase):
    def test_masked_psnr_and_token_distance(self):
        target = torch.zeros(1, 1, 3, 2, 2)
        prediction = target.clone()
        prediction[..., 0, 0] = 1
        mask = torch.zeros(1, 1, 1, 2, 2)
        mask[..., 0, 0] = 1
        self.assertAlmostEqual(masked_psnr(prediction, target, mask).item(), 0.0)

        tokens = torch.randn(2, 4, 8)
        self.assertLess(static_token_cosine_distance(tokens, tokens).abs().item(), 1e-6)

    def test_mask_alignment_and_region_pair(self):
        prediction = torch.ones(2, 3, 4, 4)
        target = torch.zeros_like(prediction)
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]]).repeat(2, 1, 1, 1)
        aligned = align_motion_mask(mask, prediction)
        masked_prediction, masked_target, valid = masked_image_pair(
            prediction,
            target,
            aligned,
        )
        self.assertEqual(aligned.shape, (2, 1, 4, 4))
        self.assertTrue(valid.all())
        self.assertGreater(masked_prediction.sum().item(), 0)
        self.assertEqual(masked_target.sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
