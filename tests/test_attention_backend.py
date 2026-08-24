import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from src.model import attention_backend


class AttentionBackendTest(unittest.TestCase):
    def test_attention_matches_pytorch_layout_conversion(self) -> None:
        torch.manual_seed(0)
        query = torch.randn(2, 5, 3, 4, requires_grad=True)
        key = torch.randn(2, 7, 3, 4, requires_grad=True)
        value = torch.randn(2, 7, 3, 4, requires_grad=True)

        with patch.object(attention_backend, "_flash_attn_func", None):
            actual = attention_backend.flash_attn_func(query, key, value)
        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
        ).transpose(1, 2)

        self.assertEqual(actual.shape, query.shape)
        torch.testing.assert_close(actual, expected)

        actual.sum().backward()
        self.assertIsNotNone(query.grad)


if __name__ == "__main__":
    unittest.main()
