"""Attention backend with an optional FlashAttention acceleration path."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except (ImportError, OSError):
    _flash_attn_func = None


FLASH_ATTENTION_AVAILABLE = _flash_attn_func is not None


def flash_attn_func(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    causal: bool = False,
) -> torch.Tensor:
    """Apply attention to tensors shaped ``[batch, sequence, heads, dim]``."""

    if _flash_attn_func is not None:
        return _flash_attn_func(
            query,
            key,
            value,
            dropout_p=dropout_p,
            causal=causal,
        )

    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=dropout_p,
        is_causal=causal,
    )
    return output.transpose(1, 2)
