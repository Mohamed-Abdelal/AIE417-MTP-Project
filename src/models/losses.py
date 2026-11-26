"""Mathematically explicit shifted-target & valid-position masked cross-entropy.

Shared across Base NTP, Standard MTP, and Improved MTP (Seq-MTP) to guarantee
exact loss-definition parity and zero gradient leakage from masked/tail tokens.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_shifted_masked_ce(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    offset: int,
    attention_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked cross-entropy for predicting token ``t + offset`` from ``t``.

    For a sequence of length ``L`` and future offset ``i >= 1``:
      - Logit slice:  ``logits[:, : L - i, :]``  (source positions ``t = 0 .. L - 1 - i``)
      - Target slice: ``input_ids[:, i :]``      (target positions ``t + i = i .. L - 1``)
      - Valid mask:   ``v_{b,t}^{(i)} = m_{b,t} * m_{b,t+i}``
        so BOTH padding sources and padding targets (as well as tail positions
        ``t + i >= L``) are strictly excluded via ``ignore_index = -100`` and
        contribute exact zero loss and zero gradient.

    Args:
        logits: Tensor of shape ``[B, L, V]`` (or already truncated to ``[B, L - offset, V]``).
        input_ids: Integer token IDs of shape ``[B, L]``.
        offset: Positive integer prediction offset ``i >= 1`` (``1`` for standard NTP).
        attention_mask: Optional binary mask of shape ``[B, L]`` (``1`` valid, ``0`` pad).

    Returns:
        Tuple ``(mean_loss, num_valid_tokens)`` where ``mean_loss`` is a scalar float32
        tensor (0.0 if zero valid positions exist) and ``num_valid_tokens`` is an int64
        scalar tensor counting all valid ``(b, t)`` pairs.
    """
    if offset < 1:
        raise ValueError(f"offset must be >= 1, got {offset}")

    seq_len = input_ids.size(1)
    valid_len = seq_len - offset
    if valid_len <= 0:
        zero = logits.sum() * 0.0
        return zero.float(), torch.tensor(0, dtype=torch.long, device=logits.device)

    shift_logits = logits[:, :valid_len, :]
    shift_targets = input_ids[:, offset:]

    if attention_mask is not None:
        src_mask = attention_mask[:, :valid_len].bool()
        tgt_mask = attention_mask[:, offset:].bool()
        valid_mask = src_mask & tgt_mask
    else:
        valid_mask = torch.ones_like(shift_targets, dtype=torch.bool)

    num_valid = valid_mask.sum()
    masked_targets = shift_targets.masked_fill(~valid_mask, -100)

    # Cast logits to fp32 for numerically stable cross-entropy across bf16/fp16/fp32.
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        masked_targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    denom = num_valid.clamp_min(1).to(loss_sum.dtype)
    mean_loss = loss_sum / denom
    return mean_loss, num_valid.to(torch.long)
