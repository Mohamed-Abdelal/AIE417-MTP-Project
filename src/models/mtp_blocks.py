"""Shared lightweight position-wise MTP residual block.

Locked architectural contract (Phase 0 Patch 3):
  Both ``StandardMTPModel`` (Phase 1B) and ``ImprovedMTPModel`` / ``Seq-MTP``
  (Phase 2A) import and instantiate this exact ``MTPResidualBlock`` class.
  This guarantees:
    1. Strictly KV-cache-free auxiliary MTP heads during inference.
    2. Apples-to-apples parameter control in Phase 2 Ablation 1.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class MTPResidualBlock(nn.Module):
    """Position-wise pre-norm residual SiLU MLP block for future-token projection.

    Computes:
        ``h_out = RMSNorm_out(x + W_2 * SiLU(W_1 * RMSNorm_in(x)))``

    Args:
        hidden_size: Model hidden dimension ``d`` (``576`` for SmolLM2-135M).
        rms_norm_eps: Epsilon for RMSNorm stability (matches backbone config).
    """

    def __init__(self, hidden_size: int, rms_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.norm_in = nn.RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.norm_out = nn.RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02 / math.sqrt(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm_in(x)
        h = self.fc2(self.act(self.fc1(h)))
        return self.norm_out(residual + h)
