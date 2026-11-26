"""Unit tests for Phase 1A: shifted masked CE loss and BaseNTPModel parity."""

from __future__ import annotations

import torch
from transformers import LlamaConfig

from src.models.base_ntp import BaseNTPModel
from src.models.losses import compute_shifted_masked_ce


def _make_tiny_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )


def test_base_ntp_matches_hf_causal_lm_logits_and_loss() -> None:
    """Verify NO double-norm on Head 1: BaseNTPModel matches HF AutoModelForCausalLM."""
    torch.manual_seed(0)
    cfg = _make_tiny_config()
    wrapper = BaseNTPModel(from_config_only=True, config_override=cfg).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        out = wrapper(input_ids=input_ids, attention_mask=attention_mask, return_logits=True)
        hf_out = wrapper.model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)

    assert out.head1_logits is not None
    assert torch.allclose(out.head1_logits, hf_out.logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(out.loss, hf_out.loss.float(), atol=1e-6, rtol=1e-5)


def test_shifted_masked_ce_zeroes_padding_loss_and_gradient() -> None:
    """Verify padding positions contribute exact zero loss and zero gradient."""
    torch.manual_seed(1)
    logits = torch.randn(2, 8, 16, requires_grad=True)
    input_ids = torch.randint(0, 16, (2, 8))
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    loss, n_valid = compute_shifted_masked_ce(logits, input_ids, offset=1, attention_mask=attention_mask)
    # Row 0 has 5 valid tokens -> 4 valid (t, t+1) pairs; Row 1 has 8 valid tokens -> 7 pairs
    assert int(n_valid.item()) == 4 + 7
    loss.backward()

    assert logits.grad is not None
    # Positions >= 4 in row 0 must have zero grad (pos 4's target pos 5 is masked!)
    assert torch.all(logits.grad[0, 4:, :] == 0.0)
    # Last position (pos 7) in row 1 has no t+1 target -> zero grad
    assert torch.all(logits.grad[1, 7:, :] == 0.0)
    # Valid positions must have non-zero finite gradients
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, :4, :].abs().sum() > 0
    assert logits.grad[1, :7, :].abs().sum() > 0
