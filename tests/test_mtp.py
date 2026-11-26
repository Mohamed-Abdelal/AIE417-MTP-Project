"""Mandatory Phase 1B Verification Suite for Standard Multi-Token Prediction (MTP).

Verifies all project specification requirements:
  1. Exact target shifting alignment for every head i in {1, 2, 3, 4} (head i -> x_{t+i}).
  2. Valid-position masking for BOTH sequence tail positions (t + i >= L) AND
     arbitrary attention_mask padding (confirming masked tokens contribute exact
     0.0 loss and exact 0.0 gradient).
  3. Non-zero, finite gradient flow through the shared backbone and all k MTP heads,
     plus exact equivalence between memory-checkpointed and uncheckpointed head loss.
  4. Numerical parity: StandardMTPModel with weights [1.0, 0.0, 0.0, 0.0] (and k=1)
     produces identical Head-1 logits, loss, and backbone gradients to BaseNTPModel.
  5. Parameter accounting and optimizer LR-group separation.
"""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import LlamaConfig

from src.models.base_ntp import BaseNTPModel
from src.models.losses import compute_shifted_masked_ce
from src.models.standard_mtp import StandardMTPModel


def _tiny_llama_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )


def test_shifted_target_alignment_all_four_heads() -> None:
    """Head i in {1, 2, 3, 4} must predict exact token x_{t + i} for t = 0 .. L - 1 - i."""
    B, L, V = 2, 10, 32
    torch.manual_seed(7)
    input_ids = torch.randint(0, V, (B, L))
    attention_mask = torch.ones((B, L), dtype=torch.long)

    for offset in (1, 2, 3, 4):
        # Construct oracle logits whose argmax at position t is exact target x_{t + offset}.
        oracle_logits = torch.full((B, L, V), -20.0)
        for b in range(B):
            for t in range(L - offset):
                oracle_logits[b, t, input_ids[b, t + offset]] = 20.0
            # Put deliberate garbage at tail positions t >= L - offset; must be ignored!
            for t in range(L - offset, L):
                oracle_logits[b, t, :] = 100.0

        loss, n_valid = compute_shifted_masked_ce(
            logits=oracle_logits,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
        )
        assert int(n_valid.item()) == B * (L - offset)
        assert float(loss.item()) < 1e-6, f"Oracle logits for head {offset} should have ~0 loss, got {loss.item()}"

        # Verify shifting by wrong offset produces large loss (proves alignment is exact).
        wrong_offset = 2 if offset == 1 else offset - 1
        wrong_loss, _ = compute_shifted_masked_ce(
            logits=oracle_logits,
            input_ids=input_ids,
            offset=wrong_offset,
            attention_mask=attention_mask,
        )
        assert float(wrong_loss.item()) > 10.0


def test_valid_position_masking_tail_and_padding_zero_loss_and_grad() -> None:
    """Both tail positions (t + i >= L) and padded positions must yield exact 0 loss & 0 grad."""
    B, L, V = 2, 10, 24
    torch.manual_seed(11)
    input_ids = torch.randint(0, V, (B, L))
    # Row 0: 6 valid tokens (0..5), 4 right-padded tokens (6..9)
    # Row 1: internal masked token at index 4 + right pad at index 9
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 1, 1, 1, 1, 0],
        ],
        dtype=torch.long,
    )

    for offset in (1, 2, 3, 4):
        logits = torch.randn((B, L, V), requires_grad=True)
        loss, n_valid = compute_shifted_masked_ce(
            logits=logits,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
        )

        # Compute exact ground-truth valid mask manually: m[b, t] == 1 AND m[b, t + offset] == 1
        expected_valid = torch.zeros((B, L), dtype=torch.bool)
        for b in range(B):
            for t in range(L - offset):
                if attention_mask[b, t] == 1 and attention_mask[b, t + offset] == 1:
                    expected_valid[b, t] = True

        assert int(n_valid.item()) == int(expected_valid.sum().item())

        # Perturbing logits at ALL invalid positions (tail + padded) must change loss by exact 0.0!
        perturbed_logits = logits.detach().clone()
        perturbed_logits[~expected_valid] += 999.0
        loss_perturbed, n_valid_p = compute_shifted_masked_ce(
            logits=perturbed_logits,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
        )
        assert int(n_valid_p.item()) == int(n_valid.item())
        assert torch.allclose(loss, loss_perturbed, atol=0.0, rtol=0.0)

        # Backward check: every invalid position must receive exact 0.0 gradient.
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert torch.all(logits.grad[~expected_valid] == 0.0), (
            f"Non-zero gradient leaked to masked/tail positions for offset={offset}"
        )
        # Every valid position must receive non-zero gradient.
        valid_grad_norms = logits.grad[expected_valid].abs().sum(dim=-1)
        assert torch.all(valid_grad_norms > 0.0)


@pytest.mark.parametrize("checkpoint_head_loss", [False, True])
def test_gradient_flow_backbone_and_all_mtp_heads(checkpoint_head_loss: bool) -> None:
    """Confirm non-zero, finite gradients flow through shared backbone and all 4 heads."""
    torch.manual_seed(42)
    cfg = _tiny_llama_config()
    model = StandardMTPModel(
        num_heads=4,
        loss_weights=[1.0, 0.5, 0.25, 0.125],
        normalize_weights=True,
        checkpoint_head_loss=checkpoint_head_loss,
        from_config_only=True,
        config_override=cfg,
    ).train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 12:] = 0  # mix padded + full sequence

    out = model(input_ids=input_ids, attention_mask=attention_mask, return_logits=False)
    assert torch.isfinite(out.loss)
    assert set(out.head_losses.keys()) == {1, 2, 3, 4}

    # Verify weighted loss formula matches manual weighted sum of per-head losses.
    expected_total = sum(w * out.head_losses[i] for i, w in enumerate(model.loss_weights, start=1))
    assert torch.allclose(out.loss.detach(), expected_total, atol=1e-6, rtol=1e-5)

    out.loss.backward()

    # Every trainable parameter in backbone and all auxiliary heads must have non-zero finite grad.
    missing_or_zero = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            missing_or_zero.append(f"{name}: None")
        elif not torch.isfinite(param.grad).all():
            missing_or_zero.append(f"{name}: non-finite")
        elif param.grad.abs().sum().item() == 0.0:
            missing_or_zero.append(f"{name}: all-zero")

    assert not missing_or_zero, f"Gradient flow failure: {missing_or_zero}"


def test_checkpointed_head_loss_matches_uncheckpointed_exactly() -> None:
    """Memory-safe sequential checkpointing must yield identical loss & gradients."""
    torch.manual_seed(99)
    cfg = _tiny_llama_config()
    m_plain = StandardMTPModel(
        num_heads=4,
        loss_weights=[1.0, 0.5, 0.25, 0.125],
        checkpoint_head_loss=False,
        from_config_only=True,
        config_override=cfg,
    ).train()
    m_ckpt = copy.deepcopy(m_plain)
    m_ckpt.checkpoint_head_loss = True

    input_ids = torch.randint(0, cfg.vocab_size, (2, 14))
    attention_mask = torch.ones_like(input_ids)

    out_plain = m_plain(input_ids, attention_mask)
    out_ckpt = m_ckpt(input_ids, attention_mask)
    assert torch.allclose(out_plain.loss, out_ckpt.loss, atol=1e-6, rtol=1e-5)

    out_plain.loss.backward()
    out_ckpt.loss.backward()
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), f"Grad mismatch on {n1}"


def test_standard_mtp_zero_aux_weights_exact_parity_with_base_ntp() -> None:
    """StandardMTP(w=[1,0,0,0]) must match BaseNTPModel logits, loss, and backbone gradients."""
    torch.manual_seed(123)
    cfg = _tiny_llama_config()
    base = BaseNTPModel(from_config_only=True, config_override=cfg).train()
    mtp = StandardMTPModel(
        num_heads=4,
        loss_weights=[1.0, 0.0, 0.0, 0.0],
        normalize_weights=True,
        checkpoint_head_loss=False,
        from_config_only=True,
        config_override=cfg,
    ).train()
    # Load identical backbone weights into StandardMTPModel.
    mtp.model.load_state_dict(base.model.state_dict())

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    base_out = base(input_ids=input_ids, attention_mask=attention_mask, return_logits=True)
    mtp_out = mtp(input_ids=input_ids, attention_mask=attention_mask, return_logits=True)

    # Exact Head-1 logits and scalar loss parity (proves NO double-norm on Head 1).
    assert torch.allclose(mtp_out.head1_logits, base_out.head1_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(mtp_out.loss, base_out.loss, atol=1e-6, rtol=1e-5)

    # Exact backbone gradient parity + zero gradient on zero-weighted auxiliary heads.
    base_out.loss.backward()
    mtp_out.loss.backward()

    for (n_b, p_b), (n_m, p_m) in zip(base.model.named_parameters(), mtp.model.named_parameters()):
        assert n_b == n_m
        assert torch.allclose(p_m.grad, p_b.grad, atol=1e-6, rtol=1e-5), f"Backbone grad mismatch on {n_b}"
    for name, p in mtp.aux_heads.named_parameters():
        assert p.grad is None, f"Zero-weighted aux head {name} should not receive gradient"


def test_standard_mtp_parameter_accounting_and_lr_groups() -> None:
    """Verify deduplicated parameter accounting and backbone_lr vs. head_lr separation."""
    cfg = _tiny_llama_config()
    base = BaseNTPModel(from_config_only=True, config_override=cfg)
    mtp = StandardMTPModel(
        num_heads=4,
        from_config_only=True,
        config_override=cfg,
    )
    base_counts = base.count_parameters()
    mtp_counts = mtp.count_parameters()

    assert mtp_counts["backbone_total"] == base_counts["total"]
    # Each MTPResidualBlock has 2 Linear(d, d, bias=False) + 2 RMSNorm(d) = 2*d^2 + 2*d
    d = cfg.hidden_size
    expected_aux = 3 * (2 * d * d + 2 * d)
    assert mtp_counts["mtp_head_total"] == expected_aux
    assert mtp_counts["total"] == mtp_counts["backbone_total"] + expected_aux

    groups = mtp.parameter_groups(backbone_lr=5e-5, head_lr=2e-4, weight_decay=0.01)
    by_name = {g["group_name"]: g for g in groups}
    assert by_name["backbone_decay"]["lr"] == 5e-5
    assert by_name["backbone_decay"]["weight_decay"] == 0.01
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0
    assert by_name["mtp_head_decay"]["lr"] == 2e-4
    assert by_name["mtp_head_decay"]["weight_decay"] == 0.01
    assert by_name["mtp_head_no_decay"]["lr"] == 2e-4
    assert by_name["mtp_head_no_decay"]["weight_decay"] == 0.0
