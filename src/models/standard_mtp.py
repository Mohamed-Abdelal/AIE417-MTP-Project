"""Standard Parallel Multi-Token Prediction (MTP) model (Gloeckle et al., ICML 2024).

Mathematical formulation:
  Given input sequence ``x = (x_0, ..., x_{L-1})`` with attention mask ``m``:
    1. Shared causal Transformer trunk computes already-normalized hidden states
       ``h = model.model(x, m).last_hidden_state`` (shape ``[B, L, d]``).
    2. Head 1 (offset ``i = 1``, NO double-norm) feeds ``h`` directly into the
       shared tied unembedding matrix ``W_U``:
           ``z_t^{(1)} = W_U h_t``
       guaranteeing exact numerical parity with ``BaseNTPModel`` when auxiliary
       head weights are zero.
    3. Auxiliary heads ``i in {2, ..., k}`` independently project ``h`` through
       lightweight position-wise residual SiLU MLP blocks ``MTPResidualBlock``
       and reuse the shared unembedding ``W_U``:
           ``h_t^{(i)} = MTPBlock_i(h_t),   z_t^{(i)} = W_U h_t^{(i)}``
    4. Each head ``i`` predicts shifted target ``x_{t+i}`` over valid positions
       ``v_{b,t}^{(i)} = m_{b,t} * m_{b,t+i}`` (``t = 0 .. L - 1 - i``):
           ``L_MTP = sum_{i=1}^k w_tilde_i * L_i``
       where ``w_tilde_i = w_i / sum_j w_j`` (when ``normalize_weights=True``).

Memory-safe sequential head-loss computation (Phase 0 Patch 3):
  Rather than stacking a ``[k, B, L, V]`` logits tensor (which would exceed
  1.6 GB of fp32 CE activations), each head's ``lm_head + cross_entropy`` step
  is computed sequentially and wrapped in non-reentrant activation checkpointing
  during training, keeping peak VRAM close to Base NTP while preserving 100%
  exact gradients.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig

from .base_ntp import BaseNTPModel, LMOutput
from .losses import compute_shifted_masked_ce
from .mtp_blocks import MTPResidualBlock


class StandardMTPModel(BaseNTPModel):
    """Parallel k-head Multi-Token Prediction model sharing the backbone & unembedding."""

    def __init__(
        self,
        pretrained_name: str = "HuggingFaceTB/SmolLM2-135M",
        num_heads: int = 4,
        loss_weights: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
        normalize_weights: bool = True,
        checkpoint_head_loss: bool = True,
        from_config_only: bool = False,
        config_override: AutoConfig | None = None,
        local_model_dir: str | None = None,
    ) -> None:
        super().__init__(
            pretrained_name=pretrained_name,
            from_config_only=from_config_only,
            config_override=config_override,
            local_model_dir=local_model_dir,
        )
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if len(loss_weights) != num_heads:
            raise ValueError(
                f"len(loss_weights) ({len(loss_weights)}) must equal num_heads ({num_heads})"
            )
        if any(w < 0.0 for w in loss_weights):
            raise ValueError(f"loss_weights must be non-negative, got {loss_weights}")

        self.num_heads = int(num_heads)
        self.raw_loss_weights = [float(w) for w in loss_weights]
        self.normalize_weights = bool(normalize_weights)
        self.checkpoint_head_loss = bool(checkpoint_head_loss)

        weight_sum = sum(self.raw_loss_weights)
        if weight_sum <= 0.0:
            raise ValueError("Sum of loss_weights must be strictly positive.")
        if self.normalize_weights:
            self.loss_weights = [w / weight_sum for w in self.raw_loss_weights]
        else:
            self.loss_weights = list(self.raw_loss_weights)

        rms_eps = float(getattr(self.config, "rms_norm_eps", 1e-5))
        # Heads 2..k each have an independent lightweight residual MLP block.
        # Head 1 uses last_hidden_state directly (no extra block, no double-norm).
        self.aux_heads = nn.ModuleList(
            [MTPResidualBlock(self.hidden_size, rms_norm_eps=rms_eps) for _ in range(self.num_heads - 1)]
        )

    def _head_ce_from_hidden(
        self,
        head_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        offset: int,
        attention_mask: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project head hidden states through shared lm_head and compute shifted masked CE."""
        logits = self.model.lm_head(head_hidden)
        return compute_shifted_masked_ce(
            logits=logits,
            input_ids=input_ids,
            offset=offset,
            attention_mask=attention_mask,
        )

    def _compute_head_loss(
        self,
        head_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        offset: int,
        attention_mask: torch.Tensor | None,
        return_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute per-head CE sequentially with optional memory-safe checkpointing."""
        if return_logits or not (self.checkpoint_head_loss and torch.is_grad_enabled()):
            logits = self.model.lm_head(head_hidden)
            loss, n_valid = compute_shifted_masked_ce(
                logits=logits,
                input_ids=input_ids,
                offset=offset,
                attention_mask=attention_mask,
            )
            return loss, n_valid, (logits if return_logits else None)

        # Memory-safe exact recompute of lm_head + CE per head during backward.
        def _ckpt_fn(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return self._head_ce_from_hidden(h, input_ids, offset, attention_mask)

        loss, n_valid = checkpoint(_ckpt_fn, head_hidden, use_reentrant=False)
        return loss, n_valid, None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> LMOutput:
        """Forward pass computing weighted parallel MTP loss sequentially across heads 1..k.

        Args:
            input_ids: Token IDs of shape ``[B, L]``.
            attention_mask: Optional binary mask of shape ``[B, L]`` (1=valid, 0=pad).
            return_logits: If True, returns Head-1 logits ``[B, L, V]`` for unified evaluation.

        Returns:
            ``LMOutput`` with weighted scalar ``loss``, per-head detached ``head_losses``,
            ``num_valid_tokens`` per head, and optional ``head1_logits``.
        """
        hidden_states = self.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)

        total_loss: torch.Tensor | None = None
        head_losses: Dict[int, torch.Tensor] = {}
        num_valid_tokens: Dict[int, torch.Tensor] = {}
        head1_logits: torch.Tensor | None = None

        # Head 1 (offset = +1): direct shared lm_head on already-normalized hidden_states.
        w1 = self.loss_weights[0]
        if w1 > 0.0 or return_logits:
            loss_1, n_valid_1, head1_logits = self._compute_head_loss(
                head_hidden=hidden_states,
                input_ids=input_ids,
                offset=1,
                attention_mask=attention_mask,
                return_logits=return_logits,
            )
        else:
            with torch.no_grad():
                loss_1, n_valid_1, _ = self._compute_head_loss(
                    head_hidden=hidden_states,
                    input_ids=input_ids,
                    offset=1,
                    attention_mask=attention_mask,
                    return_logits=False,
                )
        head_losses[1] = loss_1.detach()
        num_valid_tokens[1] = n_valid_1.detach()
        if w1 > 0.0:
            total_loss = w1 * loss_1

        # Auxiliary heads i = 2 .. k (offsets +2 .. +k), computed strictly sequentially.
        for idx, aux_block in enumerate(self.aux_heads):
            offset = idx + 2
            w_i = self.loss_weights[offset - 1]
            if w_i > 0.0:
                h_i = aux_block(hidden_states)
                loss_i, n_valid_i, _ = self._compute_head_loss(
                    head_hidden=h_i,
                    input_ids=input_ids,
                    offset=offset,
                    attention_mask=attention_mask,
                    return_logits=False,
                )
                total_loss = loss_i * w_i if total_loss is None else total_loss + w_i * loss_i
            else:
                # Zero-weighted auxiliary head: log diagnostic loss without altering gradients.
                with torch.no_grad():
                    h_i = aux_block(hidden_states)
                    loss_i, n_valid_i, _ = self._compute_head_loss(
                        head_hidden=h_i,
                        input_ids=input_ids,
                        offset=offset,
                        attention_mask=attention_mask,
                        return_logits=False,
                    )
            head_losses[offset] = loss_i.detach()
            num_valid_tokens[offset] = n_valid_i.detach()

        assert total_loss is not None
        return LMOutput(
            loss=total_loss,
            head_losses=head_losses,
            num_valid_tokens=num_valid_tokens,
            head1_logits=head1_logits,
        )

    @torch.no_grad()
    def predict_all_heads(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Dict[int, torch.Tensor]:
        """Return logits ``{1: [B,L,V], ..., k: [B,L,V]}`` for diagnostic/test inspection."""
        hidden_states = self.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)
        out: Dict[int, torch.Tensor] = {1: self.model.lm_head(hidden_states)}
        for idx, aux_block in enumerate(self.aux_heads):
            offset = idx + 2
            h_i = aux_block(hidden_states)
            out[offset] = self.model.lm_head(h_i)
        return out

    def count_parameters(self) -> Dict[str, Any]:
        """Exact deduplicated parameter breakdown separating backbone vs. MTP heads."""
        backbone_ptrs = set()
        backbone_total = 0
        backbone_trainable = 0
        for p in self.model.parameters():
            ptr = p.data_ptr()
            if ptr in backbone_ptrs:
                continue
            backbone_ptrs.add(ptr)
            backbone_total += p.numel()
            if p.requires_grad:
                backbone_trainable += p.numel()

        mtp_ptrs = set()
        mtp_total = 0
        mtp_trainable = 0
        for p in self.aux_heads.parameters():
            ptr = p.data_ptr()
            if ptr in mtp_ptrs or ptr in backbone_ptrs:
                continue
            mtp_ptrs.add(ptr)
            mtp_total += p.numel()
            if p.requires_grad:
                mtp_trainable += p.numel()

        total = backbone_total + mtp_total
        trainable = backbone_trainable + mtp_trainable
        overhead_pct = (100.0 * mtp_total / max(1, backbone_total))
        return {
            "total": int(total),
            "trainable": int(trainable),
            "backbone_total": int(backbone_total),
            "mtp_head_total": int(mtp_total),
            "overhead_pct_vs_base": round(overhead_pct, 4),
        }

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float,
    ) -> List[Dict[str, Any]]:
        """Assign ``backbone_lr`` to pretrained trunk and ``head_lr`` to new MTP projections."""
        backbone_decay: List[nn.Parameter] = []
        backbone_no_decay: List[nn.Parameter] = []
        head_decay: List[nn.Parameter] = []
        head_no_decay: List[nn.Parameter] = []
        seen_ptrs = set()

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)

            is_no_decay = param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")
            is_head = name.startswith("aux_heads.")

            if is_head:
                (head_no_decay if is_no_decay else head_decay).append(param)
            else:
                (backbone_no_decay if is_no_decay else backbone_decay).append(param)

        groups: List[Dict[str, Any]] = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group_name": "backbone_decay"})
        if backbone_no_decay:
            groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "backbone_no_decay"})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "mtp_head_decay"})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "group_name": "mtp_head_no_decay"})
        return groups
