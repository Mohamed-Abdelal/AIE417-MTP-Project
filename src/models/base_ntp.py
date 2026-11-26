"""Base Next-Token Prediction (NTP) model wrapper around SmolLM2-135M.

Architectural contract (locked in Phase 0):
  - Calls ``self.model.model(...)`` to obtain ``last_hidden_state`` (which in
    SmolLM2 is already normalized by the backbone's final ``RMSNorm``).
  - Feeds ``last_hidden_state`` directly into the shared ``lm_head`` (NO double
    normalization), guaranteeing bit-for-bit / numerical parity with Head 1 of
    ``StandardMTPModel`` and ``ImprovedMTPModel`` at initialization.
  - Uses ``compute_shifted_masked_ce(..., offset=1)`` so Base NTP and all MTP
    models share the exact same loss and masking code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM

from .losses import compute_shifted_masked_ce


@dataclass
class LMOutput:
    """Unified forward output shared across Base NTP, Standard MTP, and Seq-MTP."""

    loss: torch.Tensor
    head_losses: Dict[int, torch.Tensor] = field(default_factory=dict)
    num_valid_tokens: Dict[int, torch.Tensor] = field(default_factory=dict)
    head1_logits: torch.Tensor | None = None


class BaseNTPModel(nn.Module):
    """Standard Next-Token Prediction (k = 1) causal language model."""

    def __init__(
        self,
        pretrained_name: str = "HuggingFaceTB/SmolLM2-135M",
        from_config_only: bool = False,
        config_override: AutoConfig | None = None,
        local_model_dir: str | None = None,
    ) -> None:
        """Initialize the Base NTP model.

        Args:
            pretrained_name: Hugging Face model identifier.
            from_config_only: If True, initializes random weights from ``config_override``
                (useful for fast unit tests without downloading weights).
            config_override: Optional HF config used when ``from_config_only=True``.
            local_model_dir: Optional local mirror directory of ``pretrained_name`` for
                offline/sandboxed loading; falls back to ``pretrained_name`` if absent.
        """
        super().__init__()
        self.pretrained_name = pretrained_name
        self.num_heads = 1

        if from_config_only:
            if config_override is None:
                raise ValueError("config_override must be provided when from_config_only=True")
            self.model = AutoModelForCausalLM.from_config(config_override)
        else:
            from pathlib import Path

            load_src = (
                local_model_dir
                if (local_model_dir is not None and Path(local_model_dir).exists())
                else pretrained_name
            )
            self.model = AutoModelForCausalLM.from_pretrained(load_src)

        self.config = self.model.config
        self.hidden_size = int(self.config.hidden_size)
        self.vocab_size = int(self.config.vocab_size)

    def enable_gradient_checkpointing(self) -> None:
        """Enable activation checkpointing on the backbone to save VRAM if needed."""
        self.model.gradient_checkpointing_enable()

    def get_backbone_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the causal Transformer trunk and return already-normalized hidden states.

        Note: In SmolLM2 / LlamaForCausalLM, ``self.model.model(...)`` applies the
        final ``RMSNorm`` internally before returning ``last_hidden_state``.
        """
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return outputs.last_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> LMOutput:
        """Compute standard next-token prediction loss (offset = +1).

        Args:
            input_ids: Token IDs of shape ``[B, L]``.
            attention_mask: Optional binary mask of shape ``[B, L]``.
            return_logits: If True, attaches Head-1 logits ``[B, L, V]`` to output.

        Returns:
            ``LMOutput`` containing scalar loss, per-head loss dict ``{1: loss}``,
            valid token counts, and optional Head-1 logits.
        """
        hidden_states = self.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)
        head1_logits = self.model.lm_head(hidden_states)
        loss, num_valid = compute_shifted_masked_ce(
            logits=head1_logits,
            input_ids=input_ids,
            offset=1,
            attention_mask=attention_mask,
        )
        return LMOutput(
            loss=loss,
            head_losses={1: loss.detach()},
            num_valid_tokens={1: num_valid.detach()},
            head1_logits=head1_logits if return_logits else None,
        )

    def count_parameters(self) -> Dict[str, Any]:
        """Return exact total, trainable, backbone, and MTP-head parameter counts.

        Handles tied weights cleanly by deduplicating parameters via ``data_ptr()``.
        """
        seen_ptrs = set()
        total = 0
        trainable = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n

        return {
            "total": int(total),
            "trainable": int(trainable),
            "backbone_total": int(total),
            "mtp_head_total": 0,
            "overhead_pct_vs_base": 0.0,
        }

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float,
    ) -> List[Dict[str, Any]]:
        """Build AdamW parameter groups excluding 1D biases/norms from weight decay."""
        decay_params: List[torch.nn.Parameter] = []
        no_decay_params: List[torch.nn.Parameter] = []
        seen_ptrs = set()

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            if param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        groups: List[Dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "lr": backbone_lr, "weight_decay": weight_decay, "group_name": "backbone_decay"})
        if no_decay_params:
            groups.append({"params": no_decay_params, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "backbone_no_decay"})
        return groups
