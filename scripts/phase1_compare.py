"""Unified Phase 1C standalone evaluation parity check (Base NTP vs. Standard MTP).

Loads both saved ``best.pt`` checkpoints and runs the exact same ``evaluate_model``
function on the locked full official WikiText-103 validation and test splits,
logging Head-1 metrics for both models plus per-head (i = 1..4) diagnostics for
Standard MTP into ``results/phase1/phase1_comparison.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import build_model_from_config
from src.data.wikitext103 import build_dataloaders
from src.evaluation.evaluator import evaluate_model
from src.utils.reproducibility import (
    collect_environment_info,
    get_device,
    load_yaml,
    resolve_amp_dtype,
    save_json,
)


def _eval_one(
    name: str,
    config_path: str,
    checkpoint_path: str,
    train_metrics_path: str,
    val_loader,
    test_loader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Dict[str, Any]:
    cfg = load_yaml(config_path)
    model = build_model_from_config(cfg).to(device)
    assert next(model.parameters()).is_cuda, f"{name} is not on CUDA"

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    include_all = int(getattr(model, "num_heads", 1)) > 1
    print(f"[Eval] {name} (step={ckpt.get('step')}, include_all_heads={include_all}) ...", flush=True)
    val_res = evaluate_model(
        model, val_loader, device=device, amp_dtype=amp_dtype, include_all_heads=include_all
    )
    test_res = evaluate_model(
        model, test_loader, device=device, amp_dtype=amp_dtype, include_all_heads=include_all
    )

    with open(train_metrics_path, "r", encoding="utf-8") as f:
        train_meta = json.load(f)

    del model
    torch.cuda.empty_cache()

    return {
        "config_path": config_path,
        "checkpoint_path": checkpoint_path,
        "checkpoint_step": int(ckpt.get("step", -1)),
        "parameters": train_meta["parameters"],
        "compute_telemetry": train_meta["compute_telemetry"],
        "step0_validation": train_meta["step0_validation"],
        "unified_validation": val_res,
        "unified_test": test_res,
    }


def main() -> None:
    device = get_device()
    assert torch.cuda.is_available() and device.type == "cuda", "CUDA GPU required."
    base_cfg = load_yaml("configs/base_ntp.yaml")
    amp_dtype, _ = resolve_amp_dtype(base_cfg["training"].get("precision", "auto"), device=device)

    _, val_loader, test_loader, manifest = build_dataloaders(base_cfg, seed=42)

    base_entry = _eval_one(
        name="base_ntp",
        config_path="configs/base_ntp.yaml",
        checkpoint_path="checkpoints/phase1/base_ntp_seed42/best.pt",
        train_metrics_path="results/phase1/base_ntp_metrics.json",
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        amp_dtype=amp_dtype,
    )
    mtp_entry = _eval_one(
        name="std_mtp",
        config_path="configs/std_mtp.yaml",
        checkpoint_path="checkpoints/phase1/std_mtp_seed42/best.pt",
        train_metrics_path="results/phase1/std_mtp_metrics.json",
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        amp_dtype=amp_dtype,
    )

    # Verify exact data-split and Head-1 token count parity.
    assert base_entry["unified_validation"]["valid_tokens"] == mtp_entry["unified_validation"]["valid_tokens"]
    assert base_entry["unified_test"]["valid_tokens"] == mtp_entry["unified_test"]["valid_tokens"]

    comparison = {
        "environment": collect_environment_info(),
        "amp_dtype": str(amp_dtype),
        "dataset": {
            "repo": manifest["dataset_repo"],
            "config": manifest["dataset_config"],
            "revision": manifest["dataset_revision"],
            "seq_len": manifest["seq_len"],
            "val_valid_head1_tokens": base_entry["unified_validation"]["valid_tokens"],
            "test_valid_head1_tokens": base_entry["unified_test"]["valid_tokens"],
        },
        "models": {
            "base_ntp": base_entry,
            "std_mtp": mtp_entry,
        },
        "deltas_std_mtp_minus_base_ntp": {
            "val_loss": round(mtp_entry["unified_validation"]["loss"] - base_entry["unified_validation"]["loss"], 6),
            "val_ppl": round(mtp_entry["unified_validation"]["perplexity"] - base_entry["unified_validation"]["perplexity"], 4),
            "val_top1_acc_pct": round(
                (mtp_entry["unified_validation"]["top1_accuracy"] - base_entry["unified_validation"]["top1_accuracy"]) * 100.0, 4
            ),
            "test_loss": round(mtp_entry["unified_test"]["loss"] - base_entry["unified_test"]["loss"], 6),
            "test_ppl": round(mtp_entry["unified_test"]["perplexity"] - base_entry["unified_test"]["perplexity"], 4),
            "test_top1_acc_pct": round(
                (mtp_entry["unified_test"]["top1_accuracy"] - base_entry["unified_test"]["top1_accuracy"]) * 100.0, 4
            ),
            "train_time_ratio": round(
                mtp_entry["compute_telemetry"]["train_wall_time_sec"]
                / base_entry["compute_telemetry"]["train_wall_time_sec"],
                4,
            ),
            "peak_vram_alloc_delta_mb": round(
                mtp_entry["compute_telemetry"]["peak_vram_allocated_mb"]
                - base_entry["compute_telemetry"]["peak_vram_allocated_mb"],
                2,
            ),
            "peak_vram_res_delta_mb": round(
                mtp_entry["compute_telemetry"]["peak_vram_reserved_mb"]
                - base_entry["compute_telemetry"]["peak_vram_reserved_mb"],
                2,
            ),
        },
    }

    out_path = Path("results/phase1/phase1_comparison.json")
    save_json(comparison, out_path)
    print(f"Saved unified comparison to {out_path}", flush=True)
    print(json.dumps(comparison["deltas_std_mtp_minus_base_ntp"], indent=2), flush=True)


if __name__ == "__main__":
    main()
