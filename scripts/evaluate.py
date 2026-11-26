"""Unified CLI evaluation script for saved model checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import build_model_from_config
from src.data.wikitext103 import build_dataloaders
from src.evaluation.evaluator import evaluate_model
from src.utils.reproducibility import get_device, load_yaml, resolve_amp_dtype, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on official val & test splits.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device()
    amp_dtype, _ = resolve_amp_dtype(cfg["training"].get("precision", "auto"), device=device)

    _, val_loader, test_loader, _ = build_dataloaders(cfg, seed=int(cfg["experiment"]["seed"]))
    model = build_model_from_config(cfg).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    val_metrics = evaluate_model(model, val_loader, device=device, amp_dtype=amp_dtype)
    test_metrics = evaluate_model(model, test_loader, device=device, amp_dtype=amp_dtype)

    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_step": ckpt.get("step"),
        "parameters": model.count_parameters(),
        "validation": val_metrics,
        "test": test_metrics,
    }
    print(json.dumps(report, indent=2))
    if args.output_json:
        save_json(report, args.output_json)


if __name__ == "__main__":
    main()
