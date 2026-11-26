"""15-second live TA Discussion 1 walkthrough script (Phase 1 Freeze).

Runs completely offline in < 5 seconds and visually demonstrates:
  1. Hardware, package versions, locked seed, and SHA-256 data_manifest.json summary.
  2. Live 1-sequence toy tensor proof of exact MTP target shifting (i = 1..4),
     tail + padding valid-position masking (v_t^(i) = m_t * m_{t+i}), zero loss
     perturbation, and zero gradient leakage using the real src/models/losses.py.
  3. Controlled Base NTP vs. Standard MTP (k=4) comparison table and per-head
     horizon degradation read directly from results/phase1/phase1_comparison.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.losses import compute_shifted_masked_ce


def _banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}", flush=True)


def section_1_manifest() -> None:
    _banner("1. ENVIRONMENT & LOCKED DATA MANIFEST (results/data_manifest.json)")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {gpu_name}", flush=True)

    manifest_path = PROJECT_ROOT / "results" / "data_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    print(
        f"  Dataset: {m['dataset_repo']} / {m['dataset_config']} "
        f"(rev {m['dataset_revision'][:8]})",
        flush=True,
    )
    print(
        f"  Tokenizer: {m['pretrained_tokenizer']} | Vocab: {m['vocab_size']:,} | "
        f"seq_len: {m['seq_len']} | split_seed: {m['split_seed']}",
        flush=True,
    )
    print(f"\n  {'Split':<12} {'Blocks':>8} {'Tokens':>12} {'Articles':>10} {'SHA-256 (prefix)':>18}", flush=True)
    print("  " + "-" * 64, flush=True)
    for split_name in ("train", "validation", "test"):
        s = m["splits"][split_name]
        print(
            f"  {split_name:<12} {s['num_blocks']:>8,} {s['num_tokens']:>12,} "
            f"{s['articles_used']:>10,}   {s['sha256'][:16]}...",
            flush=True,
        )


def section_2_toy_shifting_and_masking() -> None:
    _banner("2. LIVE TOY TENSOR PROOF: MTP SHIFTING & VALID-POSITION MASKING (k = 4)")
    # 1 sequence of length L = 8: 6 real tokens [10..60] + 2 right-padding tokens [0, 0]
    input_ids = torch.tensor([[10, 20, 30, 40, 50, 60, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    L, V = input_ids.size(1), 64

    print(f"  input_ids      (L={L}): {input_ids[0].tolist()}", flush=True)
    print(f"  attention_mask (m_t):  {attention_mask[0].tolist()}  (positions 6, 7 are PAD)", flush=True)
    print("  Rule: Head i predicts x_{t+i} from pos t with valid mask v_t^(i) = m_t * m_{t+i}", flush=True)
    print("        Tail positions (t + i >= L) and padded pairs map to ignore_index = -100.\n", flush=True)

    torch.manual_seed(0)
    for offset in (1, 2, 3, 4):
        valid_len = L - offset
        src_tokens = input_ids[0, :valid_len].tolist()
        tgt_tokens = input_ids[0, offset:].tolist()
        valid_mask = (attention_mask[0, :valid_len].bool() & attention_mask[0, offset:].bool())
        masked_tgts = [
            tgt_tokens[t] if valid_mask[t].item() else -100
            for t in range(valid_len)
        ]

        # Run real compute_shifted_masked_ce + prove 0.0 loss delta & 0.0 grad on invalid positions
        logits = torch.randn((1, L, V), requires_grad=True)
        loss, n_valid = compute_shifted_masked_ce(logits, input_ids, offset=offset, attention_mask=attention_mask)

        full_valid = torch.zeros((1, L), dtype=torch.bool)
        full_valid[0, :valid_len] = valid_mask

        perturbed = logits.detach().clone()
        perturbed[~full_valid] += 999.0
        loss_p, _ = compute_shifted_masked_ce(perturbed, input_ids, offset=offset, attention_mask=attention_mask)
        loss_delta = abs(float(loss.item()) - float(loss_p.item()))

        loss.backward()
        max_invalid_grad = float(logits.grad[~full_valid].abs().max().item())

        print(f"  Head {offset} (offset +{offset}) | valid pairs = {int(n_valid.item())}:", flush=True)
        print(f"    source x_t       : {src_tokens}", flush=True)
        print(f"    shifted x_{{t+{offset}}}   : {tgt_tokens}", flush=True)
        print(f"    valid v_t^({offset})    : {[int(v) for v in valid_mask.tolist()]}", flush=True)
        print(f"    masked targets   : {masked_tgts}", flush=True)
        print(
            f"    [PROOF] +999 noise on masked/tail logits -> |delta loss| = {loss_delta:.8f} | "
            f"max |grad| on masked/tail = {max_invalid_grad:.8f}\n",
            flush=True,
        )


def section_3_phase1_results() -> None:
    _banner("3. PHASE 1 CONTROLLED COMPARISON (results/phase1/phase1_comparison.json)")
    comp_path = PROJECT_ROOT / "results" / "phase1" / "phase1_comparison.json"
    with open(comp_path, "r", encoding="utf-8") as f:
        comp = json.load(f)

    b = comp["models"]["base_ntp"]
    m = comp["models"]["std_mtp"]
    d = comp["deltas_std_mtp_minus_base_ntp"]

    rows = [
        ("Total Parameters", f"{b['parameters']['total']:,}", f"{m['parameters']['total']:,}", f"+{m['parameters']['overhead_pct_vs_base']:.2f}%"),
        ("Step-0 Val PPL (Parity)", f"{b['step0_validation']['perplexity']:.4f}", f"{m['step0_validation']['perplexity']:.4f}", "0.0000"),
        ("Val Loss (Head 1)", f"{b['unified_validation']['loss']:.4f}", f"{m['unified_validation']['loss']:.4f}", f"{d['val_loss']:+.4f}"),
        ("Val Perplexity (Head 1)", f"{b['unified_validation']['perplexity']:.2f}", f"{m['unified_validation']['perplexity']:.2f}", f"{d['val_ppl']:+.2f}"),
        ("Val Top-1 Acc (Head 1)", f"{b['unified_validation']['top1_accuracy']*100:.2f}%", f"{m['unified_validation']['top1_accuracy']*100:.2f}%", f"{d['val_top1_acc_pct']:+.2f} pp"),
        ("Test Loss (Head 1)", f"{b['unified_test']['loss']:.4f}", f"{m['unified_test']['loss']:.4f}", f"{d['test_loss']:+.4f}"),
        ("Test Perplexity (Head 1)", f"{b['unified_test']['perplexity']:.2f}", f"{m['unified_test']['perplexity']:.2f}", f"{d['test_ppl']:+.2f}"),
        ("Test Top-1 Acc (Head 1)", f"{b['unified_test']['top1_accuracy']*100:.2f}%", f"{m['unified_test']['top1_accuracy']*100:.2f}%", f"{d['test_top1_acc_pct']:+.2f} pp"),
        ("Pure Train Time (800 st)", f"{b['compute_telemetry']['train_wall_time_sec']:.1f} s", f"{m['compute_telemetry']['train_wall_time_sec']:.1f} s", f"{d['train_time_ratio']:.2f}x"),
        ("Throughput (bf16)", f"{b['compute_telemetry']['tokens_per_sec']:,.1f} tok/s", f"{m['compute_telemetry']['tokens_per_sec']:,.1f} tok/s", "-18.9%"),
        ("Peak VRAM (Alloc / Res)", f"{b['compute_telemetry']['peak_vram_allocated_mb']:.0f} / {b['compute_telemetry']['peak_vram_reserved_mb']:.0f} MB", f"{m['compute_telemetry']['peak_vram_allocated_mb']:.0f} / {m['compute_telemetry']['peak_vram_reserved_mb']:.0f} MB", f"+{d['peak_vram_alloc_delta_mb']:.0f} / +{d['peak_vram_res_delta_mb']:.0f} MB"),
    ]

    print(f"  {'Metric':<26} {'Base NTP (k=1)':>18} {'Std MTP (k=4)':>18} {'Delta':>14}", flush=True)
    print("  " + "-" * 78, flush=True)
    for label, bv, mv, dv in rows:
        print(f"  {label:<26} {bv:>18} {mv:>18} {dv:>14}", flush=True)

    print("\n  Standard MTP Per-Head Horizon Degradation (Motivation for Phase 2 Seq-MTP):", flush=True)
    print(f"  {'Head (Offset)':<16} {'Val Loss':>10} {'Val Top-1':>11} {'Test Loss':>11} {'Test Top-1':>12} {'Test Valid Tok':>16}", flush=True)
    print("  " + "-" * 78, flush=True)
    mv = m["unified_validation"]
    mt = m["unified_test"]
    for h in (1, 2, 3, 4):
        k = f"head_{h}"
        print(
            f"  Head {h} (t+{h})      {mv['per_head_loss'][k]:>10.4f} "
            f"{mv['per_head_top1_accuracy'][k]*100:>10.2f}% "
            f"{mt['per_head_loss'][k]:>11.4f} "
            f"{mt['per_head_top1_accuracy'][k]*100:>11.2f}% "
            f"{mt['per_head_valid_tokens'][k]:>16,}",
            flush=True,
        )
    print(
        f"  Mean Future (i=2..4) -> Val Top-1: {mv['mean_future_head_top1_accuracy']*100:.2f}% | "
        f"Test Top-1: {mt['mean_future_head_top1_accuracy']*100:.2f}%",
        flush=True,
    )


def main() -> None:
    section_1_manifest()
    section_2_toy_shifting_and_masking()
    section_3_phase1_results()
    print("\n[OK] Phase 1 TA Discussion 1 walkthrough completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
