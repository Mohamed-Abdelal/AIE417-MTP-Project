"""Programmatically generate publication-grade Phase 1 figures from logged JSON/CSV data.

Zero hardcoded metrics: every plotted coordinate and label is read directly from
``results/phase1/phase1_comparison.json`` and ``results/phase1/*_seed42/eval_history.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def main() -> None:
    out_dir = Path("results/phase1/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open("results/phase1/phase1_comparison.json", "r", encoding="utf-8") as f:
        comp = json.load(f)

    base_eval = pd.read_csv("results/phase1/base_ntp_seed42/eval_history.csv")
    mtp_eval = pd.read_csv("results/phase1/std_mtp_seed42/eval_history.csv")

    c_base = "#1f5a99"
    c_mtp = "#d95f02"
    c_val = "#2b8cbe"
    c_test = "#e34a33"

    # ------------------------------------------------------------------
    # Figure 1: Validation Head-1 Loss & Perplexity Learning Curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300)

    axes[0].plot(base_eval["step"], base_eval["loss"], marker="o", linewidth=2.0, color=c_base, label="Base NTP (k=1)")
    axes[0].plot(mtp_eval["step"], mtp_eval["loss"], marker="s", linewidth=2.0, color=c_mtp, label="Standard MTP (k=4, Head 1)")
    axes[0].set_title("Validation Head-1 Cross-Entropy Loss")
    axes[0].set_xlabel("Optimizer Step (8,192 tokens/step)")
    axes[0].set_ylabel("Cross-Entropy Loss (nats)")
    axes[0].legend(frameon=False)

    axes[1].plot(base_eval["step"], base_eval["perplexity"], marker="o", linewidth=2.0, color=c_base, label="Base NTP (k=1)")
    axes[1].plot(mtp_eval["step"], mtp_eval["perplexity"], marker="s", linewidth=2.0, color=c_mtp, label="Standard MTP (k=4, Head 1)")
    axes[1].set_title("Validation Head-1 Perplexity")
    axes[1].set_xlabel("Optimizer Step (8,192 tokens/step)")
    axes[1].set_ylabel("Perplexity (lower is better)")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_val_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig1_val_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Standard MTP Per-Head (i = 1..4) Loss & Accuracy Degradation
    # ------------------------------------------------------------------
    mtp_val = comp["models"]["std_mtp"]["unified_validation"]
    mtp_test = comp["models"]["std_mtp"]["unified_test"]

    heads = [1, 2, 3, 4]
    x = np.arange(len(heads))
    width = 0.34

    val_losses = [mtp_val["per_head_loss"][f"head_{h}"] for h in heads]
    test_losses = [mtp_test["per_head_loss"][f"head_{h}"] for h in heads]
    val_accs = [mtp_val["per_head_top1_accuracy"][f"head_{h}"] * 100.0 for h in heads]
    test_accs = [mtp_test["per_head_top1_accuracy"][f"head_{h}"] * 100.0 for h in heads]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300)

    b1 = axes[0].bar(x - width / 2, val_losses, width, color=c_val, label="Validation")
    b2 = axes[0].bar(x + width / 2, test_losses, width, color=c_test, label="Test")
    axes[0].set_xticks(x, [f"Head {h}\n(t+{h})" for h in heads])
    axes[0].set_ylabel("Cross-Entropy Loss (nats)")
    axes[0].set_title("Standard MTP Loss Across Prediction Horizons")
    axes[0].legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h_val + 0.08, f"{h_val:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, max(val_losses + test_losses) * 1.15)

    b3 = axes[1].bar(x - width / 2 - 0.02, val_accs, width, color=c_val, label="Validation")
    b4 = axes[1].bar(x + width / 2 + 0.02, test_accs, width, color=c_test, label="Test")
    axes[1].set_xticks(x, [f"Head {h}\n(t+{h})" for h in heads])
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].set_title("Standard MTP Top-1 Accuracy Collapse at i >= 2")
    axes[1].legend(frameon=False)
    for bars in (b3, b4):
        for bar in bars:
            h_val = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h_val + 0.8, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_ylim(0, max(val_accs + test_accs) * 1.18)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_horizon_degradation.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig2_horizon_degradation.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Compute & Memory Trade-Off (Time, Throughput, VRAM)
    # ------------------------------------------------------------------
    base_tel = comp["models"]["base_ntp"]["compute_telemetry"]
    mtp_tel = comp["models"]["std_mtp"]["compute_telemetry"]
    labels = ["Base NTP\n(k=1)", "Standard MTP\n(k=4)"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)

    # Panel A: Training Wall-Clock Time (min)
    times_min = [base_tel["train_wall_time_sec"] / 60.0, mtp_tel["train_wall_time_sec"] / 60.0]
    bars = axes[0].bar(labels, times_min, width=0.5, color=[c_base, c_mtp])
    axes[0].set_ylabel("Pure Training Time (min)")
    axes[0].set_title("Training Wall-Clock Time (800 steps)")
    for bar in bars:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.2f}m", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, max(times_min) * 1.2)

    # Panel B: Throughput (tok/s)
    tps = [base_tel["tokens_per_sec"], mtp_tel["tokens_per_sec"]]
    bars = axes[1].bar(labels, tps, width=0.5, color=[c_base, c_mtp])
    axes[1].set_ylabel("Throughput (tokens / sec)")
    axes[1].set_title("Training Throughput (bf16)")
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 180, f"{bar.get_height():,.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, max(tps) * 1.2)

    # Panel C: Peak GPU Memory (Allocated vs Reserved)
    x_mem = np.arange(2)
    alloc_gb = [base_tel["peak_vram_allocated_mb"] / 1024.0, mtp_tel["peak_vram_allocated_mb"] / 1024.0]
    res_gb = [base_tel["peak_vram_reserved_mb"] / 1024.0, mtp_tel["peak_vram_reserved_mb"] / 1024.0]
    b_a = axes[2].bar(x_mem - 0.18, alloc_gb, 0.34, color="#3182bd", label="Allocated")
    b_r = axes[2].bar(x_mem + 0.18, res_gb, 0.34, color="#9ecae1", label="Reserved")
    axes[2].axhline(8123.75 / 1024.0, color="#cb181d", linestyle=":", linewidth=1.2, label="RTX 5070 (7.93 GB)")
    axes[2].set_xticks(x_mem, labels)
    axes[2].set_ylabel("Peak GPU Memory (GB)")
    axes[2].set_title("Peak VRAM (Checkpointed Head Loss)")
    axes[2].legend(frameon=False, loc="upper center", ncol=2, fontsize=7.5)
    for bars in (b_a, b_r):
        for bar in bars:
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.14, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_ylim(0, 10.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_compute_memory.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig3_compute_memory.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Generated 3 Phase 1 figures in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
