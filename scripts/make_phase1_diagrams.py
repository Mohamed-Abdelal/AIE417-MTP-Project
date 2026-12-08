"""Generate publication-grade vector PDF + 300-DPI PNG architecture & pipeline diagrams
for the Phase 1 IEEE research paper (paper/phase1_draft.tex & paper/phase1_draft.md).

Outputs in results/phase1/figures/:
  - fig0_architecture_pipeline.{pdf,png}: Side-by-side comparison of Standard Parallel MTP
    vs. proposed Phase 2 Seq-MTP + exact color-coded shifted target & valid-position mask grid.
  - fig4_pipeline_and_checkpointing.{pdf,png}: End-to-end controlled experimental pipeline
    and memory-safe checkpointed sequential head-loss VRAM lifecycle.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
    }
)


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#eef4fb",
    ec: str = "#1f5a99",
    lw: float = 1.15,
    fontsize: float = 7.5,
    fontweight: str = "normal",
    text_color: str = "#111111",
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=text_color,
    )


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#333333", lw: float = 1.15) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=2, shrinkB=2),
    )


def make_fig0_architecture_and_masking(out_dir: Path) -> None:
    """Two-panel publication diagram: (a) Std MTP vs Seq-MTP, (b) Shifting & Masking Matrix."""
    fig = plt.figure(figsize=(11.0, 4.6), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.14)

    # ------------------------------------------------------------------
    # Panel (a): Standard Parallel MTP (Phase 1) vs. Proposed Seq-MTP (Phase 2)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ax.set_title("(a) Standard Parallel MTP (Phase 1) vs. Proposed Causal Seq-MTP (Phase 2)", fontweight="bold", pad=8)

    # Top container: Standard Parallel MTP
    ax.add_patch(patches.FancyBboxPatch((0.01, 0.54), 0.98, 0.44, boxstyle="round,pad=0.006,rounding_size=0.015", fc="#f8fafc", ec="#cbd5e1", lw=1.0))
    ax.text(0.03, 0.945, "Phase 1: Standard Parallel MTP (k=4, +1.48% params)", fontsize=8.0, fontweight="bold", color="#1f5a99")

    _box(ax, 0.03, 0.62, 0.22, 0.27, "SmolLM2-135M\nTrunk (30L, d=576)\nFinal RMSNorm\n-> h_t", fc="#dbeafe", ec="#1f5a99", fontweight="bold", fontsize=7.0)

    _box(ax, 0.34, 0.81, 0.27, 0.095, "Direct (No Double-Norm)", fc="#e0f2fe", ec="#0284c7", fontsize=6.8)
    _box(ax, 0.69, 0.81, 0.28, 0.095, "Shared W_U -> z^(1) (t+1)", fc="#dcfce7", ec="#15803d", fontsize=6.8, fontweight="bold")
    _arrow(ax, 0.255, 0.81, 0.335, 0.858, color="#0284c7")
    _arrow(ax, 0.615, 0.858, 0.685, 0.858, color="#15803d")

    _box(ax, 0.34, 0.69, 0.27, 0.095, "MTPBlock_2(h_t) [Indep.]", fc="#ffedd5", ec="#c2410c", fontsize=6.8)
    _box(ax, 0.69, 0.69, 0.28, 0.095, "Shared W_U -> z^(2) (t+2)", fc="#fef3c7", ec="#b45309", fontsize=6.8)
    _arrow(ax, 0.255, 0.75, 0.335, 0.738, color="#c2410c")
    _arrow(ax, 0.615, 0.738, 0.685, 0.738, color="#b45309")

    _box(ax, 0.34, 0.57, 0.27, 0.095, "MTPBlock_3,4(h_t) [Indep.]", fc="#ffedd5", ec="#c2410c", fontsize=6.8)
    _box(ax, 0.69, 0.57, 0.28, 0.095, "Shared W_U -> z^(3,4) (t+3,4)", fc="#fee2e2", ec="#b91c1c", fontsize=6.6)
    _arrow(ax, 0.255, 0.69, 0.335, 0.618, color="#c2410c")
    _arrow(ax, 0.615, 0.618, 0.685, 0.618, color="#b91c1c")

    # Bottom container: Proposed Phase 2 Seq-MTP
    ax.add_patch(patches.FancyBboxPatch((0.01, 0.01), 0.98, 0.49, boxstyle="round,pad=0.006,rounding_size=0.015", fc="#f0fdf4", ec="#86efac", lw=1.0))
    ax.text(0.03, 0.465, "Phase 2 Proposal: Causal Sequential MTP (Seq-MTP)", fontsize=8.0, fontweight="bold", color="#166534")

    _box(ax, 0.03, 0.26, 0.16, 0.165, "h_t^(1) = h_t\n-> z^(1)\n(Head 1)", fc="#dcfce7", ec="#15803d", fontsize=6.9, fontweight="bold")
    _box(ax, 0.03, 0.095, 0.16, 0.135, "Emb(x_{t+1})\nTrain: GT\nEval: x_hat", fc="#ede9fe", ec="#6d28d9", fontsize=6.6)

    _box(ax, 0.25, 0.145, 0.21, 0.25, "Fuse [Norm(h^(1));\nNorm(Emb)] ->\nW_proj,2 ->\nMTPBlock_2", fc="#dcfce7", ec="#15803d", fontsize=6.6)
    _arrow(ax, 0.195, 0.34, 0.245, 0.31, color="#15803d")
    _arrow(ax, 0.195, 0.16, 0.245, 0.22, color="#6d28d9")

    _box(ax, 0.52, 0.26, 0.15, 0.165, "h_t^(2)\n-> z^(2)\n(Head 2)", fc="#dcfce7", ec="#15803d", fontsize=6.9, fontweight="bold")
    _box(ax, 0.52, 0.095, 0.15, 0.135, "Emb(x_{t+2})\nTrain: GT\nEval: x_hat", fc="#ede9fe", ec="#6d28d9", fontsize=6.6)
    _arrow(ax, 0.465, 0.29, 0.515, 0.33, color="#15803d")

    _box(ax, 0.73, 0.145, 0.24, 0.25, "Sequential Chain\nW_proj,3,4 +\nMTPBlock_3,4\n-> z^(3), z^(4)", fc="#bbf7d0", ec="#166534", fontsize=6.8, fontweight="bold")
    _arrow(ax, 0.675, 0.34, 0.725, 0.31, color="#15803d")
    _arrow(ax, 0.675, 0.16, 0.725, 0.22, color="#6d28d9")

    ax.text(
        0.50,
        0.028,
        "Eval Anti-Leakage Rule: Free-Running Draft (feeds own x_hat) + Acceptance Length tau",
        ha="center",
        va="bottom",
        fontsize=6.7,
        style="italic",
        color="#14532d",
    )

    # ------------------------------------------------------------------
    # Panel (b): Exact Shifted Target & Valid-Position Masking Matrix (L=8)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    ax2.set_title("(b) Target Shifting & Valid Masking v^(i) = m_t * m_{t+i} (L=8, 2 PAD)", fontweight="bold", pad=8)

    tokens = ["t0\n10", "t1\n20", "t2\n30", "t3\n40", "t4\n50", "t5\n60", "t6\nPAD", "t7\nPAD"]
    ids = [10, 20, 30, 40, 50, 60, 0, 0]
    mask = [1, 1, 1, 1, 1, 1, 0, 0]
    offsets = [1, 2, 3, 4]

    grid = np.zeros((4, 8), dtype=int)
    labels = [["" for _ in range(8)] for _ in range(4)]

    for r, off in enumerate(offsets):
        for c in range(8):
            if c + off >= 8:
                grid[r, c] = 0
                labels[r][c] = "TAIL"
            elif mask[c] == 1 and mask[c + off] == 1:
                grid[r, c] = 2
                labels[r][c] = f"{ids[c + off]}"
            else:
                grid[r, c] = 1
                labels[r][c] = "-100"

    cmap_colors = {2: "#bfdbfe", 1: "#fde68a", 0: "#e2e8f0"}
    text_colors = {2: "#1e3a8a", 1: "#92400e", 0: "#64748b"}

    ax2.set_xlim(-0.55, 7.55)
    ax2.set_ylim(3.55, -0.55)

    for r in range(4):
        for c in range(8):
            val = grid[r, c]
            rect = patches.Rectangle(
                (c - 0.45, r - 0.38),
                0.90,
                0.76,
                facecolor=cmap_colors[val],
                edgecolor="#475569",
                linewidth=0.8,
            )
            ax2.add_patch(rect)
            ax2.text(
                c,
                r,
                labels[r][c],
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold" if val == 2 else "normal",
                color=text_colors[val],
            )

    ax2.set_xticks(range(8))
    ax2.set_xticklabels(tokens, fontsize=7.5)
    ax2.xaxis.tick_top()
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(["Head 1\n(t+1, n=5)", "Head 2\n(t+2, n=4)", "Head 3\n(t+3, n=3)", "Head 4\n(t+4, n=2)"], fontsize=7.4)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.tick_params(length=0)

    leg_handles = [
        patches.Patch(facecolor=cmap_colors[2], edgecolor="#475569", label="Valid Pair (active CE)"),
        patches.Patch(facecolor=cmap_colors[1], edgecolor="#475569", label="Pad Mask (-100: 0 loss/grad)"),
        patches.Patch(facecolor=cmap_colors[0], edgecolor="#475569", label="Tail t+i>=L (sliced out)"),
    ]
    ax2.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=1, frameon=False, fontsize=7.3)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.14)
    fig.savefig(out_dir / "fig0_architecture_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(out_dir / "fig0_architecture_pipeline.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def make_fig4_pipeline_and_checkpointing(out_dir: Path) -> None:
    """Two-tier diagram: (a) End-to-End Controlled Experimental Pipeline, (b) Memory-Safe Checkpointed Head Loss."""
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 4.55), dpi=300, gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.32})

    # ------------------------------------------------------------------
    # Top Panel: End-to-End Controlled Phase 1 Pipeline
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ax.set_title("(a) End-to-End Fair-Control Experimental Pipeline (Locked Across All Models)", fontweight="bold", pad=10)

    w = 0.168
    xs = [0.01, 0.213, 0.416, 0.619, 0.822]
    specs = [
        ("1. Locked Data\nWikiText-103-raw-v1\nRev b08601e0\n<eos> Articles\nSHA-256 Manifest", "#e0f2fe", "#0369a1"),
        ("2. Fixed Splits\nTrain: 32k x 512\nVal: 519 x 512\nTest: 589 x 512\nZero Leakage", "#dbeafe", "#1d4ed8"),
        ("3. Matched Train\nSmolLM2-135M\n800 steps (6.55M tok)\nEff BS=16, bf16\nSeed=42, lr 5e-5/2e-4", "#fef3c7", "#b45309"),
        ("4. Verification\npytest -v (9/9 PASS)\nShift, Tail+Pad 0-Grad\nGrad Flow, Ckpt=Plain\nw=[1,0,0,0] == Base", "#dcfce7", "#15803d"),
        ("5. Unified Eval\nphase1_compare.py\nStrict Head-1 Parity\n+ Heads 1..4 Diag.\nJSON/CSV -> Plots", "#f3e8ff", "#7e22ce"),
    ]
    for x, (txt, fc, ec) in zip(xs, specs):
        _box(ax, x, 0.10, w, 0.80, txt, fc=fc, ec=ec, fontsize=6.8)
    for i in range(4):
        _arrow(ax, xs[i] + w + 0.005, 0.50, xs[i + 1] - 0.005, 0.50, color="#334155", lw=1.3)

    # ------------------------------------------------------------------
    # Bottom Panel: Memory-Safe Sequential Checkpointed Head Loss vs. Naive
    # ------------------------------------------------------------------
    ax2 = axes[1]
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    ax2.set_title("(b) Memory-Safe Checkpointed Sequential Head Loss (Peak Alloc: +136.9 MB vs. ~1.61 GB Naive)", fontweight="bold", pad=6)

    # Naive strip
    _box(ax2, 0.01, 0.58, 0.20, 0.34, "Naive Stacked MTP\nStores [4, 4, 512, 49152]\nfp32 CE activations", fc="#fee2e2", ec="#b91c1c", fontsize=6.9, fontweight="bold", text_color="#7f1d1d")
    _box(ax2, 0.255, 0.58, 0.49, 0.34, "4 Simultaneous Logit Buffers Held Until Backward Ends\n4 x 402.6 MB = ~1,610 MB Extra VRAM  ->  ~6.7–7.0 GB Risk on 8 GB GPU", fc="#fef2f2", ec="#dc2626", fontsize=7.0, text_color="#991b1b")
    _box(ax2, 0.79, 0.58, 0.20, 0.34, "HIGH VRAM RISK\nWindows Shared\nMemory Spill", fc="#fecaca", ec="#991b1b", fontsize=6.9, fontweight="bold", text_color="#7f1d1d")
    _arrow(ax2, 0.215, 0.75, 0.250, 0.75, color="#b91c1c")
    _arrow(ax2, 0.750, 0.75, 0.785, 0.75, color="#b91c1c")

    # Checkpointed Sequential strip
    _box(ax2, 0.01, 0.08, 0.20, 0.40, "Ours (Gloeckle-Style)\nSave only h_t [4,512,576]\n(~2.3 MB per head)", fc="#dcfce7", ec="#15803d", fontsize=6.9, fontweight="bold", text_color="#14532d")
    _box(ax2, 0.255, 0.08, 0.135, 0.40, "Head 1\nlm_head + CE\nFree 402 MB", fc="#eff6ff", ec="#1d4ed8", fontsize=6.8)
    _box(ax2, 0.432, 0.08, 0.135, 0.40, "Head 2\nlm_head + CE\nFree 402 MB", fc="#eff6ff", ec="#1d4ed8", fontsize=6.8)
    _box(ax2, 0.610, 0.08, 0.135, 0.40, "Heads 3 & 4\nlm_head + CE\nFree 402 MB", fc="#eff6ff", ec="#1d4ed8", fontsize=6.8)
    _box(ax2, 0.79, 0.08, 0.20, 0.40, "VERIFIED SAFE\n5,215 MB Alloc\n(+136.9 MB vs Base)\nExact Grads (pytest)", fc="#bbf7d0", ec="#15803d", fontsize=6.8, fontweight="bold", text_color="#14532d")

    _arrow(ax2, 0.215, 0.28, 0.250, 0.28, color="#15803d")
    _arrow(ax2, 0.395, 0.28, 0.427, 0.28, color="#1d4ed8")
    _arrow(ax2, 0.572, 0.28, 0.605, 0.28, color="#1d4ed8")
    _arrow(ax2, 0.750, 0.28, 0.785, 0.28, color="#15803d")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04)
    fig.savefig(out_dir / "fig4_pipeline_and_checkpointing.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(out_dir / "fig4_pipeline_and_checkpointing.pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    out_dir = Path("results/phase1/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig0_architecture_and_masking(out_dir)
    make_fig4_pipeline_and_checkpointing(out_dir)
    print(f"Generated polished architecture & pipeline diagrams in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
