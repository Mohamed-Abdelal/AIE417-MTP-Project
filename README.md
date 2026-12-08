# AIE417 — Multi-Token Prediction (MTP) & Causal Sequential MTP (`Seq-MTP`)

Controlled PyTorch implementation, unit verification suite, empirical benchmark, and Phase 2 architectural improvement proposal for **AIE417: Selected Topics in AI** (*Multi-Token Prediction Implementation and Student-Designed Model Improvement*).

> **Current Milestone — Phase 1 Complete (Week 11 Checkpoint):**  
> Matched **Base NTP ($k=1$)** vs. **Standard Parallel MTP ($k=4$)** on **`HuggingFaceTB/SmolLM2-135M`** and locked **`WikiText-103-raw-v1`** splits (`800` optimizer steps / `6,553,600` single-pass tokens, seed `42`, `bf16` on RTX 5070 8 GB — fully T4-feasible).

---

## 1. End-to-End System Pipeline

```mermaid
flowchart LR
    A["Pretrained Assets\nSmolLM2-135M +\nWikiText-103-raw-v1"] --> B["Deterministic Data Pipeline\nsrc/data/wikitext103.py\nresults/data_manifest.json"]
    B --> C1["Base NTP (k=1)\n134.52M params\n800 steps / 6.55M tok"]
    B --> C2["Standard MTP (k=4)\n136.51M params (+1.48%)\n800 steps / 6.55M tok"]
    T["Mandatory Test Suite\npytest -v (9/9 PASS)\nShifting, Masking, Parity"] -. "Verifies math\n& zero leakage" .-> C2
    C1 --> D["Unified Head-1 Evaluator\nscripts/phase1_compare.py\nExact Token-Count Parity"]
    C2 --> D
    D --> E["Raw JSON & CSV Logs\nresults/phase1/\nphase1_comparison.json"]
    E --> F["Programmatic Outputs\n300-DPI Figures +\nIEEE paper/phase1_draft.pdf"]
```

---

## 2. Phase 1 Controlled Results Summary (`results/phase1/phase1_comparison.json`)

Both saved `best.pt` checkpoints (step 800) were evaluated using the exact same `evaluate_model()` function over 100% of the official `WikiText-103-raw-v1` validation (`265,209` valid Head-1 pairs) and test (`300,979` valid Head-1 pairs) splits:

| Metric | Base NTP ($k=1$) | Standard MTP ($k=4$, Head 1) | Delta (MTP $-$ Base) |
| :--- | :---: | :---: | :---: |
| **Total Parameters** | `134,515,008` | `136,509,120` | `+1,994,112 (+1.48%)` |
| **Step-0 Val Loss / PPL** | `3.0887` / `21.95` | `3.0887` / `21.95` | `0.0000` *(exact parity)* |
| **Val Loss / PPL (Head 1)** | **`2.8429`** / **`17.16`** | `2.8997` / `18.17` | `+0.0568` / `+1.00` |
| **Val Top-1 Accuracy (Head 1)** | **`44.77%`** | `44.03%` | `-0.74 pp` |
| **Test Loss / PPL (Head 1)** | **`2.8016`** / **`16.47`** | `2.8611` / `17.48` | `+0.0595` / `+1.01` |
| **Test Top-1 Accuracy (Head 1)** | **`45.40%`** | `44.61%` | `-0.78 pp` |
| **Pure Train Wall Time (`bf16`)** | **`749.87 s` (12.50 m)** | `924.31 s` (15.41 m) | `1.23x` |
| **Throughput (`bf16`)** | **`8,739.7 tok/s`** | `7,090.3 tok/s` | `-18.9%` |
| **Peak VRAM (Alloc / Reserved)** | **`5,078 / 5,356 MB`** | `5,215 / 5,714 MB` | `+137 / +358 MB` |

### Standard MTP Per-Head Diagnostic Breakdown ($i = 1 \dots 4$)

| Head (Offset) | Val Loss | Val PPL | Val Top-1 Acc | Val Valid Tokens | Test Loss | Test PPL | Test Top-1 Acc | Test Valid Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Head 1 ($t+1$)** | `2.8997` | `18.17` | `44.03%` | `265,209` | `2.8611` | `17.48` | `44.61%` | `300,979` |
| **Head 2 ($t+2$)** | `5.4583` | `234.70` | `17.22%` | `264,690` | `5.4839` | `240.79` | `17.15%` | `300,390` |
| **Head 3 ($t+3$)** | `6.2528` | `519.45` | `10.74%` | `264,171` | `6.2878` | `537.99` | `10.58%` | `299,801` |
| **Head 4 ($t+4$)** | `6.5700` | `713.39` | `7.96%` | `263,652` | `6.6106` | `742.90` | `7.93%` | `299,212` |
| **Mean Future ($i=2..4$)** | — | — | **`11.97%`** | — | — | — | **`11.89%`** | — |

### Programmatic Phase 1 Figures

| Validation Learning Curves | Per-Head Horizon Collapse ($i=1..4$) | Compute & Peak VRAM Trade-Off |
| :---: | :---: | :---: |
| ![Validation Curves](results/phase1/figures/fig1_val_curves.png) | ![Horizon Collapse](results/phase1/figures/fig2_horizon_degradation.png) | ![Compute & Memory](results/phase1/figures/fig3_compute_memory.png) |

---

## 3. Architecture & Technical Pipelines

### 3.1 Deterministic Data Pipeline & Zero-Leakage Splits (`src/data/wikitext103.py`)

```mermaid
flowchart TD
    RAW["Salesforce/wikitext (wikitext-103-raw-v1)\nLocked Hub Revision: b08601e0"] --> SEG["Article Segmentation\nSplit on level-1 headers '= Title ='\nInsert <eos> (id=0) between articles"]
    SEG --> TR1["Train (29,444 articles)\nSeeded Permutation (split_seed=42)\nEarly-stop at 3,865 articles"]
    SEG --> VA1["Official Validation (60 articles)\n100% Untouched"]
    SEG --> TE1["Official Test (62 articles)\n100% Untouched"]
    TR1 --> TR2["32,000 blocks x 512 = 16,384,000 tok\n(800 steps = 6.55M tok -> 0.40 epoch single-pass)"]
    VA1 --> VA2["519 blocks x 512 = 265,728 tok\n(265,209 valid Head-1 pairs)"]
    TE1 --> TE2["589 blocks x 512 = 301,568 tok\n(300,979 valid Head-1 pairs)"]
    TR2 --> MAN["results/data_manifest.json\nSHA-256 checksums for all raw parquets & .npy splits"]
    VA2 --> MAN
    TE2 --> MAN
```

### 3.2 Base NTP ($k=1$) vs. Standard Parallel MTP ($k=4$) Architecture

Head 1 feeds `SmolLM2`'s already-normalized `last_hidden_state` directly into the shared tied `lm_head` (**no double-norm**, ensuring exact Step-0 parity with Base NTP). Heads $i \in \{2, 3, 4\}$ each apply a lightweight `MTPResidualBlock` (`664,704` params each) before reusing the shared `lm_head`:

```mermaid
flowchart LR
    IN["Input IDs x_0..x_{L-1}\nShape: [B, L]"] --> TRUNK["Shared SmolLM2-135M Trunk\n30 Layers (d=576, GQA, RoPE, SwiGLU)\nFinal RMSNorm applied internally"]
    TRUNK --> H["last_hidden_state h_t\nShape: [B, L, 576]"]

    H -->|"Head 1: Direct Path\n(NO Double-Norm)"| LM1["Shared Tied lm_head W_U\n[49152 x 576]"]
    LM1 --> Z1["z^(1) -> predicts x_{t+1}\nw_tilde_1 = 0.5333"]

    H --> B2["MTPResidualBlock_2\nRMSNorm -> fc1 -> SiLU -> fc2 + Res -> RMSNorm"] --> LM2["Shared W_U"] --> Z2["z^(2) -> predicts x_{t+2}\nw_tilde_2 = 0.2667"]
    H --> B3["MTPResidualBlock_3\n(664,704 params)"] --> LM3["Shared W_U"] --> Z3["z^(3) -> predicts x_{t+3}\nw_tilde_3 = 0.1333"]
    H --> B4["MTPResidualBlock_4\n(664,704 params)"] --> LM4["Shared W_U"] --> Z4["z^(4) -> predicts x_{t+4}\nw_tilde_4 = 0.0667"]
```

### 3.3 Shifted Targets, Valid-Position Masking & Memory-Safe Sequential Head Loss

For every head offset $i \in \{1, \dots, 4\}$, `src/models/losses.py` slices source logits to `[:L-i]` against targets `[i:]` and masks invalid pairs via $v_{b,t}^{(i)} = m_{b,t} \cdot m_{b,t+i}$ (`ignore_index = -100`), guaranteeing exact `0.0` loss and `0.0` gradient on both tail ($t+i \ge L$) and padded positions. To avoid holding `[4, B, L, 49152]` fp32 CE activations (~1.6 GB), `StandardMTPModel` computes each head's `lm_head + CE` sequentially inside non-reentrant activation checkpointing (Gloeckle et al., ICML 2024):

```mermaid
sequenceDiagram
    participant T as Shared Trunk (30 Layers)
    participant H as Sequential Head Loop (i = 1..4)
    participant M as GPU VRAM (RTX 5070 8 GB)

    T->>M: Compute last_hidden_state h [4, 512, 576] (~2.3 MB)
    loop Forward: head i = 1, 2, 3, 4
        H->>M: Project h_i -> lm_head -> logits_i [4, 512, 49152] (~402 MB)
        H->>M: Masked shifted fp32 CE (v = m_t AND m_{t+i}) -> add w_tilde_i * L_i
        Note over H,M: Non-reentrant checkpoint FREES logits_i immediately!
    end
    loop Backward: head i = 4, 3, 2, 1
        H->>M: Recompute lm_head(h_i) one head at a time -> exact dL/dh_i & dL/dW_U
        Note over H,M: Peak VRAM overhead = +136.9 MB alloc (5,215 MB total)
    end
    H->>T: Accumulate exact summed trunk gradients -> AdamW step
```

### 3.4 Phase 2 Improvement Proposal: Causal Sequential MTP (`Seq-MTP`)

Motivated by Standard Parallel MTP's **82% relative Top-1 accuracy collapse** across horizons (`44.61% -> 7.93%`), Phase 2 introduces **Causal Sequential MTP (`Seq-MTP`)** (DeepSeek-V3 + EAGLE), conditioning depth $i \ge 2$ on $h_t^{(i-1)}$ fused with the shared token embedding $\text{Emb}(x_{t+i-1})$ while reusing the exact same `MTPResidualBlock`. Teacher-forced losses are logged strictly as training diagnostics; all head-to-head evaluations are **100% free-running**:

```mermaid
flowchart LR
    subgraph Train["Seq-MTP Training (Teacher-Forced, Masked)"]
        TH1["h_t^(1)"] --> TCAT2["Concat [RMSNorm(h^(1)); RMSNorm(Emb(x_{t+1}))]"]
        TCAT2 --> TP2["W_proj,2 (2d->d)"] --> TB2["MTPResidualBlock_2"] --> TH2["h_t^(2) -> z^(2)"]
        TH2 --> TCAT3["Fuse h^(2) + Emb(x_{t+2}) -> W_proj,3 -> MTPBlock_3 -> h_t^(3..4)"]
    end

    subgraph Eval["Pre-Registered Fair Eval (Zero Leakage, 3 Seeds)"]
        EH1["h_t^(1) -> argmax -> x_hat_{t+1}"] -->|"Feeds OWN prediction"| ECAT2["Fuse h^(1) + Emb(x_hat_{t+1})"]
        ECAT2 --> EH2["h_t^(2) -> argmax -> x_hat_{t+2}"] -->|"Feeds OWN prediction"| EH3["h_t^(3..4) -> x_hat_{t+3..4}"]
        EH3 --> MET["Primary Metrics:\n1) Free-Running Head 2-4 Top-1 Acc\n2) Self-Speculative Acceptance Length tau\n+ 2 Ablations (No-Cond & Weight-Tied)"]
    end
```

---

## 4. Repository Structure

```text
.
├── configs/
│   ├── base_ntp.yaml                 # Locked Base NTP (k=1) 800-step configuration
│   └── std_mtp.yaml                  # Locked Standard Parallel MTP (k=4) configuration
├── src/
│   ├── data/
│   │   └── wikitext103.py            # Deterministic WikiText-103-raw-v1 pipeline + SHA-256 manifest
│   ├── models/
│   │   ├── losses.py                 # Shared shifted-target & valid-position masked fp32 CE
│   │   ├── mtp_blocks.py             # Shared position-wise MTPResidualBlock (locked for Phase 2)
│   │   ├── base_ntp.py               # BaseNTPModel wrapper (no double-norm on Head 1)
│   │   └── standard_mtp.py           # StandardMTPModel (k=4, checkpointed sequential head loss)
│   ├── training/
│   │   └── trainer.py                # Unified step-budget trainer (auto bf16/fp16, VRAM/time telemetry)
│   ├── evaluation/
│   │   └── evaluator.py              # Unified Head-1 & sequential per-head (i=1..4) evaluator
│   └── utils/
│       └── reproducibility.py        # Deterministic seeding, AMP resolution, hardware telemetry
├── tests/
│   ├── test_base_ntp.py              # HF CausalLM parity & padding masking tests
│   └── test_mtp.py                   # Shifted targets, tail+padding 0-grad, grad flow & parity tests
├── scripts/
│   ├── prepare_data.py               # Build fixed splits, cache SmolLM2-135M, write data_manifest.json
│   ├── train.py                      # Unified CLI training entrypoint
│   ├── evaluate.py                   # Standalone checkpoint evaluation CLI
│   ├── phase1_compare.py             # Unified parity eval across saved best.pt checkpoints
│   ├── make_phase1_plots.py          # Programmatic 300-DPI PNG + vector PDF empirical plots
│   ├── make_phase1_diagrams.py       # Programmatic vector architecture & pipeline diagrams
│   └── ta_demo_phase1.py             # Fast (<10s) live verification & Phase 1 summary CLI
├── results/
│   ├── data_manifest.json            # Exact HF revision, split counts & SHA-256 hashes
│   └── phase1/
│       ├── base_ntp_metrics.json     # Full 800-step Base NTP telemetry & metrics
│       ├── std_mtp_metrics.json      # Full 800-step Standard MTP telemetry & metrics
│       ├── phase1_comparison.json    # Unified standalone Head-1 + per-head comparison
│       ├── base_ntp_seed42/          # Per-step train_history.csv, eval_history.csv, metrics.json
│       ├── std_mtp_seed42/           # Per-step train_history.csv, eval_history.csv, metrics.json
│       └── figures/                  # fig0_architecture_pipeline, fig1..fig3 plots, fig4_pipeline_and_checkpointing (.png/.pdf)
├── paper/
│   ├── phase1_draft.pdf              # Compiled 4-page IEEE two-column Phase 1 paper
│   ├── phase1_draft.tex              # IEEEtran LaTeX source
│   ├── phase1_draft.md               # Markdown mirror of Phase 1 draft
│   └── references.bib                # Verified BibTeX references
├── docs/
│   └── AI_DISCLOSURE.md              # Code attribution & AI-assisted development disclosure
├── pyproject.toml
└── requirements.txt
```

---

## 5. Verification & Reproduction Commands

### Quick Verification (`< 20 seconds`, 100% Offline)
```powershell
# 1. Run mandatory unit test suite (9/9 tests)
python -u -m pytest -v

# 2. Print manifest checksums, live L=8 shifting/masking proof, and Phase 1 comparison tables
python -u scripts/ta_demo_phase1.py
```

### Full End-to-End Phase 1 Reproduction
```powershell
# 1. Install dependencies (Python 3.10+, CUDA-enabled PyTorch)
pip install -r requirements.txt

# 2. Download WikiText-103-raw-v1, cache SmolLM2-135M, pack splits & write results/data_manifest.json
python -u scripts/prepare_data.py --config configs/base_ntp.yaml --cache_model

# 3. Verify all 9 unit tests
python -u -m pytest -v

# 4. Train Base NTP baseline (800 steps, seed 42; ~12.5 min on RTX 5070 / ~25 min on T4)
python -u scripts/train.py --config configs/base_ntp.yaml --summary_copy results/phase1/base_ntp_metrics.json

# 5. Train Standard Parallel MTP (k=4, 800 steps, seed 42; ~15.4 min on RTX 5070 / ~30 min on T4)
python -u scripts/train.py --config configs/std_mtp.yaml --summary_copy results/phase1/std_mtp_metrics.json

# 6. Run unified standalone evaluation parity check across both saved best.pt checkpoints
python -u scripts/phase1_compare.py

# 7. Regenerate all 5 Phase 1 empirical plots & architecture/pipeline diagrams programmatically
python -u scripts/make_phase1_plots.py
python -u scripts/make_phase1_diagrams.py
```

---

## 6. Academic Integrity & Attribution
See [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md) for a complete, transparent breakdown of reused pretrained models/datasets, paper-adapted PyTorch implementations, original engineering modules, and AI-assisted development disclosure. All empirical metrics, tables, and plots are generated programmatically from logged GPU runs with zero fabricated values.
