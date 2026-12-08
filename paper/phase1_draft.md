# Phase 1 Research Paper Draft: Controlled Implementation and Empirical Analysis of Multi-Token Prediction on SmolLM2-135M, with a Causal Sequential Improvement Proposal (`Seq-MTP`)

**Course:** AIE417 — Selected Topics in AI (*Week 11 Technical Checkpoint*)  
**Compiled IEEE PDF:** `paper/phase1_draft.pdf` | **Logged Artifacts:** `results/phase1/phase1_comparison.json`, `results/data_manifest.json`, `tests/test_mtp.py`

---

## Abstract
Standard autoregressive language models are trained exclusively with Next-Token Prediction (NTP), optimizing myopic one-step-ahead likelihoods. Multi-Token Prediction (MTP) augments a shared Transformer trunk with $k \ge 2$ output heads that predict tokens at future offsets $t+1, \dots, t+k$ simultaneously. In Phase 1 of this project, we build a strictly controlled, reproducible experimental pipeline on `HuggingFaceTB/SmolLM2-135M` and `WikiText-103-raw-v1`, implement both a Base NTP ($k=1$) baseline and a Standard Parallel MTP ($k=4$) model with memory-safe checkpointed per-head cross-entropy, verify exact target shifting, padding/tail masking, gradient flow, and zero-weight parity via a 9-test `pytest` suite, and execute an 800-step (`6.55M`-token) matched comparison on an 8 GB consumer GPU (`RTX 5070 Laptop GPU`, T4-feasible). Empirically, Standard Parallel MTP adds only `1.48%` parameters (`+1.99M`), `+136.9 MB` allocated VRAM, and `1.23x` wall-clock training time, but incurs `+1.01` test perplexity degradation on Head 1 (`17.48` vs. `16.47`) while suffering an **82% relative future-horizon accuracy collapse** (`44.61%` at $t+1$ down to `17.15%`, `10.58%`, and `7.93%` at $t+2, t+3, t+4$). Grounded in these measurements, we propose **Causal Sequential MTP (`Seq-MTP`)** for Phase 2—conditioning each depth $i \ge 2$ on the preceding depth's representation and shifted token embedding—and pre-register a strictly leak-free free-running evaluation protocol alongside two parameter-controlled ablations.

---

## 1. Introduction
Autoregressive Transformers typically learn language modeling by maximizing the next-token likelihood $P(x_{t+1} \mid x_{\le t})$. While simple, one-step supervision can under-utilize long-horizon representations and provides no native mechanism for multi-token drafting. Multi-Token Prediction (MTP) (Gloeckle et al., 2024; Stern et al., 2018; Qi et al., 2020) addresses this by attaching $k$ prediction heads to a shared backbone so position $t$ jointly predicts $(x_{t+1}, \dots, x_{t+k})$.

However, deploying standard parallel MTP on resource-constrained small language models ($\sim 135\text{M}$ parameters) exposes two well-documented challenges: (1) trunk capacity contention and noisy auxiliary gradients from cold-started future heads, and (2) severe *multi-modal feature uncertainty* when independent parallel heads attempt to forecast $x_{t+2}, x_{t+3}, x_{t+4}$ without conditioning on intermediate token choices $x_{t+1:t+i-1}$ (Li et al., 2024; DeepSeek-AI, 2024). In Phase 1, we construct a rigorous Base NTP vs. Standard MTP benchmark to quantify these effects precisely and motivate our Phase 2 architectural improvement.

---

## 2. Experimental Setup & Reproducibility Controls

![End-to-End Experimental Control Pipeline and Memory-Safe Checkpointed Sequential Head Loss](../results/phase1/figures/fig4_pipeline_and_checkpointing.png)
*Figure 1: (a) End-to-end fair-control experimental pipeline shared verbatim across all models. (b) Memory-safe Gloeckle-style checkpointed sequential head loss limiting peak allocated VRAM overhead to +136.9 MB instead of ~1.61 GB.*

To guarantee fair attribution, Base NTP and Standard MTP share identical data splits, tokenizer, sequence length, starting weights, optimizer schedule, and Head-1 evaluation code:

- **Backbone:** `HuggingFaceTB/SmolLM2-135M` (Allal et al., 2025) — modern Llama-style causal Transformer (`30` layers, `hidden_size = 576`, GQA, RoPE, SwiGLU, `vocab_size = 49,152`, tied input/output embeddings, `134,515,008` deduplicated parameters).
- **Dataset & Locked Splits (`results/data_manifest.json`):** `Salesforce/wikitext` (`wikitext-103-raw-v1`, Hub revision `b08601e04326c79dfdd32d625aee71d232d685c3`; Merity et al., 2017). Raw rows are reconstructed into complete Wikipedia articles delimited by `<eos>` (`token_id = 0`) and packed into contiguous blocks of length $L = 512$:
  - **Train:** `32,000` blocks (`16,384,000` tokens across `3,865` uniformly sampled articles, `split_seed = 42`, SHA-256 `37a31ebf...`).
  - **Validation:** `519` blocks (`265,728` tokens; 100% of official 60-article split; `265,209` valid Head-1 pairs, SHA-256 `9dff7696...`).
  - **Test:** `589` blocks (`301,568` tokens; 100% of official 62-article split; `300,979` valid Head-1 pairs, SHA-256 `b278eacd...`).
- **Locked Compute Budget:** `800` optimizer steps with `micro_batch_size = 4`, `grad_accum_steps = 4` (effective batch size `16` sequences = `8,192` tokens/step $\implies$ **`6,553,600` tokens** processed strictly single-pass at `0.40` of the train subset).
- **Optimizer & Precision:** `AdamW` ($\beta_1 = 0.9, \beta_2 = 0.95$, weight decay `0.01` excluding 1D norms/biases, gradient clip `1.0`), `backbone_lr = 5e-5`, `head_lr = 2e-4` (for newly initialized MTP heads), `50`-step linear warmup, cosine decay to `0.1 × lr`, seed `42`, auto-detected `torch.bfloat16` (falling back automatically to `float16 + GradScaler` on Colab/Kaggle T4).
- **Hardware:** `NVIDIA GeForce RTX 5070 Laptop GPU` (`8,123.75 MB` VRAM, Compute Capability `12.0`, PyTorch `2.11.0+cu128`, CUDA `12.8`, `transformers 5.3.0`). Keeping peak reserved VRAM at `5,714 MB` guarantees full feasibility on both 8 GB consumer GPUs and 16 GB Colab/Kaggle T4 instances.

---

## 3. Standard MTP Formulation & Verification

![Standard Parallel MTP vs Proposed Seq-MTP Architecture and Exact Shifting/Masking Matrix](../results/phase1/figures/fig0_architecture_pipeline.png)
*Figure 2: (a) Architectural comparison between Phase 1 Standard Parallel MTP and proposed Phase 2 Causal Sequential MTP (`Seq-MTP`). (b) Exact target shifting and valid-position mask $v_{b,t}^{(i)} = m_{b,t} \cdot m_{b,t+i}$ on a length-$L=8$ sequence with two right-padding tokens.*

### 3.1 Architecture ($k = 4$ Heads, Shared Unembedding, No Double-Norm)
Let $h = f_\theta(x_{0:L-1}) \in \mathbb{R}^{B \times L \times d}$ be `model.model(x, m).last_hidden_state`, which in `SmolLM2` is already normalized by the backbone's final `RMSNorm`. Let $W_U \in \mathbb{R}^{V \times d}$ denote the shared tied unembedding matrix:
- **Head 1 ($i = 1$):** Feeds $h$ directly into $W_U$ with no redundant normalization:
  $$z_t^{(1)} = W_U h_t$$
  This guarantees exact numerical parity with Base NTP at step 0 (`Val Loss = 3.088673`, `PPL = 21.9479`, `Top-1 = 42.05%` identically for both models).
- **Auxiliary Heads ($i \in \{2, 3, 4\}$):** Each head applies an independent lightweight position-wise residual SiLU MLP block (`MTPResidualBlock`) followed by shared $W_U$:
  $$h_t^{(i)} = \text{RMSNorm}_{\text{out},i}\!\left(h_t + W_{2,i}\,\text{SiLU}\!\left(W_{1,i}\,\text{RMSNorm}_{\text{in},i}(h_t)\right)\right), \qquad z_t^{(i)} = W_U h_t^{(i)}$$
  Adding 3 blocks at $d = 576$ introduces $3 \times (2d^2 + 2d) = 1{,}994{,}112$ parameters (`+1.4824%` over Base NTP).

### 3.2 Shifted Targets, Valid-Position Masking & Weighted Cross-Entropy
For batch input IDs $x \in \mathbb{Z}^{B \times L}$, attention mask $m \in \{0, 1\}^{B \times L}$, and offset $i \in \{1, \dots, k\}$:
- Source positions $t \in \{0, \dots, L - 1 - i\}$ predict shifted targets $x_{t+i}$ (tail positions $t + i \ge L$ are excluded).
- Valid-position mask $v_{b,t}^{(i)} = m_{b,t} \cdot m_{b,t+i}$ maps all invalid/padded pairs to `ignore_index = -100`:
  $$\mathcal{L}_i = \frac{\sum_{b=1}^{B} \sum_{t=0}^{L-1-i} v_{b,t}^{(i)} \cdot \text{CE}\!\left(z_{b,t}^{(i)},\, x_{b,t+i}\right)}{\max\!\left(1,\; \sum_{b=1}^{B} \sum_{t=0}^{L-1-i} v_{b,t}^{(i)}\right)}, \qquad \mathcal{L}_{\text{MTP}} = \sum_{i=1}^{k} \tilde{w}_i \mathcal{L}_i$$
  with normalized geometrically decaying weights $w = [1.0, 0.5, 0.25, 0.125] \implies \tilde{w} = [0.5333, 0.2667, 0.1333, 0.0667]$.

### 3.3 Memory-Safe Sequential Head Loss
Materializing a `[k, B, L, V]` logits tensor across $k=4, V=49{,}152$ would consume $>1.6\text{ GB}$ of fp32 CE activations. Inspired by Gloeckle et al. (2024), we compute each head's `lm_head + CE` sequentially wrapped in non-reentrant `torch.utils.checkpoint.checkpoint`, freeing each `[B, L, V]` buffer before the next head. This reduces Standard MTP's peak allocated VRAM overhead to just **`+136.94 MB`** above Base NTP while preserving mathematically identical gradients.

### 3.4 Mandatory Unit Test Verification (`pytest -v`: `9/9 PASSED`)

#### Table I: Summary of Mandatory Automated Verification Suite (`9/9 PASSED`)

| Verification Property | Assertion Verified in `pytest` |
| :--- | :--- |
| **Base NTP HF Parity** | Logits & loss match `AutoModelForCausalLM` within `< 1e-6` (proves no double-norm) |
| **Shifted Target Alignment** | Oracle logits for $i \in \{1..4\}$ yield loss `< 1e-6`; wrong offset yields `> 10.0` |
| **Tail + Padding Masking** | `+999` noise on tail/right/internal pads $\implies \Delta \mathcal{L} = 0.0$, $\nabla = 0.0$ |
| **Full Gradient Flow** | Non-zero finite gradients on every trunk & aux-head parameter (both checkpointed & plain) |
| **Checkpointed Exactness** | Checkpointed vs. plain head loss match every gradient within `1e-6` |
| **Zero-Weight Parity** | `StandardMTP(w=[1,0,0,0])` matches `BaseNTP` logits, loss, and trunk gradients identically |
| **Param & LR Accounting** | Deduplicated tied weights; `5e-5` backbone vs. `2e-4` aux heads |

---

## 4. Phase 1 Controlled Results: Base NTP vs. Standard MTP

Both saved `best.pt` checkpoints (step 800) were evaluated using the exact same unified evaluator (`scripts/phase1_compare.py`, logged in `results/phase1/phase1_comparison.json`):

### Table II: Matched 800-Step Comparison on WikiText-103-raw-v1 (Seed `42`, Unified Head-1 Evaluation)

| Metric | Base NTP ($k=1$) | Standard MTP ($k=4$, Head 1) | Delta (MTP $-$ Base) |
| :--- | :---: | :---: | :---: |
| **Total Parameters** | `134,515,008` | `136,509,120` | `+1,994,112 (+1.48%)` |
| **Step-0 Val Loss / PPL** | `3.0887` / `21.95` | `3.0887` / `21.95` | `0.0000` / `0.00` *(exact parity)* |
| **Best Val Loss (Head 1)** | **`2.8429`** | `2.8997` | `+0.0568` |
| **Best Val Perplexity** | **`17.1649`** | `18.1683` | `+1.0034` |
| **Best Val Top-1 Accuracy** | **`44.77%`** | `44.03%` | `-0.74 pp` |
| **Official Test Loss (Head 1)** | **`2.8016`** | `2.8611` | `+0.0595` |
| **Official Test Perplexity** | **`16.4706`** | `17.4803` | `+1.0097` |
| **Official Test Top-1 Accuracy** | **`45.40%`** | `44.61%` | `-0.78 pp` |
| **Pure Train Wall Time** | **`749.87 s` (12.50 m)** | `924.31 s` (15.41 m) | `1.23x` |
| **Throughput (`bf16`)** | **`8,739.7 tok/s`** | `7,090.3 tok/s` | `-18.9%` |
| **Peak VRAM (Alloc / Reserved)** | **`5,078.5 / 5,356.0 MB`** | `5,215.4 / 5,714.0 MB` | `+136.9 / +358.0 MB` |

### Table III: Standard MTP Per-Head Diagnostics (Step 800, Official Splits)

| Head (Offset) | Val Loss | Val PPL | Val Top-1 Acc | Val Valid Tokens | Test Loss | Test PPL | Test Top-1 Acc | Test Valid Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Head 1 ($t+1$)** | `2.8997` | `18.17` | `44.03%` | `265,209` | `2.8611` | `17.48` | `44.61%` | `300,979` |
| **Head 2 ($t+2$)** | `5.4583` | `234.70` | `17.22%` | `264,690` | `5.4839` | `240.79` | `17.15%` | `300,390` |
| **Head 3 ($t+3$)** | `6.2528` | `519.45` | `10.74%` | `264,171` | `6.2878` | `537.99` | `10.58%` | `299,801` |
| **Head 4 ($t+4$)** | `6.5700` | `713.39` | `7.96%` | `263,652` | `6.6106` | `742.90` | `7.93%` | `299,212` |
| **Mean Future ($i=2..4$)** | — | — | **`11.97%`** | — | — | — | **`11.89%`** | — |

![Validation Learning Curves](../results/phase1/figures/fig1_val_curves.png)
*Figure 3: Validation Head-1 cross-entropy loss and perplexity across steps 0–800.*

![Standard MTP Per-Head Horizon Degradation](../results/phase1/figures/fig2_horizon_degradation.png)
*Figure 4: Standard parallel MTP loss surge and 82% relative Top-1 accuracy collapse at horizons $i \ge 2$.*

![Compute and Memory Trade-Off](../results/phase1/figures/fig3_compute_memory.png)
*Figure 5: Training time, throughput, and peak GPU VRAM comparison under checkpointed sequential head loss.*

### 4.1 Scientific Analysis of Observed Limitations
1. **Why Standard MTP Trails Base NTP by `+1.01` Test PPL on Head 1:**
   - **Small-Scale Capacity Bottleneck:** Gloeckle et al. (2024) documented that MTP benefits emerge primarily at larger scales (7B–13B), whereas smaller trunks ($\le 1.3\text{B}$) can experience slight next-token PPL degradation because limited hidden dimension (`d = 576`) must simultaneously encode 4 distinct future horizons.
   - **Cold-Start Auxiliary Gradient Noise:** At step 0, randomly initialized heads 2–4 exhibit very high cross-entropy (`7.60`, `8.46`, `8.54`), injecting high-variance gradients into the pretrained trunk during early adaptation.
   - **Normalized Head-1 Gradient Scaling:** Normalizing `[1.0, 0.5, 0.25, 0.125]` sets $\tilde{w}_1 = 0.5333$, devoting `46.67%` of total objective weight to harder future horizons within a fixed 800-step budget.
2. **Severe Future-Horizon Accuracy Collapse (`44.61% -> 7.93%`):**
   - Table III and Figure 4 expose the fundamental structural flaw of parallel MTP: predicting $x_{t+2}, x_{t+3}, x_{t+4}$ independently from $h_t$ ignores the conditional chain $P(x_{t+i} \mid x_{\le t}, x_{t+1:t+i-1})$. Without knowing which token was selected at $t+1$, Head 2 averages over all plausible continuations (multi-modal feature uncertainty; Li et al., 2024), collapsing test Top-1 accuracy to `17.15%` at $t+2$ and `7.93%` at $t+4$ (mean future-horizon accuracy `11.89%`).

---

## 5. Phase 2 Proposal: Causal Sequential MTP (`Seq-MTP`)

### 5.1 Research Motivation & Citations
To resolve parallel MTP's multi-modal uncertainty while maintaining KV-cache-free lightweight heads, we propose **Causal Sequential MTP (`Seq-MTP`)**, grounded in four peer-reviewed/arXiv foundations:
- **Gloeckle et al. (ICML 2024, `arXiv:2404.19737`):** Establishes parallel MTP and sequential memory-safe head loss as our Phase 1 baseline.
- **DeepSeek-AI (2024, `arXiv:2412.19437`, DeepSeek-V3):** Demonstrates that replacing parallel MTP heads with a **sequential causal chain**—fusing depth $i-1$'s representation with the shared token embedding of $x_{t+i-1}$—preserves causal dependencies across prediction depths.
- **Li et al. (ICML 2024, `arXiv:2401.15077`, EAGLE):** Proves that conditioning future feature extrapolation on the shifted token embedding eliminates feature uncertainty and dramatically improves multi-step drafting accuracy.
- **Cai et al. (ICML 2024, `arXiv:2401.10774`, Medusa):** Characterizes parallel decoding head bottlenecks and multi-head verification acceptance length $\tau$.

### 5.2 Exact Architectural Delta Relative to Standard MTP
Head 1 remains identical ($h_t^{(1)} = h_t$, $z_t^{(1)} = W_U h_t$, no double-norm). For each depth $i \in \{2, 3, 4\}$, `Seq-MTP` fuses the previous depth's state $h_t^{(i-1)}$ with the shared token embedding $\text{Emb}(x_{t+i-1})$ (Figure 2a, bottom):
$$u_t^{(i)} = W_{\text{proj}, i}\!\Big(\big[\text{RMSNorm}(h_t^{(i-1)});\; \text{RMSNorm}(\text{Emb}(x_{t+i-1}))\big]\Big)$$
$$h_t^{(i)} = \text{MTPBlock}_i\!\left(u_t^{(i)}\right), \qquad z_t^{(i)} = W_U h_t^{(i)}$$
where $W_{\text{proj}, i} \in \mathbb{R}^{d \times 2d}$ projects the concatenated `[2d]` vector back to `d`, and `MTPBlock_i` is **strictly the exact same `MTPResidualBlock`** used in Standard MTP.

### 5.3 Pre-Registered Fair Evaluation Plan & Controlled Ablations
- **Anti-Leakage Rule:** Teacher-forced `Seq-MTP` Head 2–4 accuracy is **never** compared head-to-head against Standard MTP as a win (logged strictly as training diagnostics).
- **Pre-Registered Primary Target Metrics (Apples-to-Apples, 3 Seeds: `42, 123, 456`):**
  1. **Free-Running (Autoregressive-Draft) Mean Future-Horizon Top-1 Accuracy** (average across heads $i \in \{2, 3, 4\}$ when depth $i$ receives the model's own greedy prediction $\hat{x}_{t+i-1} = \arg\max z_t^{(i-1)}$).
  2. **Mean Self-Speculative Acceptance Length ($\tau \in [1, 4]$):** Average consecutive tokens verified per target forward pass under greedy self-speculative decoding, with Head-1 Test PPL as guardrail.

#### Table IV: Planned Phase 2 Controlled Ablations Isolating Mechanism vs. Parameters

| Planned Variant | Architectural Delta | Scientific Question Isolated |
| :--- | :--- | :--- |
| **Full `Seq-MTP`** | Per-depth $W_{\text{proj},i}$ + `MTPBlock_i` + $\text{Emb}(x_{t+i-1})$ | Full causal sequential conditioning chain |
| **Ablation 1 (No-Cond)** | Exact same params; zero out $\text{Emb}(x_{t+i-1})$ | Causal token conditioning vs. extra params/depth |
| **Ablation 2 (Weight-Tied)** | Share one $(W_{\text{proj}}, \text{MTPBlock})$ across $i=2..4$ (`~1.33M` extra params) | Sequential recurrence even with *fewer* params than Standard MTP (`1.99M`) |

---

## 6. Code Attribution & AI-Assisted Development Disclosure
In compliance with Section 6 of the project specification (full details in `docs/AI_DISCLOSURE.md`):
- **Reused Assets:** `HuggingFaceTB/SmolLM2-135M` backbone/tokenizer and `Salesforce/wikitext` (`wikitext-103-raw-v1`) via PyTorch & Hugging Face libraries.
- **Paper-Inspired Implementations:** Standard MTP (`src/models/standard_mtp.py`) and proposed `Seq-MTP` (`src/models/improved_mtp.py`) are implemented cleanly from scratch in PyTorch following Gloeckle et al. (2024), DeepSeek-AI (2024), and Li et al. (2024).
- **AI Assistance:** Google Antigravity assisted with architecture scaffolding, unit test authoring, plotting scripts, and draft formatting. Every architectural contract, fairness safeguard, and experimental run was verified directly by the team; zero empirical values are fabricated—all tables and figures are generated programmatically from logged GPU runs.

---

## References
1. F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, and G. Synnaeve, "Better & Faster Large Language Models via Multi-token Prediction," *ICML 2024*, `arXiv:2404.19737`.
2. DeepSeek-AI, "DeepSeek-V3 Technical Report," `arXiv:2412.19437`, 2024.
3. Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty," *ICML 2024*, `arXiv:2401.15077`.
4. T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao, "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," *ICML 2024*, `arXiv:2401.10774`.
5. M. Stern, N. Shazeer, and J. Uszkoreit, "Blockwise Parallel Decoding for Deep Autoregressive Models," *NeurIPS 2018*, `arXiv:1811.03115`.
6. W. Qi et al., "ProphetNet: Predicting Future N-gram for Sequence-to-Sequence Pre-training," *Findings of EMNLP 2020*, `arXiv:2001.04063`.
7. L. B. Allal et al., "SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model," `arXiv:2502.02737`, 2025.
8. S. Merity, C. Xiong, J. Bradbury, and R. Socher, "Pointer Sentinel Mixture Models," *ICLR 2017*, `arXiv:1609.07843`.
