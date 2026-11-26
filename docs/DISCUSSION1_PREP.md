# Discussion 1 (Week 11 Checkpoint) — Oral Defense Preparation Guide

Use this guide to walk the professor smoothly through the working code, exact mathematical formulations, verified `pytest` suite, controlled Phase 1 results, and Phase 2 `Seq-MTP` proposal. Every team member should be able to open and explain every line referenced below.

---

## 1. Quick Code Navigation Map (Exact File & Line References)

| Concept | Exact File & Lines | What to Point Out Live |
| :--- | :--- | :--- |
| **Locked Data Pipeline & Manifest** | [wikitext103.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/src/data/wikitext103.py#L120-L276), [data_manifest.json](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/results/data_manifest.json) | Article-boundary `<eos>` separation, seeded train article permutation (`split_seed=42`), early-stop at `32,000` blocks (`16.384M` tokens), untouched official val (`519` blocks) & test (`589` blocks), SHA-256 hashes, Windows `num_workers=0` safeguard. |
| **Shifted Targets & Valid-Position Masking** | [losses.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/src/models/losses.py#L16-L69) | `shift_logits = logits[:, :L-offset, :]`, `shift_targets = input_ids[:, offset:]`, `valid_mask = src_mask & tgt_mask` ($v_{b,t}^{(i)} = m_{b,t} \cdot m_{b,t+i}$), `ignore_index = -100`, fp32 CE cast normalized by `num_valid.clamp_min(1)`. |
| **Base NTP & No Double-Norm on Head 1** | [base_ntp.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/src/models/base_ntp.py#L72-L115) | `self.model.model(...).last_hidden_state` is ALREADY normalized by SmolLM2's final `RMSNorm`; fed straight into tied `lm_head` -> bit-exact parity with Hugging Face `AutoModelForCausalLM`. |
| **Shared Auxiliary Block (`MTPResidualBlock`)** | [mtp_blocks.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/src/models/mtp_blocks.py#L22-L47) | Position-wise `RMSNorm_out(x + W_2 SiLU(W_1 RMSNorm_in(x)))` (`664,704` params/block at `d=576`). Locked to be reused verbatim in Phase 2 `Seq-MTP`. |
| **Standard MTP ($k=4$), Weighted Loss & Checkpointed Head CE** | [standard_mtp.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/src/models/standard_mtp.py#L96-L202) | Normalized decaying weights $\tilde{w} = [0.5333, 0.2667, 0.1333, 0.0667]$; sequential per-head `lm_head + CE` wrapped in `checkpoint(..., use_reentrant=False)` avoids stacking `[k, B, L, V]` logits (+136.9 MB alloc VRAM instead of +1.6 GB!). |
| **Mandatory `pytest` Suite (`9/9 PASS`)** | [test_base_ntp.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/tests/test_base_ntp.py), [test_mtp.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/tests/test_mtp.py) | Oracle shifted-target test for $i=1..4$, tail + right/internal padding 0-loss/0-grad proof, backbone + all-4-head gradient flow, checkpointed vs. plain gradient identity, and `StandardMTP(w=[1,0,0,0]) == BaseNTP` parity. |
| **Unified Evaluator & Phase 1 Comparison** | [evaluator.py](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/src/evaluation/evaluator.py#L28-L166), [phase1_comparison.json](file:///c:/Education/Education/Selected%20Topics%20in%20AI%202/Project/results/phase1/phase1_comparison.json) | Same `evaluate_model()` runs on both `best.pt` checkpoints; exact Head-1 token count parity (`265,209` val / `300,979` test). |

---

## 2. Key Numbers to Know Cold (All Verified From Saved Logs)
- **Backbone:** `HuggingFaceTB/SmolLM2-135M` (`134,515,008` params, `d=576`, 30 layers, `V=49,152`, tied embeddings).
- **Standard MTP Overhead:** `+1,994,112` params (`+1.4824%`), total `136,509,120`.
- **Budget:** `800` steps × `8,192` tokens/step = `6,553,600` single-pass tokens (`40%` of train subset), `bf16`, RTX 5070 Laptop GPU (`8,124 MB` VRAM).
- **Base NTP (Step 800):** Val Loss `2.8429` (**PPL `17.16`**, Top-1 `44.77%`) | Test Loss `2.8016` (**PPL `16.47`**, Top-1 `45.40%`) | `749.87 s` (`8,740 tok/s`) | `5,078 / 5,356 MB` alloc/res VRAM.
- **Standard MTP (Step 800):** Val Loss `2.8997` (**PPL `18.17`**, Top-1 `44.03%`) | Test Loss `2.8611` (**PPL `17.48`**, Top-1 `44.61%`) | `924.31 s` (`7,090 tok/s`, `1.23x`) | `5,215 / 5,714 MB` alloc/res VRAM (`+137 MB` alloc).
- **Standard MTP Per-Head Test Top-1 Collapse:** Head 1 `44.61%` $\to$ Head 2 `17.15%` $\to$ Head 3 `10.58%` $\to$ Head 4 `7.93%` (Mean future $i=2..4$: **`11.89%`**).

---

## 3. High-Scoring Answers to Tough Professor Q&A

### Q1: *"Why did Standard MTP get WORSE Head-1 perplexity (`17.48` vs. `16.47`) than Base NTP? Did you have a bug?"*
**Answer:**
1. **First, prove there is NO bug:** Point to our exact step-0 parity (`Val PPL = 21.9479` identically for Base NTP and Standard MTP), our 9/9 passing `pytest` suite—specifically `test_standard_mtp_zero_aux_weights_exact_parity_with_base_ntp`—and the fact that all 4 heads converged smoothly across all 800 steps (`Head 2: 7.60 -> 5.46`, `Head 3: 8.46 -> 6.25`, `Head 4: 8.54 -> 6.57`).
2. **Then give the 3 exact scientific reasons:**
   - **Small-scale capacity bottleneck (Gloeckle et al., ICML 2024):** The original MTP paper showed that MTP yields gains mainly at larger scales (7B–13B), whereas smaller trunks can suffer slight next-token PPL degradation because a compact `d=576` representation must simultaneously serve 4 horizons.
   - **Cold-start & multi-modal auxiliary gradient noise:** Newly initialized heads 2–4 start at high loss (`7.60–8.54`) and try to predict $x_{t+2..t+4}$ *without* knowing $x_{t+1..t+i-1}$, sending high-entropy gradients into the pretrained trunk.
   - **Normalized loss scaling ($\tilde{w}_1 = 0.5333$):** Within a fixed 800-step budget, normalizing `[1.0, 0.5, 0.25, 0.125]` allocates `46.7%` of the gradient budget to auxiliary heads instead of 100% to Head 1.
3. **Bridge to Phase 2:** This honest empirical result directly motivates `Seq-MTP`, which reduces auxiliary entropy via causal token conditioning!

### Q2: *"How do you prove there is zero data leakage, no shifting off-by-one error, and no masking bug?"*
**Answer:**
- **Data split isolation:** `results/data_manifest.json` logs the exact HF commit SHA (`b08601e0`) and SHA-256 checksums of official untouched `validation` (60 articles) and `test` (62 articles) vs. `train` (3,865 sampled articles). `phase1_compare.py` asserts identical Head-1 valid token counts across models (`265,209` val, `300,979` test).
- **Token-count arithmetic check:** In `phase1_comparison.json`, valid token counts across heads 1–4 drop by *exactly* `519` per head on validation (`265,209 -> 264,690 -> 264,171 -> 263,652`) and *exactly* `589` per head on test (`300,979 -> 300,390 -> 299,801 -> 299,212`), matching the exact block counts (`519` val blocks, `589` test blocks) where tail length shrinks by 1 per offset!
- **Automated unit proofs (`tests/test_mtp.py`):**
  - `test_shifted_target_alignment_all_four_heads` builds oracle logits targeting `x_{t+i}` and asserts loss `< 1e-6` at offset `i` and `> 10.0` at any other offset (impossible if off by 1!).
  - `test_valid_position_masking_tail_and_padding_zero_loss_and_grad` adds `+999.0` noise to all tail and padded logits (right AND internal padding), asserts **exact `0.0` loss change** (`atol=0, rtol=0`), and asserts **`logits.grad[~expected_valid] == 0.0`**.

### Q3: *"Why would comparing teacher-forced `Seq-MTP` Head 2–4 accuracy against Standard MTP be unfair, and how does your evaluation prevent that?"*
**Answer:**
- **The Leakage Trap:** During training, `Seq-MTP` feeds the ground-truth shifted embedding $\text{Emb}(x_{t+1})$ into Head 2 to predict $x_{t+2}$. If you evaluated `Seq-MTP` with teacher forcing at test time, Head 2 would effectively just be doing *next-token prediction* given the true $x_{t+1}$, whereas Standard MTP Head 2 only sees $x_{\le t}$! Comparing those two numbers would be completely invalid (data leakage at evaluation).
- **Our Strictly Fair Protocol:**
  1. Teacher-forced per-head losses are logged **only as training diagnostics**—never in the head-to-head comparison table.
  2. Our pre-registered primary metrics are **100% free-running (zero ground-truth peeking beyond $x_{\le t}$)**:
     - **Free-Running Autoregressive-Draft Top-1 Accuracy** (Heads 2–4): Head 1 predicts $\hat{x}_{t+1} = \arg\max z_t^{(1)}$, which is fed into Head 2 to predict $\hat{x}_{t+2}$, which is fed into Head 3 to predict $\hat{x}_{t+3}$, etc. Both Standard MTP and `Seq-MTP` see the **exact same context $x_{\le t}$**!
     - **Mean Self-Speculative Acceptance Length ($\tau$):** Measures actual consecutive tokens verified per target forward pass under greedy self-speculative decoding.

### Q4: *"How did you keep $k=4$ MTP VRAM within +137 MB of Base NTP when the vocabulary is 49,152?"*
**Answer:**
- A single fp32 `[4, 512, 49152]` logit tensor is ~402 MB; holding 4 heads' activations simultaneously for backprop would add ~1.6 GB and risk spilling into Windows Shared GPU Memory on an 8 GB GPU.
- Following Gloeckle et al. (2024), `StandardMTPModel._compute_head_loss` computes each head's `lm_head + CE` sequentially wrapped in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (`standard_mtp.py`, lines 103–121). Only the tiny `[4, 512, 576]` hidden state (~2.3 MB) is saved across heads; `lm_head` is recomputed one head at a time during backward. `test_checkpointed_head_loss_matches_uncheckpointed_exactly` proves gradients are numerically identical!

### Q5: *"In Phase 2, how will you prove any gain from `Seq-MTP` comes from causal token conditioning and NOT just extra parameters in $W_{\text{proj},i}$?"*
**Answer:**
- **Ablation 1 (Parameter-Matched No-Conditioning Control):** Keeps the exact same $W_{\text{proj},i}$ and `MTPResidualBlock` architecture and parameter count, but zeroes out $\text{Emb}(x_{t+i-1})$. If accuracy drops back to Standard MTP, the gain is proven to come from causal conditioning, not parameters!
- **Ablation 2 (Weight-Tied Recurrent `Seq-MTP`):** Shares ONE `(W_proj, MTPResidualBlock)` across depths $i = 2, 3, 4$, using **fewer** extra parameters than Standard MTP (`~1.33M` vs. `1.99M`), cleanly proving whether sequential conditioning beats Standard MTP even at lower parameter budget.
