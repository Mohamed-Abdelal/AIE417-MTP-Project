# AIE417 — Multi-Token Prediction (MTP) & Causal Sequential MTP (`Seq-MTP`)

Controlled implementation, unit verification, empirical analysis, and Phase 2 causal sequential improvement proposal for **AIE417: Selected Topics in AI** (*Multi-Token Prediction Implementation and Student-Designed Model Improvement*).

> **Current Milestone:** **Phase 1 Frozen & Verified (Week 11 Checkpoint)** — Base NTP (`k=1`) vs. Standard Parallel MTP (`k=4`) on `HuggingFaceTB/SmolLM2-135M` and locked `WikiText-103-raw-v1` splits (`800` steps / `6,553,600` single-pass tokens, seed `42`).

---

## Phase 1 Controlled Results Summary (`results/phase1/phase1_comparison.json`)

| Metric | Base NTP ($k=1$) | Standard MTP ($k=4$, Head 1) | Delta (MTP $-$ Base) |
| :--- | :---: | :---: | :---: |
| **Total Parameters** | `134,515,008` | `136,509,120` | `+1,994,112 (+1.48%)` |
| **Step-0 Val Loss / PPL** | `3.0887` / `21.95` | `3.0887` / `21.95` | `0.0000` *(exact parity)* |
| **Val Loss / PPL (Head 1)** | **`2.8429`** / **`17.16`** | `2.8997` / `18.17` | `+0.0568` / `+1.00` |
| **Val Top-1 Acc (Head 1)** | **`44.77%`** | `44.03%` | `-0.74 pp` |
| **Test Loss / PPL (Head 1)** | **`2.8016`** / **`16.47`** | `2.8611` / `17.48` | `+0.0595` / `+1.01` |
| **Test Top-1 Acc (Head 1)** | **`45.40%`** | `44.61%` | `-0.78 pp` |
| **Pure Train Time (`bf16`)** | **`749.87 s` (12.50 m)** | `924.31 s` (15.41 m) | `1.23x` |
| **Throughput (`bf16`)** | **`8,739.7 tok/s`** | `7,090.3 tok/s` | `-18.9%` |
| **Peak VRAM (Alloc / Res)** | **`5,078 / 5,356 MB`** | `5,215 / 5,714 MB` | `+137 / +358 MB` |

**Standard MTP Per-Head Test Breakdown ($i = 1 \dots 4$):**
- Head 1 ($t+1$): Loss `2.8611` | Top-1 **`44.61%`**
- Head 2 ($t+2$): Loss `5.4839` | Top-1 **`17.15%`**
- Head 3 ($t+3$): Loss `6.2878` | Top-1 **`10.58%`**
- Head 4 ($t+4$): Loss `6.6106` | Top-1 **`7.93%`**
- **Mean Future Horizon ($i=2..4$):** **`11.89%`** *(82% relative drop from Head 1 $\to$ Head 4, directly motivating Phase 2 `Seq-MTP`)*

---

## Quick Verification & Live TA Discussion 1 Demo (`< 15 seconds`)

```powershell
# 1. Run mandatory unit test suite (9/9 tests: shifting, tail+padding masking, grad flow, parity)
python -u -m pytest -v

# 2. Run 15-second live TA Discussion 1 walkthrough (manifest + live shifting/masking proof + Phase 1 tables)
python -u scripts/ta_demo_phase1.py
```

---

## Repository Structure
- `configs/` — Locked YAML experiment configs (`base_ntp.yaml`, `std_mtp.yaml`).
- `src/data/` — Deterministic `WikiText-103-raw-v1` download, article-boundary `<eos>` tokenization, packing, and SHA-256 manifest logger (`wikitext103.py`).
- `src/models/` — Modular PyTorch wrappers (`losses.py`, `mtp_blocks.py`, `base_ntp.py`, `standard_mtp.py`).
- `src/training/` — Unified step-budget trainer with CUDA assertions, auto `bf16`/`fp16`, and VRAM/wall-clock telemetry (`trainer.py`).
- `src/evaluation/` — Unified Head-1 & per-head sequential evaluator (`evaluator.py`).
- `tests/` — Mandatory `pytest` suite (`test_base_ntp.py`, `test_mtp.py` — `9/9 PASSED`).
- `scripts/` — CLI entrypoints (`prepare_data.py`, `train.py`, `evaluate.py`, `phase1_compare.py`, `make_phase1_plots.py`, `ta_demo_phase1.py`).
- `results/` — Locked `data_manifest.json`, Phase 1 JSON/CSV logs, `phase1_comparison.json`, and 300-DPI PNG/PDF figures.
- `paper/` — Phase 1 research paper draft (`phase1_draft.md`, `phase1_draft.tex`, `references.bib`, PDF/Overleaf bundle).
- `docs/` — Oral defense guide (`DISCUSSION1_PREP.md`) and attribution disclosure (`AI_DISCLOSURE.md`).

---

## Exact Phase 1 End-to-End Reproduction Commands

```powershell
# 1. Install dependencies (Python 3.10+, PyTorch with CUDA)
pip install -r requirements.txt

# 2. Prepare locked WikiText-103-raw-v1 splits, cache SmolLM2-135M, and write results/data_manifest.json
python -u scripts/prepare_data.py --config configs/base_ntp.yaml --cache_model

# 3. Verify all 9 mandatory MTP unit tests
python -u -m pytest -v

# 4. Train Base NTP baseline (800 steps, seed 42, ~12.5 min on RTX 5070 / ~25 min on T4)
python -u scripts/train.py --config configs/base_ntp.yaml --summary_copy results/phase1/base_ntp_metrics.json

# 5. Train Standard Parallel MTP (k=4, 800 steps, seed 42, ~15.4 min on RTX 5070 / ~30 min on T4)
python -u scripts/train.py --config configs/std_mtp.yaml --summary_copy results/phase1/std_mtp_metrics.json

# 6. Run unified standalone evaluation parity check across both saved best.pt checkpoints
python -u scripts/phase1_compare.py

# 7. Regenerate all Phase 1 comparison figures programmatically from saved JSON/CSV logs
python -u scripts/make_phase1_plots.py
```

## Academic Integrity & Attribution
See [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md) for a transparent breakdown of original code, paper-inspired implementations, reused pretrained assets/libraries, and AI-assisted development disclosure.
