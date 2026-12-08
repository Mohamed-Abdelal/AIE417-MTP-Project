# Code Attribution & AI-Assisted Development Disclosure

In accordance with Section 6 (*Engineering and Academic Rules*) of the AIE417 Final Project specification, this document transparently records the provenance of all code, pretrained assets, paper-inspired methods, and AI assistance used in this repository.

## 1. Reused Pretrained Models, Datasets & Libraries
- **Pretrained Backbone & Tokenizer:** `HuggingFaceTB/SmolLM2-135M` (Allal et al., `arXiv:2502.02737`), loaded unmodified via Hugging Face `transformers` (`AutoModelForCausalLM`, `AutoTokenizer`).
- **Dataset:** `Salesforce/wikitext` (`wikitext-103-raw-v1`, Hub revision `b08601e04326c79dfdd32d625aee71d232d685c3`; Merity et al., 2017), downloaded verbatim from the Hugging Face Hub using `huggingface_hub` and read via `pyarrow.parquet`.
- **Core Frameworks:** PyTorch (`torch`), Hugging Face (`transformers`, `tokenizers`, `huggingface_hub`), NumPy, PyArrow, Pandas, PyYAML, Matplotlib, and Pytest.

## 2. Research Methods Adapted from Literature
Every model module is implemented from scratch in clean PyTorch rather than copied from external repositories, following the mathematical formulations in:
- **Standard Parallel MTP — Implemented in Phase 1 (`src/models/standard_mtp.py`, `src/models/mtp_blocks.py`):** Parallel $k$-head multi-token prediction with shared tied unembedding and sequential checkpointed head loss, adapted from Gloeckle et al. (ICML 2024, `arXiv:2404.19737`) and Cai et al. (Medusa, ICML 2024, `arXiv:2401.10774`).
- **Improved MTP (`Seq-MTP`) — Proposed for Phase 2 (`src/models/improved_mtp.py`, planned):** Causal sequential MTP chain with shifted token-embedding conditioning, adapted from DeepSeek-AI (DeepSeek-V3, `arXiv:2412.19437`) and Li et al. (EAGLE, ICML 2024, `arXiv:2401.15077`).
- **Bonus Inference Acceleration — Planned for Phase 3 (`src/bonus/`, planned):** Pure-PyTorch from-scratch Prompt Lookup / N-Gram Assisted Speculative Decoding with KV-cache rollback, adapted from Saxena (2023, *Prompt Lookup Decoding*), Leviathan et al. (ICML 2023, `arXiv:2211.17192`), Chen et al. (`arXiv:2302.01318`), and Fu et al. (ICML 2024, `arXiv:2402.02057`).

## 3. Original Project Engineering (Implemented in Phase 1)
The following Phase 1 components were authored specifically for this project:
- Deterministic `WikiText-103-raw-v1` article-boundary `<eos>` tokenization, packing, and SHA-256 manifest logger (`src/data/wikitext103.py`, `scripts/prepare_data.py`).
- Shared shifted cross-entropy loss with explicit `v_{b,t}^{(i)} = m_{b,t} * m_{b,t+i}` valid-position masking (`src/models/losses.py`), Base NTP wrapper with no double-norm on Head 1 (`src/models/base_ntp.py`), and deduplicated tied-weight parameter accounting.
- Unified step-budget trainer with automatic `bf16`/`fp16` precision, CUDA assertions, and peak VRAM/wall-clock telemetry (`src/training/trainer.py`, `src/utils/reproducibility.py`, `scripts/train.py`).
- Unified Head-1 & sequential per-head ($i=1\dots 4$) evaluator (`src/evaluation/evaluator.py`, `scripts/evaluate.py`, `scripts/phase1_compare.py`).
- Mandatory 9-test `pytest` verification suite (`tests/test_base_ntp.py`, `tests/test_mtp.py`), programmatic figure/diagram generators (`scripts/make_phase1_plots.py`, `scripts/make_phase1_diagrams.py`), and live TA verification CLI (`scripts/ta_demo_phase1.py`).

## 4. AI-Assisted Development Disclosure
- **Tool Used:** Google Antigravity (AI coding assistant) was used collaboratively for software architecture planning, code scaffolding, unit test authoring, plotting scripts, LaTeX formatting, and documentation drafting.
- **Human Verification & Empirical Integrity:** All architectural decisions, fairness controls, hyperparameter locks, and phase gates were explicitly reviewed and approved by the team. **Zero metrics, timings, or plots are fabricated or estimated** — every empirical number in this repository and paper (`paper/phase1_draft.pdf`) is generated programmatically from logged local GPU runs. Every module includes clear mathematical docstrings so all team members understand and can defend every line in oral Q&A.
