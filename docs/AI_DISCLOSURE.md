# Code Attribution & AI-Assisted Development Disclosure

In accordance with Section 6 (*Engineering and Academic Rules*) of the AIE417 Final Project specification, this document transparently records the provenance of all code, pretrained assets, paper-inspired methods, and AI assistance used in this repository.

## 1. Reused Pretrained Models, Datasets & Libraries
- **Pretrained Backbone & Tokenizer:** `HuggingFaceTB/SmolLM2-135M` (Allal et al., `arXiv:2502.02737`), loaded unmodified via Hugging Face `transformers` (`AutoModelForCausalLM`, `AutoTokenizer`).
- **Dataset:** `Salesforce/wikitext` (`wikitext-103-raw-v1`), downloaded verbatim from the Hugging Face Hub using `huggingface_hub` and read via `pyarrow.parquet`.
- **Core Frameworks:** PyTorch (`torch`), Hugging Face (`transformers`, `tokenizers`, `huggingface_hub`), NumPy, PyArrow, PyYAML, Matplotlib, Streamlit, and Pytest.

## 2. Research Methods Adapted from Literature
Every model and inference component is implemented from scratch in clean PyTorch modules rather than copied from external repositories, following the mathematical formulations in:
- **Standard MTP (`src/models/standard_mtp.py`):** Parallel $k$-head multi-token prediction with shared unembedding and sequential memory-safe head loss, adapted from Gloeckle et al. (ICML 2024, `arXiv:2404.19737`) and Cai et al. (Medusa, ICML 2024, `arXiv:2401.10774`).
- **Improved MTP — `Seq-MTP` (`src/models/improved_mtp.py`):** Causal sequential MTP chain with shifted token-embedding conditioning, adapted from DeepSeek-AI (DeepSeek-V3, `arXiv:2412.19437`) and Li et al. (EAGLE, ICML 2024, `arXiv:2401.15077`).
- **Bonus Inference Acceleration (`src/bonus/`):** Pure-PyTorch from-scratch Prompt Lookup / N-Gram Assisted Speculative Decoding with KV-cache rollback, adapted from Saxena (2023, *Prompt Lookup Decoding*), Leviathan et al. (ICML 2023, `arXiv:2211.17192`), Chen et al. (`arXiv:2302.01318`), and Fu et al. (ICML 2024, `arXiv:2402.02057`).

## 3. Original Project Engineering
The following components were authored specifically for this project:
- Deterministic `WikiText-103-raw-v1` document-boundary tokenization, packing, and SHA-256 manifest logger (`src/data/wikitext103.py`, `scripts/prepare_data.py`).
- Shared shifted cross-entropy loss with explicit `(m_t * m_{t+i})` valid-position masking and parameter-accounting utilities (`src/models/`).
- Unified step-budget trainer with automatic `bf16`/`fp16` precision, peak VRAM telemetry, and multi-seed runner (`src/training/trainer.py`).
- Unified Head-1 evaluator and fair free-running / self-speculative acceptance length evaluator (`src/evaluation/evaluator.py`).
- Automated `pytest` verification suites (`tests/`), programmatic figure/LaTeX table generators (`scripts/`), and interactive Streamlit demo (`demo/app.py`).

## 4. AI-Assisted Development Disclosure
- **Tool Used:** Google Antigravity (AI coding assistant) was used collaboratively for software architecture planning, code scaffolding, unit test authoring, LaTeX formatting, and documentation drafting.
- **Human Verification & Empirical Integrity:** All architectural decisions, fairness controls, hyperparameter locks, and phase gates were explicitly reviewed and approved by the team. **Zero metrics, timings, or plots are fabricated or estimated** — every empirical number in this repository and paper is generated programmatically from logged local GPU runs. Every module includes clear mathematical docstrings so all team members understand and can defend every line in oral Q&A.
