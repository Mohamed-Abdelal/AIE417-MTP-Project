"""Deterministic WikiText-103-raw-v1 data pipeline with SHA-256 manifest logging.

Design choices for strict scientific reproducibility:
  1. Downloads the official ``Salesforce/wikitext`` (``wikitext-103-raw-v1``) parquet
     files directly via ``huggingface_hub`` and records exact repo revision + file
     SHA-256 digests in ``results/data_manifest.json``.
  2. Segments raw WikiText rows into full Wikipedia articles on level-1 headings
     (`` = Title = ``) and separates articles with ``tokenizer.eos_token_id`` so
     unrelated documents do not bleed into one another without boundary markers.
  3. Deterministically shuffles train articles with ``split_seed`` and packs
     exactly ``max_train_blocks`` contiguous blocks of ``seq_len`` tokens (16.38M
     tokens for 32,000 x 512), enabling strictly single-pass (< 1 epoch) training
     across matched budgets.
  4. Keeps 100% of the official ``validation`` and ``test`` splits untouched.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.utils.reproducibility import save_json, sha256_file

# Matches WikiText level-1 article headers such as " = Valkyria Chronicles III = "
_ARTICLE_HEADER_RE = re.compile(r"^\s=\s[^=].*\s=\s*$")


def load_tokenizer(pretrained_name: str) -> PreTrainedTokenizerBase:
    """Load the fast Hugging Face tokenizer and ensure a valid pad token exists."""
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _download_split_parquets(
    dataset_repo: str,
    dataset_config: str,
) -> Tuple[str, Dict[str, List[Tuple[str, Path]]]]:
    """Fetch official parquet files for train/validation/test from Hugging Face Hub."""
    api = HfApi()
    repo_info = api.repo_info(repo_id=dataset_repo, repo_type="dataset")
    revision = repo_info.sha or "main"
    all_files = sorted(api.list_repo_files(repo_id=dataset_repo, repo_type="dataset", revision=revision))

    prefix = f"{dataset_config}/"
    split_files: Dict[str, List[Tuple[str, Path]]] = {"train": [], "validation": [], "test": []}
    for rel_path in all_files:
        if not rel_path.startswith(prefix) or not rel_path.endswith(".parquet"):
            continue
        fname = rel_path[len(prefix) :]
        for split in ("train", "validation", "test"):
            if fname.startswith(f"{split}-"):
                local_path = Path(
                    hf_hub_download(
                        repo_id=dataset_repo,
                        filename=rel_path,
                        repo_type="dataset",
                        revision=revision,
                    )
                )
                split_files[split].append((rel_path, local_path))
                break

    for split, files in split_files.items():
        if not files:
            raise RuntimeError(
                f"No parquet files found for split {split!r} under {dataset_repo}/{dataset_config}."
            )
    return revision, split_files


def _read_articles_from_parquets(parquet_paths: List[Path]) -> List[str]:
    """Read raw text rows and reconstruct clean Wikipedia articles."""
    articles: List[str] = []
    current_lines: List[str] = []

    for path in parquet_paths:
        table = pq.read_table(path, columns=["text"])
        texts = table["text"].to_pylist()
        for line in texts:
            if not line or not line.strip():
                continue
            if _ARTICLE_HEADER_RE.match(line) and current_lines:
                articles.append("\n".join(current_lines))
                current_lines = [line]
            else:
                current_lines.append(line)

    if current_lines:
        articles.append("\n".join(current_lines))
    return articles


def _tokenize_and_pack(
    articles: List[str],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: int,
    max_blocks: int | None = None,
    batch_size: int = 256,
) -> Tuple[np.ndarray, int, int]:
    """Tokenize articles separated by EOS and pack into [N, seq_len] int32 blocks.

    Returns:
        Tuple ``(blocks_array, articles_consumed, raw_tokens_before_trunc)``.
    """
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id for document separation.")

    target_tokens = None if max_blocks is None else max_blocks * seq_len
    token_chunks: List[np.ndarray] = []
    total_tokens = 0
    articles_consumed = 0

    for start in range(0, len(articles), batch_size):
        batch = articles[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

        for ids in encoded:
            if not ids:
                continue
            arr = np.empty(len(ids) + 1, dtype=np.int32)
            arr[:-1] = ids
            arr[-1] = eos_id
            token_chunks.append(arr)
            total_tokens += arr.size
            articles_consumed += 1
            if target_tokens is not None and total_tokens >= target_tokens:
                break
        if target_tokens is not None and total_tokens >= target_tokens:
            break

    if not token_chunks:
        raise RuntimeError("Tokenization produced zero tokens.")

    all_tokens = np.concatenate(token_chunks, axis=0)
    raw_tokens = int(all_tokens.size)
    num_blocks = raw_tokens // seq_len
    if max_blocks is not None:
        num_blocks = min(num_blocks, max_blocks)
    if num_blocks <= 0:
        raise RuntimeError(f"Insufficient tokens ({raw_tokens}) for seq_len={seq_len}.")

    packed = all_tokens[: num_blocks * seq_len].reshape(num_blocks, seq_len).copy()
    return packed, articles_consumed, raw_tokens


def prepare_wikitext103(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Build or verify cached deterministic WikiText-103 splits and write data_manifest.json."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    cache_dir = Path(data_cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(data_cfg["manifest_path"])

    train_npy = cache_dir / "train_blocks.npy"
    val_npy = cache_dir / "val_blocks.npy"
    test_npy = cache_dir / "test_blocks.npy"

    if (
        not force
        and manifest_path.exists()
        and train_npy.exists()
        and val_npy.exists()
        and test_npy.exists()
    ):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if (
            manifest.get("pretrained_tokenizer") == model_cfg["pretrained_name"]
            and manifest.get("seq_len") == int(data_cfg["seq_len"])
            and manifest.get("split_seed") == int(data_cfg["split_seed"])
            and manifest.get("max_train_blocks") == int(data_cfg["max_train_blocks"])
        ):
            return manifest

    seq_len = int(data_cfg["seq_len"])
    split_seed = int(data_cfg["split_seed"])
    max_train_blocks = int(data_cfg["max_train_blocks"])
    dataset_repo = data_cfg["dataset_repo"]
    dataset_config = data_cfg["dataset_config"]
    pretrained_name = model_cfg["pretrained_name"]

    tokenizer = load_tokenizer(pretrained_name)
    revision, split_files = _download_split_parquets(dataset_repo, dataset_config)

    raw_file_hashes: Dict[str, List[Dict[str, str]]] = {}
    for split, entries in split_files.items():
        raw_file_hashes[split] = [
            {"repo_path": rel_path, "sha256": sha256_file(local_path)}
            for rel_path, local_path in entries
        ]

    # Train split: deterministically permute full Wikipedia articles, then pack exact budget.
    train_articles = _read_articles_from_parquets([p for _, p in split_files["train"]])
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(train_articles))
    shuffled_train_articles = [train_articles[int(idx)] for idx in perm]
    train_blocks, train_articles_used, train_raw_tokens = _tokenize_and_pack(
        shuffled_train_articles,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_blocks=max_train_blocks,
    )

    # Validation & Test splits: 100% of official splits untouched (no shuffling, no truncation).
    val_articles = _read_articles_from_parquets([p for _, p in split_files["validation"]])
    val_blocks, val_articles_used, val_raw_tokens = _tokenize_and_pack(
        val_articles,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_blocks=None,
    )

    test_articles = _read_articles_from_parquets([p for _, p in split_files["test"]])
    test_blocks, test_articles_used, test_raw_tokens = _tokenize_and_pack(
        test_articles,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_blocks=None,
    )

    np.save(train_npy, train_blocks)
    np.save(val_npy, val_blocks)
    np.save(test_npy, test_blocks)

    manifest: Dict[str, Any] = {
        "dataset_repo": dataset_repo,
        "dataset_config": dataset_config,
        "dataset_revision": revision,
        "pretrained_tokenizer": pretrained_name,
        "vocab_size": int(len(tokenizer)),
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "seq_len": seq_len,
        "split_seed": split_seed,
        "max_train_blocks": max_train_blocks,
        "raw_files": raw_file_hashes,
        "splits": {
            "train": {
                "path": str(train_npy.as_posix()),
                "sha256": sha256_file(train_npy),
                "total_articles_in_corpus": len(train_articles),
                "articles_used": int(train_articles_used),
                "raw_tokens_scanned": int(train_raw_tokens),
                "num_blocks": int(train_blocks.shape[0]),
                "num_tokens": int(train_blocks.size),
            },
            "validation": {
                "path": str(val_npy.as_posix()),
                "sha256": sha256_file(val_npy),
                "total_articles_in_corpus": len(val_articles),
                "articles_used": int(val_articles_used),
                "raw_tokens": int(val_raw_tokens),
                "num_blocks": int(val_blocks.shape[0]),
                "num_tokens": int(val_blocks.size),
            },
            "test": {
                "path": str(test_npy.as_posix()),
                "sha256": sha256_file(test_npy),
                "total_articles_in_corpus": len(test_articles),
                "articles_used": int(test_articles_used),
                "raw_tokens": int(test_raw_tokens),
                "num_blocks": int(test_blocks.shape[0]),
                "num_tokens": int(test_blocks.size),
            },
        },
    }
    save_json(manifest, manifest_path)
    return manifest


class PackedBlockDataset(Dataset):
    """Fixed-length contiguous token-block dataset backed by a NumPy array."""

    def __init__(self, npy_path: str | Path):
        self.blocks = np.load(npy_path, mmap_mode="r")
        if self.blocks.ndim != 2:
            raise ValueError(f"Expected 2D [N, L] block array, got shape {self.blocks.shape}")

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = torch.from_numpy(np.array(self.blocks[idx], dtype=np.int64))
        mask = torch.ones_like(ids, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask}


def build_dataloaders(
    cfg: Dict[str, Any],
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Prepare/verify splits and return deterministic train, val, and test DataLoaders."""
    manifest = prepare_wikitext103(cfg, force=False)
    cache_dir = Path(cfg["data"]["cache_dir"])
    num_workers = int(cfg["data"].get("num_workers", 0))
    if os.name == "nt":
        # Windows safeguard: always force num_workers=0 to prevent multiprocessing deadlocks.
        num_workers = 0
    micro_bs = int(cfg["training"]["micro_batch_size"])
    eval_bs = int(cfg["training"].get("eval_batch_size", micro_bs * 2))

    train_ds = PackedBlockDataset(cache_dir / "train_blocks.npy")
    val_ds = PackedBlockDataset(cache_dir / "val_blocks.npy")
    test_ds = PackedBlockDataset(cache_dir / "test_blocks.npy")

    gen = torch.Generator()
    gen.manual_seed(seed)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=micro_bs,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, manifest
