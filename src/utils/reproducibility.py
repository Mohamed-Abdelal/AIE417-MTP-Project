"""Deterministic seeding, mixed-precision auto-detection, and environment telemetry.

Every experiment run records exact package versions, GPU hardware properties,
random seed, and configuration to ensure complete scientific reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import transformers
import yaml


def set_seed(seed: int, deterministic_cudnn: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) RNGs reproducibly.

    Args:
        seed: Integer random seed.
        deterministic_cudnn: If True, forces deterministic cuDNN kernels
            (slightly slower; False still preserves fixed data order & init).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp_dtype(precision: str = "auto", device: torch.device | None = None) -> tuple[torch.dtype | None, bool]:
    """Select autocast dtype and whether GradScaler is required.

    Policy:
      - ``auto``: uses ``bfloat16`` on GPUs with native bf16 support (e.g. RTX 5070,
        Ampere/Hopper/Blackwell), ``float16`` + GradScaler on older CUDA GPUs
        (e.g. Colab/Kaggle T4), and ``None`` (fp32) on CPU.
      - Explicit ``bf16``, ``fp16``, or ``fp32`` overrides auto-detection.

    Returns:
        Tuple ``(amp_dtype, use_grad_scaler)``.
    """
    dev = device or get_device()
    if dev.type != "cuda":
        return None, False

    prec = precision.lower()
    if prec == "fp32":
        return None, False
    if prec == "bf16":
        return torch.bfloat16, False
    if prec == "fp16":
        return torch.float16, True
    if prec == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    raise ValueError(f"Unsupported precision mode: {precision!r}")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Write a dictionary to a formatted JSON file, creating parent dirs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)


def get_git_commit() -> str | None:
    """Return current git HEAD hash if inside a git repository, else None."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_environment_info() -> Dict[str, Any]:
    """Capture hardware, OS, CUDA, and package versions for experiment logs."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": get_git_commit(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "total_memory_mb": round(props.total_memory / (1024 ** 2), 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        }
    else:
        info["gpu"] = None
    return info
