"""CLI entrypoint to build and verify deterministic WikiText-103-raw-v1 splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.wikitext103 import load_tokenizer, prepare_wikitext103
from src.utils.reproducibility import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fixed WikiText-103-raw-v1 splits.")
    parser.add_argument("--config", type=str, default="configs/base_ntp.yaml")
    parser.add_argument("--force", action="store_true", help="Rebuild splits even if cached.")
    parser.add_argument(
        "--cache_model",
        action="store_true",
        help="Also cache the pretrained backbone weights + tokenizer into model.local_model_dir.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.cache_model:
        local_dir = cfg["model"].get("local_model_dir")
        if local_dir:
            from transformers import AutoModelForCausalLM

            target = Path(local_dir)
            if not (target / "config.json").exists():
                print(f"Downloading {cfg['model']['pretrained_name']} -> {target} ...")
                target.mkdir(parents=True, exist_ok=True)
                tok = load_tokenizer(cfg["model"]["pretrained_name"])
                tok.save_pretrained(target)
                mdl = AutoModelForCausalLM.from_pretrained(cfg["model"]["pretrained_name"])
                mdl.save_pretrained(target)
                print(f"Cached model & tokenizer to {target}")

    manifest = prepare_wikitext103(cfg, force=args.force)
    print(json.dumps(manifest["splits"], indent=2))
    print(f"Manifest saved to: {cfg['data']['manifest_path']}")


if __name__ == "__main__":
    main()
