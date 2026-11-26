"""Unified step-budget Trainer shared across Base NTP, Standard MTP, and Seq-MTP.

Tracks and persists all mandatory experimental telemetry:
  - Fixed optimizer step budget & token budget
  - Step-0 pre-training validation baseline (sanity check)
  - Periodic validation loss, perplexity, and Head-1 Top-1 accuracy
  - Final best-checkpoint validation & test evaluation
  - Wall-clock training time, step latency (ms/step), throughput (tokens/sec)
  - Peak GPU memory allocated & reserved (``torch.cuda.max_memory_allocated``)
  - Exact package versions, GPU hardware, seed, and parameter counts
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.evaluator import evaluate_model
from src.utils.reproducibility import (
    collect_environment_info,
    get_device,
    resolve_amp_dtype,
    save_json,
    set_seed,
)


def _cosine_lr_multiplier(step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio``."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if max_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class Trainer:
    """Controlled step-budget trainer for fair 3-model comparison."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        cfg: Dict[str, Any],
        data_manifest: Dict[str, Any],
    ) -> None:
        self.cfg = cfg
        self.exp_cfg = cfg["experiment"]
        self.train_cfg = cfg["training"]
        self.data_manifest = data_manifest

        self.seed = int(self.exp_cfg["seed"])
        set_seed(self.seed)

        self.device = get_device()
        require_cuda = bool(self.train_cfg.get("require_cuda", True))
        if require_cuda:
            assert torch.cuda.is_available(), (
                "CUDA GPU is required (require_cuda=True) to prevent silent CPU fallback."
            )
            assert self.device.type == "cuda", f"Expected CUDA device, got {self.device}"

        self.amp_dtype, self.use_scaler = resolve_amp_dtype(
            self.train_cfg.get("precision", "auto"), device=self.device
        )

        self.model = model.to(self.device)
        if require_cuda:
            assert next(self.model.parameters()).is_cuda, (
                "Model parameters are not on CUDA — aborting to prevent silent CPU fallback."
            )
            self.device_name = torch.cuda.get_device_name(self.device)
        else:
            self.device_name = str(self.device)
        print(
            f"[Trainer Init] Device: {self.device_name} | AMP dtype: {self.amp_dtype} | "
            f"Seed: {self.seed} | MicroBS: {self.train_cfg['micro_batch_size']} x "
            f"Accum: {self.train_cfg['grad_accum_steps']}",
            flush=True,
        )
        if bool(self.train_cfg.get("gradient_checkpointing", False)):
            if hasattr(self.model, "enable_gradient_checkpointing"):
                self.model.enable_gradient_checkpointing()

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.output_dir = Path(self.exp_cfg["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoint_dir = Path(self.exp_cfg["checkpoint_dir"])
        self.save_checkpoints = bool(self.train_cfg.get("save_checkpoints", True))
        if self.save_checkpoints:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        backbone_lr = float(self.train_cfg["backbone_lr"])
        head_lr = float(self.train_cfg.get("head_lr", backbone_lr))
        weight_decay = float(self.train_cfg["weight_decay"])
        betas = tuple(float(b) for b in self.train_cfg.get("betas", [0.9, 0.95]))

        param_groups = self.model.parameter_groups(
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )
        self.optimizer = torch.optim.AdamW(param_groups, betas=betas)
        self.base_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
        self.scaler = torch.amp.GradScaler(device="cuda", enabled=self.use_scaler)

    def _set_step_lr(self, step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
        mult = _cosine_lr_multiplier(step, warmup_steps, max_steps, min_lr_ratio)
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * mult
        return self.optimizer.param_groups[0]["lr"]

    def _save_checkpoint(self, filename: str, step: int, val_metrics: Dict[str, Any]) -> Path | None:
        if not self.save_checkpoints:
            return None
        path = self.checkpoint_dir / filename
        torch.save(
            {
                "step": step,
                "seed": self.seed,
                "config": self.cfg,
                "val_metrics": val_metrics,
                "model_state_dict": self.model.state_dict(),
            },
            path,
        )
        return path

    def train(self) -> Dict[str, Any]:
        """Run full controlled training, periodic validation, and final test evaluation."""
        max_steps = int(self.train_cfg["max_steps"])
        grad_accum = int(self.train_cfg["grad_accum_steps"])
        warmup_steps = int(self.train_cfg["warmup_steps"])
        min_lr_ratio = float(self.train_cfg.get("min_lr_ratio", 0.1))
        max_grad_norm = float(self.train_cfg["max_grad_norm"])
        eval_every = int(self.train_cfg["eval_every_steps"])
        log_every = int(self.train_cfg["log_every_steps"])
        eval_max_batches = self.train_cfg.get("eval_max_batches", None)
        seq_len = int(self.cfg["data"]["seq_len"])
        micro_bs = int(self.train_cfg["micro_batch_size"])
        tokens_per_step = micro_bs * grad_accum * seq_len

        use_amp = self.device.type == "cuda" and self.amp_dtype is not None

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        # Step-0 pre-training validation baseline (verifies clean initialization & monotonic drop).
        step0_val = evaluate_model(
            self.model,
            self.val_loader,
            device=self.device,
            amp_dtype=self.amp_dtype,
            max_batches=eval_max_batches,
        )
        print(
            f"[Step 0/{max_steps}] Pre-train Val | "
            f"Loss: {step0_val['loss']:.4f} | PPL: {step0_val['perplexity']:.2f} | "
            f"Top-1: {step0_val['top1_accuracy']*100:.2f}%",
            flush=True,
        )

        best_val_loss = float(step0_val["loss"])
        best_step = 0
        best_val_metrics = step0_val
        self._save_checkpoint("best.pt", step=0, val_metrics=step0_val)

        train_history: List[Dict[str, Any]] = []
        eval_history: List[Dict[str, Any]] = [{"step": 0, **step0_val}]

        self.model.train()
        data_iter = iter(self.train_loader)
        epochs_completed = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        train_start = time.perf_counter()
        total_eval_pause_sec = 0.0

        running_loss = 0.0
        running_head1_loss = 0.0
        running_steps = 0

        for step in range(1, max_steps + 1):
            current_lr = self._set_step_lr(step - 1, warmup_steps, max_steps, min_lr_ratio)
            self.optimizer.zero_grad(set_to_none=True)

            step_loss_val = 0.0
            step_head1_val = 0.0

            for _ in range(grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    epochs_completed += 1
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)

                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                    out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_logits=False)
                    scaled_loss = out.loss / float(grad_accum)

                if self.use_scaler:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                step_loss_val += float(out.loss.detach().item()) / float(grad_accum)
                step_head1_val += float(out.head_losses[1].detach().item()) / float(grad_accum)

            if self.use_scaler:
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm).item())
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm).item())
                self.optimizer.step()

            running_loss += step_loss_val
            running_head1_loss += step_head1_val
            running_steps += 1

            if step % log_every == 0 or step == 1 or step == max_steps:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_train = (time.perf_counter() - train_start) - total_eval_pause_sec
                avg_loss = running_loss / max(1, running_steps)
                avg_h1 = running_head1_loss / max(1, running_steps)
                tok_per_sec = (step * tokens_per_step) / max(1e-6, elapsed_train)
                ms_per_step = (elapsed_train / step) * 1000.0
                vram_mb = (
                    torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                    if self.device.type == "cuda"
                    else 0.0
                )
                vram_res_mb = (
                    torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
                    if self.device.type == "cuda"
                    else 0.0
                )

                rec = {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "train_loss": round(avg_loss, 6),
                    "train_head1_loss": round(avg_h1, 6),
                    "lr": round(current_lr, 8),
                    "grad_norm": round(grad_norm, 4),
                    "elapsed_train_sec": round(elapsed_train, 2),
                    "ms_per_step": round(ms_per_step, 2),
                    "tokens_per_sec": round(tok_per_sec, 1),
                    "peak_vram_allocated_mb": round(vram_mb, 2),
                    "peak_vram_reserved_mb": round(vram_res_mb, 2),
                }
                train_history.append(rec)
                print(
                    f"[Step {step:4d}/{max_steps}] ({self.device_name}) "
                    f"Loss: {avg_loss:.4f} (H1: {avg_h1:.4f}) | LR: {current_lr:.2e} | "
                    f"GNorm: {grad_norm:.2f} | {ms_per_step:.0f} ms/step | {tok_per_sec:,.0f} tok/s | "
                    f"Peak VRAM: {vram_mb:.0f} MB alloc / {vram_res_mb:.0f} MB res",
                    flush=True,
                )
                running_loss = 0.0
                running_head1_loss = 0.0
                running_steps = 0

            if step % eval_every == 0 or step == max_steps:
                eval_t0 = time.perf_counter()
                val_metrics = evaluate_model(
                    self.model,
                    self.val_loader,
                    device=self.device,
                    amp_dtype=self.amp_dtype,
                    max_batches=eval_max_batches,
                )
                total_eval_pause_sec += time.perf_counter() - eval_t0
                eval_history.append({"step": step, **val_metrics})
                print(
                    f"  --> [Val @ Step {step}] Loss: {val_metrics['loss']:.4f} | "
                    f"PPL: {val_metrics['perplexity']:.2f} | "
                    f"Top-1: {val_metrics['top1_accuracy']*100:.2f}%"
                )
                if float(val_metrics["loss"]) < best_val_loss:
                    best_val_loss = float(val_metrics["loss"])
                    best_step = step
                    best_val_metrics = val_metrics
                    self._save_checkpoint("best.pt", step=step, val_metrics=val_metrics)
                self.model.train()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total_wall_sec = time.perf_counter() - train_start
        pure_train_sec = max(1e-6, total_wall_sec - total_eval_pause_sec)

        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        peak_reserved_mb = (
            round(torch.cuda.max_memory_reserved(self.device) / (1024 ** 2), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        # Save final checkpoint
        final_val_metrics = eval_history[-1]
        self._save_checkpoint("final.pt", step=max_steps, val_metrics=final_val_metrics)

        # Reload best checkpoint (if saved) for official full Validation & Test evaluation
        best_ckpt_path = self.checkpoint_dir / "best.pt"
        if self.save_checkpoints and best_ckpt_path.exists():
            ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])

        final_full_val = evaluate_model(
            self.model,
            self.val_loader,
            device=self.device,
            amp_dtype=self.amp_dtype,
            max_batches=eval_max_batches,
        )
        final_full_test = evaluate_model(
            self.model,
            self.test_loader,
            device=self.device,
            amp_dtype=self.amp_dtype,
            max_batches=eval_max_batches,
        )
        print(
            f"[FINAL BEST @ Step {best_step}] "
            f"Val Loss: {final_full_val['loss']:.4f} (PPL {final_full_val['perplexity']:.2f}, Top-1 {final_full_val['top1_accuracy']*100:.2f}%) | "
            f"Test Loss: {final_full_test['loss']:.4f} (PPL {final_full_test['perplexity']:.2f}, Top-1 {final_full_test['top1_accuracy']*100:.2f}%)"
        )

        # Save CSV logs for easy plotting
        self._write_csv(train_history, self.output_dir / "train_history.csv")
        self._write_csv(eval_history, self.output_dir / "eval_history.csv")

        total_tokens_trained = max_steps * tokens_per_step
        summary: Dict[str, Any] = {
            "experiment": self.exp_cfg,
            "model_config": self.cfg["model"],
            "training_config": self.train_cfg,
            "data_manifest_ref": {
                "dataset_repo": self.data_manifest["dataset_repo"],
                "dataset_config": self.data_manifest["dataset_config"],
                "dataset_revision": self.data_manifest["dataset_revision"],
                "seq_len": self.data_manifest["seq_len"],
                "train_sha256": self.data_manifest["splits"]["train"]["sha256"],
                "val_sha256": self.data_manifest["splits"]["validation"]["sha256"],
                "test_sha256": self.data_manifest["splits"]["test"]["sha256"],
            },
            "environment": collect_environment_info(),
            "amp_dtype": str(self.amp_dtype) if self.amp_dtype is not None else "fp32",
            "parameters": self.model.count_parameters(),
            "compute_telemetry": {
                "max_steps": max_steps,
                "tokens_per_step": tokens_per_step,
                "total_tokens_trained": total_tokens_trained,
                "epochs_completed_approx": round(
                    total_tokens_trained / max(1, self.data_manifest["splits"]["train"]["num_tokens"]), 4
                ),
                "train_wall_time_sec": round(pure_train_sec, 3),
                "total_wall_time_with_eval_sec": round(total_wall_sec, 3),
                "ms_per_step": round((pure_train_sec / max(1, max_steps)) * 1000.0, 2),
                "tokens_per_sec": round(total_tokens_trained / pure_train_sec, 2),
                "peak_vram_allocated_mb": peak_alloc_mb,
                "peak_vram_reserved_mb": peak_reserved_mb,
            },
            "step0_validation": step0_val,
            "best_step": best_step,
            "best_validation": final_full_val,
            "best_test": final_full_test,
            "eval_history": eval_history,
        }
        save_json(summary, self.output_dir / "metrics.json")
        return summary

    @staticmethod
    def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
        if not rows:
            return
        # Flatten nested dicts (e.g. per_head_loss) for CSV export
        flat_rows: List[Dict[str, Any]] = []
        fieldnames: List[str] = []
        for row in rows:
            flat: Dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, dict):
                    for sub_k, sub_v in v.items():
                        col = f"{k}_{sub_k}"
                        flat[col] = sub_v
                        if col not in fieldnames:
                            fieldnames.append(col)
                else:
                    flat[k] = v
                    if k not in fieldnames:
                        fieldnames.append(k)
            flat_rows.append(flat)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)
