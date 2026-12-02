"""Kaggle-friendly training and validation loop for Mini-FlowSE GSR models.

Supports mixed precision (``fp16``/``bf16``), gradient accumulation, cosine LR
scheduling with linear warmup, Exponential Moving Average (EMA) weights for
stable ODE sampling, compact checkpointing (excluding frozen WavLM/Vocos
weights), and automatic resume across Kaggle session boundaries.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from speech_restore.models.mini_flowse import MiniFlowSE
from speech_restore.text.g2p import EnglishPhonemizer


@dataclass
class GSRTrainConfig:
    epochs: int = 12
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5
    warmup_steps: int = 200
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    grad_accum_steps: int = 2
    use_amp: bool = True
    amp_dtype: str = "float16"
    ema_decay: float = 0.995
    early_stopping_patience: int = 5
    seed: int = 20_260_829

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GSRTrainConfig:
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in payload.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ModelEMA:
    """Tracks exponential moving average of trainable model parameters only."""

    def __init__(self, model: MiniFlowSE, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: MiniFlowSE) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(d).add_(param.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor], device: torch.device) -> None:
        for key, value in state.items():
            if key in self.shadow:
                self.shadow[key] = value.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def apply_to(self, model: MiniFlowSE) -> dict[str, torch.Tensor]:
        """Swap EMA weights into model and return original weights for restoration."""
        backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                backup[name] = param.detach().clone()
                param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: MiniFlowSE, backup: dict[str, torch.Tensor]) -> None:
        for name, param in model.named_parameters():
            if name in backup:
                param.copy_(backup[name])


def _resolve_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.bfloat16 if dtype_name == "bfloat16" else torch.float32
    if dtype_name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _prepare_batch(
    batch: dict[str, Any],
    phonemizer: EnglishPhonemizer | None,
    device: torch.device,
    *,
    use_text: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    inputs = batch["model_inputs"]
    degraded = inputs["degraded_waveform"].to(device, non_blocking=True)
    clean = batch["targets"]["clean_waveform"].to(device, non_blocking=True)
    time_obs = inputs["time_observed"].to(device, non_blocking=True)
    valid = inputs["valid_samples"].to(device, non_blocking=True)
    if use_text:
        if phonemizer is None:
            raise ValueError("phonemizer is required when model.config.use_text=True")
        p_ids, p_pad = phonemizer.encode_batch(inputs["text"])
        p_ids = p_ids.to(device, non_blocking=True)
        p_pad = p_pad.to(device, non_blocking=True)
    else:
        p_ids, p_pad = None, None
    return degraded, clean, time_obs, valid, p_ids, p_pad


def _cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def train_gsr_epoch(
    model: MiniFlowSE,
    loader: Iterable[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    train_config: GSRTrainConfig,
    phonemizer: EnglishPhonemizer | None = None,
    ema: ModelEMA | None = None,
    global_step: int = 0,
    total_steps: int = 1000,
) -> tuple[dict[str, float], int]:
    """Run one training epoch with AMP, gradient accumulation, and EMA updates."""
    model.train()
    amp_dtype = _resolve_amp_dtype(train_config.amp_dtype, device)
    amp_enabled = bool(train_config.use_amp and device.type == "cuda")
    accum = max(1, int(train_config.grad_accum_steps))

    totals: defaultdict[str, float] = defaultdict(float)
    examples = 0
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0

    for batch in loader:
        degraded, clean, time_obs, valid, p_ids, p_pad = _prepare_batch(
            batch, phonemizer, device, use_text=model.config.use_text
        )
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model.compute_cfm_loss(
                degraded,
                clean,
                time_obs,
                valid,
                phoneme_ids=p_ids,
                phoneme_padding=p_pad,
            )
            scaled_loss = out.total_loss / float(accum)

        if not torch.isfinite(out.total_loss):
            raise RuntimeError(f"Non-finite Mini-FlowSE loss at global_step={global_step}")

        scaler.scale(scaled_loss).backward()
        micro_step += 1

        if micro_step % accum == 0:
            lr = _cosine_lr(
                global_step,
                total_steps=total_steps,
                warmup_steps=train_config.warmup_steps,
                max_lr=train_config.learning_rate,
                min_lr=train_config.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                train_config.gradient_clip_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
            global_step += 1

        bsz = clean.shape[0]
        examples += bsz
        totals["total_loss"] += float(out.total_loss.detach()) * bsz
        totals["masked_loss"] += float(out.masked_loss.detach()) * bsz
        totals["observed_loss"] += float(out.observed_loss.detach()) * bsz
        totals["masked_frame_fraction"] += float(out.masked_frame_fraction) * bsz
        totals["text_dropped_fraction"] += float(out.text_dropped_fraction) * bsz
        if out.ctc_loss is not None:
            totals["ctc_loss"] += float(out.ctc_loss.detach()) * bsz

    # Flush trailing accumulated gradients
    if micro_step > 0 and micro_step % accum != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            train_config.gradient_clip_norm,
        )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)
        global_step += 1

    if examples == 0:
        raise ValueError("Cannot train on an empty loader")
    metrics = {k: v / examples for k, v in totals.items()}
    metrics["learning_rate"] = float(optimizer.param_groups[0]["lr"])
    return metrics, global_step


@torch.no_grad()
def evaluate_gsr_validation_loss(
    model: MiniFlowSE,
    loader: Iterable[dict[str, Any]],
    device: torch.device,
    *,
    phonemizer: EnglishPhonemizer | None = None,
    use_amp: bool = True,
    amp_dtype: str = "float16",
    seed: int = 20_260_829,
) -> dict[str, Any]:
    """Evaluate deterministic validation CFM loss overall and by GSR regime."""
    model.eval()
    resolved_dtype = _resolve_amp_dtype(amp_dtype, device)
    amp_enabled = bool(use_amp and device.type == "cuda")

    sums: dict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: defaultdict[str, int] = defaultdict(int)

    # Fix RNG for deterministic validation CFM timesteps & noise across epochs
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        for batch in loader:
            degraded, clean, time_obs, valid, p_ids, p_pad = _prepare_batch(
                batch, phonemizer, device, use_text=model.config.use_text
            )
            regimes = batch["analysis_metadata"].get("regime", ["unknown"] * clean.shape[0])
            groups: dict[str, list[int]] = {}
            for regime in sorted(set(regimes)):
                groups[str(regime)] = [i for i, r in enumerate(regimes) if r == regime]

            for group, idxs in groups.items():
                sel = torch.tensor(idxs, device=device)
                sub_p_ids = p_ids.index_select(0, sel) if p_ids is not None else None
                sub_p_pad = p_pad.index_select(0, sel) if p_pad is not None else None
                with torch.autocast(device_type=device.type, dtype=resolved_dtype, enabled=amp_enabled):
                    out = model.compute_cfm_loss(
                        degraded.index_select(0, sel),
                        clean.index_select(0, sel),
                        time_obs.index_select(0, sel),
                        valid.index_select(0, sel),
                        phoneme_ids=sub_p_ids,
                        phoneme_padding=sub_p_pad,
                    )
                n = len(idxs)
                for target_group in (group, "overall"):
                    counts[target_group] += n
                    sums[target_group]["total_loss"] += float(out.total_loss) * n
                    sums[target_group]["masked_loss"] += float(out.masked_loss) * n
                    sums[target_group]["observed_loss"] += float(out.observed_loss) * n
                    if out.ctc_loss is not None:
                        sums[target_group]["ctc_loss"] += float(out.ctc_loss) * n
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    if not counts:
        raise ValueError("Cannot evaluate an empty validation loader")

    def _finalize(group: str) -> dict[str, float | int]:
        n = counts[group]
        res: dict[str, float | int] = {k: v / n for k, v in sums[group].items()}
        res["examples"] = n
        return res

    return {
        "overall": _finalize("overall"),
        "by_regime": {g: _finalize(g) for g in sorted(counts) if g != "overall"},
    }


def save_gsr_checkpoint(
    path: Path,
    *,
    model: MiniFlowSE,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    history: list[dict[str, Any]],
    train_config: GSRTrainConfig,
    ema: ModelEMA | None = None,
    stale_epochs: int = 0,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save compact resumable checkpoint excluding frozen WavLM/Vocos weights."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_config": model.config.to_dict(),
        "train_config": train_config.to_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "stale_epochs": int(stale_epochs),
        "trainable_state_dict": model.trainable_state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "history": history,
        "extra_metadata": extra_metadata or {},
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    return path


def fit_mini_flowse(
    model: MiniFlowSE,
    train_loader: Iterable[dict[str, Any]],
    val_loader: Iterable[dict[str, Any]],
    *,
    output_dir: Path,
    device: torch.device,
    train_config: GSRTrainConfig,
    phonemizer: EnglishPhonemizer | None = None,
    train_dataset_for_epoch: Any | None = None,
    estimated_steps_per_epoch: int = 128,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    """Full resumable training loop with EMA, early stopping, and JSON history."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    use_scaler = bool(
        train_config.use_amp and device.type == "cuda" and train_config.amp_dtype == "float16"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema = ModelEMA(model, decay=train_config.ema_decay) if train_config.ema_decay > 0.0 else None

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    latest_ckpt = output_dir / "latest.pt"
    best_ckpt = output_dir / "best.pt"
    if resume_path is not None and not Path(resume_path).is_file():
        raise FileNotFoundError(f"Explicit resume checkpoint not found: {resume_path}")
    actual_resume = Path(resume_path) if resume_path is not None else (
        latest_ckpt if latest_ckpt.is_file() else None
    )
    if actual_resume is not None and actual_resume.is_file():
        ckpt = torch.load(actual_resume, map_location=device, weights_only=False)
        ckpt_mcfg = ckpt.get("model_config", {})
        same_pred = ckpt_mcfg.get("prediction_type", "velocity") == model.config.prediction_type
        same_vocoder = ckpt_mcfg.get("vocoder_type", "vocos_24k") == model.config.vocoder_type
        same_ctc = (float(ckpt_mcfg.get("ctc_loss_weight", 0.0)) > 0.0) == (
            model.config.ctc_loss_weight > 0.0
        )
        same_stats = (
            abs(float(ckpt_mcfg.get("mel_mean", -5.5)) - model.config.mel_mean) < 1e-4
            and abs(float(ckpt_mcfg.get("mel_std", 2.5)) - model.config.mel_std) < 1e-4
        )
        if resume_path is not None or (same_pred and same_vocoder and same_ctc and same_stats):
            model.load_trainable_state_dict(ckpt["trainable_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            if ema is not None and ckpt.get("ema_state_dict"):
                ema.load_state_dict(ckpt["ema_state_dict"], device=device)
            start_epoch = int(ckpt["epoch"]) + 1
            global_step = int(ckpt["global_step"])
            best_val_loss = float(ckpt["best_val_loss"])
            stale_epochs = int(ckpt.get("stale_epochs", 0))
            history = list(ckpt.get("history", []))
        else:
            raise ValueError(
                f"Incompatible checkpoint found at {actual_resume} "
                f"(vocoder={ckpt_mcfg.get('vocoder_type', 'vocos_24k')!r}, "
                f"prediction_type={ckpt_mcfg.get('prediction_type', 'velocity')!r}, "
                f"mel_mean={ckpt_mcfg.get('mel_mean')}). "
                "Use a fresh output_dir or remove the stale checkpoint explicitly."
            )

    total_steps = max(
        1,
        train_config.epochs
        * max(1, estimated_steps_per_epoch // max(1, train_config.grad_accum_steps)),
    )
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, train_config.epochs):
        if train_dataset_for_epoch is not None and hasattr(train_dataset_for_epoch, "set_epoch"):
            train_dataset_for_epoch.set_epoch(epoch)
        epoch_start = time.time()
        train_metrics, global_step = train_gsr_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            train_config=train_config,
            phonemizer=phonemizer,
            ema=ema,
            global_step=global_step,
            total_steps=total_steps,
        )

        # Evaluate EMA weights when enabled
        backup = ema.apply_to(model) if ema is not None else None
        val_metrics = evaluate_gsr_validation_loss(
            model,
            val_loader,
            device,
            phonemizer=phonemizer,
            use_amp=train_config.use_amp,
            amp_dtype=train_config.amp_dtype,
            seed=train_config.seed,
        )
        val_loss = float(val_metrics["overall"]["total_loss"])
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            stale_epochs = 0
            save_gsr_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                best_val_loss=best_val_loss,
                history=copy.deepcopy(history),
                train_config=train_config,
                ema=ema,
                stale_epochs=stale_epochs,
                extra_metadata={
                    "phonemizer_backend": phonemizer.backend if phonemizer is not None else None
                },
            )
        else:
            stale_epochs += 1

        if ema is not None and backup is not None:
            ema.restore(model, backup)

        peak_vram_gib = (
            float(torch.cuda.max_memory_allocated(device) / (1024**3))
            if device.type == "cuda"
            else 0.0
        )
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "elapsed_s": round(time.time() - epoch_start, 2),
            "peak_vram_gib": round(peak_vram_gib, 3),
            "train": train_metrics,
            "validation": val_metrics,
        }
        history.append(record)
        by_reg = val_metrics.get("by_regime", {})
        canonical = ("mild", "medium", "severe", "extreme")
        ordered_regs = [r for r in canonical if r in by_reg] + [
            r for r in sorted(by_reg) if r not in canonical
        ]
        reg_str = " ".join(f"{r}={float(by_reg[r]['total_loss']):.4f}" for r in ordered_regs)
        ctc_str = (
            f" ctc={train_metrics['ctc_loss']:.3f}" if "ctc_loss" in train_metrics else ""
        )
        print(
            f"epoch {epoch + 1:02d}/{train_config.epochs} ({record['elapsed_s']:.1f}s) | "
            f"train={train_metrics['total_loss']:.4f}{ctc_str} val={val_loss:.4f} best={best_val_loss:.4f} "
            f"[{reg_str}] lr={train_metrics['learning_rate']:.2e}",
            flush=True,
        )

        save_gsr_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            history=history,
            train_config=train_config,
            ema=ema,
            stale_epochs=stale_epochs,
            extra_metadata={
                "phonemizer_backend": phonemizer.backend if phonemizer is not None else None
            },
        )
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if stale_epochs >= train_config.early_stopping_patience:
            break

    summary = {
        "trainable_parameters": model.trainable_parameter_count(),
        "epochs_completed": len(history),
        "best_val_loss": best_val_loss,
        "total_elapsed_s": round(time.time() - started, 2),
        "peak_vram_gib": (
            round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 3)
            if device.type == "cuda"
            else 0.0
        ),
        "best_checkpoint": str(best_ckpt),
        "latest_checkpoint": str(latest_ckpt),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
