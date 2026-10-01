from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CheckpointState:
    start_epoch: int
    best_epoch: int
    best_validation: float
    best_model_state: dict[str, torch.Tensor] | None
    epochs_without_improvement: int
    history: list[dict[str, float]]


def find_resume_checkpoint(output_dir: Path, search_roots: list[Path], filename: str) -> Path | None:
    local = output_dir / filename
    if local.exists():
        return local
    candidates = sorted({path.resolve() for root in search_roots for path in root.rglob(filename)})
    if len(candidates) > 1:
        raise RuntimeError(f"Ambiguous resume checkpoints: {candidates}")
    return candidates[0] if candidates else None


def load_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
) -> CheckpointState:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    scaler.load_state_dict(payload["scaler_state"])
    return CheckpointState(
        start_epoch=int(payload["epoch"]) + 1,
        best_epoch=int(payload["best_epoch"]),
        best_validation=float(payload["best_validation"]),
        best_model_state=payload["best_model_state"],
        epochs_without_improvement=int(payload["epochs_without_improvement"]),
        history=list(payload["history"]),
    )


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a checkpoint, avoiding half-written resume files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
