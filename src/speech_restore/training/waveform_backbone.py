from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch

from speech_restore.losses import WaveformCodecLoss
from speech_restore.models import WaveformAutoencoder

from .checkpointing import CheckpointState, save_checkpoint
from .metrics import masked_si_sdr

METRIC_NAMES = (
    "total",
    "waveform_l1",
    "log_magnitude_l1",
    "spectral_convergence",
    "complex_l1",
    "si_sdr_db",
)


def build_waveform_backbone(config: dict[str, Any], device: torch.device):
    model = WaveformAutoencoder(
        base_channels=int(config["base_channels"]),
        latent_dim=int(config["latent_dim"]),
        strides=tuple(config["strides"]),
    ).to(device)
    loss_config = config["loss"]
    criterion = WaveformCodecLoss(
        fft_sizes=tuple(loss_config["fft_sizes"]),
        waveform_weight=float(loss_config["waveform_l1_weight"]),
        magnitude_weight=float(loss_config["log_magnitude_weight"]),
        spectral_weight=float(loss_config["spectral_convergence_weight"]),
        complex_weight=float(loss_config["complex_stft_weight"]),
    ).to(device)
    return model, criterion


class WaveformBackboneTrainer:
    """Reusable trainer for the full, clean waveform-backbone experiment."""

    def __init__(
        self,
        model: WaveformAutoencoder,
        criterion: WaveformCodecLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        *,
        device: torch.device,
        output_dir: Path,
        configuration: dict[str, Any],
        use_amp: bool,
        progress_every: int = 400,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.device = device
        self.output_dir = Path(output_dir)
        self.configuration = configuration
        self.use_amp = use_amp
        self.progress_every = progress_every

    def _move(self, batch: dict[str, Any]):
        return (
            batch["clean_waveform"].to(self.device, non_blocking=True),
            batch["lengths"].to(self.device, non_blocking=True),
            batch["valid_samples"].to(self.device, non_blocking=True),
        )

    @torch.no_grad()
    def validate(self, loader: Iterable[dict[str, Any]], total_examples: int) -> dict[str, float]:
        self.model.eval()
        sums = {name: 0.0 for name in METRIC_NAMES}
        count = 0
        next_report = self.progress_every
        started = time.time()
        for batch in loader:
            clean, lengths, valid = self._move(batch)
            output = self.model(clean, lengths)
            loss = self.criterion(output.waveform.float(), clean.float(), valid, lengths)
            values = {
                "total": loss.total,
                "waveform_l1": loss.waveform_l1,
                "log_magnitude_l1": loss.multiscale_log_magnitude_l1,
                "spectral_convergence": loss.multiscale_spectral_convergence,
                "complex_l1": loss.multiscale_complex_l1,
                "si_sdr_db": masked_si_sdr(output.waveform, clean, valid),
            }
            batch_size = clean.shape[0]
            for name, value in values.items():
                sums[name] += float(value) * batch_size
            count += batch_size
            if count >= next_report:
                print(f"  validation {count:,}/{total_examples:,} | {time.time()-started:.1f}s")
                next_report += self.progress_every
        if count == 0:
            raise RuntimeError("Validation loader produced no examples")
        return {name: value / count for name, value in sums.items()}

    def train_epoch(
        self, loader: Iterable[dict[str, Any]], epoch: int, maximum_epochs: int, total_examples: int
    ) -> float:
        self.model.train()
        loss_sum = 0.0
        count = 0
        next_report = self.progress_every
        started = time.time()
        for batch in loader:
            clean, lengths, valid = self._move(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                output = self.model(clean, lengths)
            loss = self.criterion(output.waveform.float(), clean.float(), valid, lengths)
            self.scaler.scale(loss.total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            batch_size = clean.shape[0]
            loss_sum += float(loss.total) * batch_size
            count += batch_size
            if count >= next_report:
                print(
                    f"Epoch {epoch+1}/{maximum_epochs} | {count:,}/{total_examples:,} | "
                    f"loss {loss_sum/count:.5f} | {time.time()-started:.1f}s"
                )
                next_report += self.progress_every
        if count == 0:
            raise RuntimeError("Training loader produced no examples")
        return loss_sum / count

    def fit(
        self,
        train_loader_factory: Callable[[int], Iterable[dict[str, Any]]],
        validation_loader: Iterable[dict[str, Any]],
        *,
        train_examples: int,
        validation_examples: int,
        maximum_epochs: int,
        patience: int,
        state: CheckpointState | None = None,
    ) -> CheckpointState:
        state = state or CheckpointState(0, -1, float("inf"), None, 0, [])
        best_epoch = state.best_epoch
        best_validation = state.best_validation
        best_model_state = state.best_model_state
        stale_epochs = state.epochs_without_improvement
        history = state.history
        for epoch in range(state.start_epoch, maximum_epochs):
            train_loss = self.train_epoch(
                train_loader_factory(epoch), epoch, maximum_epochs, train_examples
            )
            print(f"Epoch {epoch+1}: train {train_loss:.5f}. Running fixed validation...")
            metrics = self.validate(validation_loader, validation_examples)
            self.scheduler.step(metrics["total"])
            improved = metrics["total"] < best_validation
            if improved:
                best_epoch = epoch
                best_validation = metrics["total"]
                best_model_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self.model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                    **{f"validation_{name}": value for name, value in metrics.items()},
                }
            )
            payload = {
                "model_version": "projectdl_waveform_backbone_phase_full_v1",
                "model_state": {name: value.detach().cpu() for name, value in self.model.state_dict().items()},
                "best_model_state": best_model_state,
                "best_epoch": best_epoch,
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "scaler_state": self.scaler.state_dict(),
                "epoch": epoch,
                "best_validation": best_validation,
                "epochs_without_improvement": stale_epochs,
                "history": history,
                "config": self.configuration,
            }
            save_checkpoint(self.output_dir / "waveform_backbone_full_latest.pt", payload)
            if improved:
                save_checkpoint(self.output_dir / "waveform_backbone_full_best.pt", payload)
                print("  New best checkpoint.")
            print(f"Best {best_validation:.5f} | patience {stale_epochs}/{patience}")
            if stale_epochs >= patience:
                print("Early stopping.")
                break
        return CheckpointState(
            len(history), best_epoch, best_validation, best_model_state, stale_epochs, history
        )
