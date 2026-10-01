from __future__ import annotations

import math
import random
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from speech_restore.losses import WaveformCodecLoss
from speech_restore.models import ResidualWaveformVQVAE

from .metrics import masked_si_sdr


def build_waveform_rvq(config: dict[str, Any], device: torch.device):
    model = ResidualWaveformVQVAE(
        base_channels=int(config["base_channels"]),
        latent_dim=int(config["latent_dim"]),
        strides=tuple(config["strides"]),
        num_quantizers=int(config["num_quantizers"]),
        codebook_size=int(config["codebook_size"]),
        code_dim=int(config["code_dim"]),
        commitment_weight=float(config["commitment_weight"]),
    ).to(device)
    loss = config["loss"]
    criterion = WaveformCodecLoss(
        fft_sizes=tuple(loss["fft_sizes"]),
        waveform_weight=float(loss["waveform_l1_weight"]),
        magnitude_weight=float(loss["log_magnitude_weight"]),
        spectral_weight=float(loss["spectral_convergence_weight"]),
        complex_weight=float(loss["complex_stft_weight"]),
    ).to(device)
    return model, criterion


def load_backbone(model: ResidualWaveformVQVAE, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("best_model_state") or payload["model_state"]
    model.autoencoder.load_state_dict(state)


class WaveformRVQTrainer:
    """Full-data soft-to-hard residual-VQ training and rate-distortion validation."""

    def __init__(
        self,
        model: ResidualWaveformVQVAE,
        criterion: WaveformCodecLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        *,
        device: torch.device,
        output_dir: Path,
        config: dict[str, Any],
        use_amp: bool,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.device = device
        self.output_dir = Path(output_dir)
        self.config = config
        self.use_amp = use_amp
        self.rng = random.Random(int(config.get("seed", 20260829)))
        frame_rate = float(config["sample_rate"]) / model.hop_length
        bits = math.log2(int(config["codebook_size"]))
        self.rates = {q: frame_rate * bits * q for q in range(1, model.num_codebooks + 1)}

    def _move(self, batch):
        return (
            batch["clean_waveform"].to(self.device, non_blocking=True),
            batch["lengths"].to(self.device, non_blocking=True),
            batch["valid_samples"].to(self.device, non_blocking=True),
        )

    @torch.no_grad()
    def initialize_codebooks(self, batch: dict[str, Any]) -> None:
        clean, lengths, _ = self._move(batch)
        latent, latent_lengths = self.model.autoencoder.encode(clean, lengths)
        self.model.initialize_codebooks(latent, latent_lengths)

    def _stage(self, epoch: int, progress: float) -> tuple[str, float, int]:
        projection = int(self.config["projection_epochs"])
        transition = int(self.config["transition_epochs"])
        if epoch < projection:
            return "projection", 0.0, self.model.num_codebooks
        if epoch < projection + transition:
            return "transition", min(max(progress, 0.0), 1.0), self.model.num_codebooks
        probabilities = self.config["prefix_probabilities"]
        quantizers = self.rng.choices(range(1, self.model.num_codebooks + 1), probabilities)[0]
        return "hard", 1.0, quantizers

    def train_epoch(self, loader: Iterable[dict[str, Any]], epoch: int, batches: int):
        self.model.train()
        sums = {"total": 0.0, "reconstruction": 0.0, "vq": 0.0}
        examples = 0
        started = time.time()
        for index, batch in enumerate(loader):
            stage, mix, quantizers = self._stage(epoch, (index + 1) / max(batches, 1))
            clean, lengths, valid = self._move(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp
            ):
                output = self.model(
                    clean, lengths, num_quantizers=quantizers, quantization_mix=mix
                )
            reconstruction = self.criterion(output.waveform.float(), clean.float(), valid, lengths)
            vq = (
                output.codebook_loss
                + float(self.config["commitment_weight"]) * output.commitment_loss
            ) / quantizers
            total = reconstruction.total if stage == "projection" else reconstruction.total + vq
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            n = clean.shape[0]
            examples += n
            sums["total"] += float(total) * n
            sums["reconstruction"] += float(reconstruction.total) * n
            sums["vq"] += float(vq) * n
            if (index + 1) % 50 == 0:
                print(
                    f"  batch {index+1:,}/{batches:,} | {stage} | q={quantizers} | "
                    f"mix={mix:.3f} | recon={sums['reconstruction']/examples:.4f} | "
                    f"{time.time()-started:.1f}s"
                )
        return {name: value / examples for name, value in sums.items()}

    @torch.no_grad()
    def evaluate(self, loader, quantizers: int) -> dict[str, Any]:
        self.model.eval()
        names = ("reconstruction", "spectral_convergence", "si_sdr_db")
        sums = {name: 0.0 for name in names}
        counts = torch.zeros(
            (quantizers, int(self.config["codebook_size"])), device=self.device
        )
        examples = 0
        for batch in loader:
            clean, lengths, valid = self._move(batch)
            output = self.model(clean, lengths, num_quantizers=quantizers, quantization_mix=1.0)
            loss = self.criterion(output.waveform.float(), clean.float(), valid, lengths)
            latent_valid = torch.arange(output.code_indices.shape[-1], device=self.device)[None, :]
            latent_valid = latent_valid < output.latent_lengths[:, None]
            for stage in range(quantizers):
                counts[stage] += torch.bincount(
                    output.code_indices[:, stage][latent_valid],
                    minlength=int(self.config["codebook_size"]),
                )
            n = clean.shape[0]
            examples += n
            sums["reconstruction"] += float(loss.total) * n
            sums["spectral_convergence"] += float(loss.multiscale_spectral_convergence) * n
            sums["si_sdr_db"] += float(masked_si_sdr(output.waveform, clean, valid)) * n
        probabilities = counts / counts.sum(dim=1, keepdim=True).clamp_min(1)
        result = {name: value / examples for name, value in sums.items()}
        result["perplexity_per_codebook"] = [
            float(value)
            for value in torch.exp(
                -(probabilities * probabilities.clamp_min(1e-10).log()).sum(dim=1)
            )
        ]
        result["active_codes_per_codebook"] = [int(value) for value in (counts > 0).sum(1)]
        result["maximum_code_fraction_per_codebook"] = [
            float(value) for value in probabilities.max(1).values
        ]
        result["bitrate_bps"] = self.rates[quantizers]
        return result
