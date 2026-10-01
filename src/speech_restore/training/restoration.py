from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import torch

from speech_restore.losses import WaveformRestorationLoss
from speech_restore.models import WaveformInpaintingNetwork, WaveUNetInpaintingNetwork

from .metrics import masked_si_sdr


def build_restoration_components(
    config: dict[str, Any], device: torch.device
) -> tuple[WaveformInpaintingNetwork | WaveUNetInpaintingNetwork, WaveformRestorationLoss]:
    architecture = config.get("architecture", "compressed_autoencoder")
    if architecture == "compressed_autoencoder":
        model = WaveformInpaintingNetwork(
            base_channels=int(config["base_channels"]),
            latent_dim=int(config["latent_dim"]),
            strides=tuple(config["encoder_strides"]),
            context_dilations=tuple(config["context_dilations"]),
        ).to(device)
    elif architecture == "wave_unet":
        model = WaveUNetInpaintingNetwork(
            base_channels=int(config["base_channels"]),
            levels=int(config["levels"]),
            block_dilations=tuple(config["block_dilations"]),
            context_dilations=tuple(config["context_dilations"]),
        ).to(device)
    else:
        raise ValueError(f"Unknown restoration architecture: {architecture!r}")
    criterion = WaveformRestorationLoss(
        fft_sizes=tuple(config["fft_sizes"]),
        missing_waveform_weight=float(config["missing_waveform_weight"]),
        waveform_weight=float(config["waveform_weight"]),
        magnitude_weight=float(config["magnitude_weight"]),
        spectral_weight=float(config["spectral_weight"]),
        complex_weight=float(config["complex_weight"]),
    ).to(device)
    return model, criterion


def move_restoration_batch(
    batch: dict[str, Any], device: torch.device
) -> tuple[dict[str, Any], torch.Tensor]:
    model_inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch["model_inputs"].items()
    }
    clean = batch["targets"]["clean_waveform"].to(device)
    return model_inputs, clean


def _batch_metrics(
    estimate: torch.Tensor,
    target: torch.Tensor,
    time_observed: torch.Tensor,
    valid_samples: torch.Tensor,
    lengths: torch.Tensor,
    criterion: WaveformRestorationLoss,
) -> dict[str, float]:
    losses = criterion(estimate, target, time_observed, valid_samples, lengths)
    observed = time_observed & valid_samples
    observed_errors = (estimate - target).abs()[observed]
    return {
        "total_loss": float(losses.total),
        "missing_l1": float(losses.missing_waveform_l1),
        "waveform_l1": float(losses.codec.waveform_l1),
        "log_magnitude_l1": float(losses.codec.multiscale_log_magnitude_l1),
        "spectral_convergence": float(losses.codec.multiscale_spectral_convergence),
        "complex_l1": float(losses.codec.multiscale_complex_l1),
        "si_sdr_db": float(masked_si_sdr(estimate, target, valid_samples)),
        "observed_max_error": float(observed_errors.max()) if observed_errors.numel() else 0.0,
    }


@torch.no_grad()
def evaluate_restoration(
    model: WaveformInpaintingNetwork | WaveUNetInpaintingNetwork | None,
    loader: Iterable[dict[str, Any]],
    criterion: WaveformRestorationLoss,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model, or the zero-filled copy-input baseline when model is None."""
    if model is not None:
        model.eval()
    sums: dict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: defaultdict[str, int] = defaultdict(int)
    maxima: defaultdict[str, float] = defaultdict(float)

    for batch in loader:
        inputs, clean = move_restoration_batch(batch, device)
        estimate = inputs["degraded_waveform"]
        if model is not None:
            estimate = model(
                inputs["degraded_waveform"],
                inputs["time_observed"],
                inputs["valid_samples"],
                inputs["lengths"],
            ).restored_waveform
        severities = [entry["severity"] for entry in batch["analysis_metadata"]["degradation"]]
        groups = {"overall": list(range(len(severities)))}
        for severity in sorted(set(severities)):
            groups[severity] = [i for i, value in enumerate(severities) if value == severity]

        for group, indices in groups.items():
            selection = torch.tensor(indices, device=device)
            metrics = _batch_metrics(
                estimate.index_select(0, selection),
                clean.index_select(0, selection),
                inputs["time_observed"].index_select(0, selection),
                inputs["valid_samples"].index_select(0, selection),
                inputs["lengths"].index_select(0, selection),
                criterion,
            )
            number = len(indices)
            counts[group] += number
            for name, value in metrics.items():
                if name == "observed_max_error":
                    maxima[group] = max(maxima[group], value)
                else:
                    sums[group][name] += value * number

    if not counts:
        raise ValueError("Cannot evaluate an empty loader")

    def finalize(group: str) -> dict[str, float | int]:
        result: dict[str, float | int] = {
            name: value / counts[group] for name, value in sums[group].items()
        }
        result["observed_max_error"] = maxima[group]
        result["examples"] = counts[group]
        return result

    return {
        "overall": finalize("overall"),
        "by_severity": {
            group: finalize(group) for group in sorted(counts) if group != "overall"
        },
    }


def train_restoration_epoch(
    model: WaveformInpaintingNetwork | WaveUNetInpaintingNetwork,
    loader: Iterable[dict[str, Any]],
    criterion: WaveformRestorationLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    gradient_clip_norm: float,
    use_amp: bool,
) -> dict[str, float]:
    model.train()
    totals: defaultdict[str, float] = defaultdict(float)
    examples = 0
    for batch in loader:
        inputs, clean = move_restoration_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp and device.type == "cuda",
        ):
            output = model(
                inputs["degraded_waveform"],
                inputs["time_observed"],
                inputs["valid_samples"],
                inputs["lengths"],
            )
            losses = criterion(
                output.restored_waveform,
                clean,
                inputs["time_observed"],
                inputs["valid_samples"],
                inputs["lengths"],
            )
        if not torch.isfinite(losses.total):
            raise RuntimeError("Non-finite restoration loss")
        scaler.scale(losses.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        number = clean.shape[0]
        examples += number
        totals["total_loss"] += float(losses.total.detach()) * number
        totals["missing_l1"] += float(losses.missing_waveform_l1.detach()) * number
        totals["waveform_l1"] += float(losses.codec.waveform_l1.detach()) * number
    if examples == 0:
        raise ValueError("Cannot train on an empty loader")
    return {name: value / examples for name, value in totals.items()}
