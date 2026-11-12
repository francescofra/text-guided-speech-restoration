"""Unified benchmark and paired comparison suite for baseline vs pretrained models."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from speech_restore.losses import WaveformRestorationLoss

from .metrics import masked_si_sdr


def missing_region_log_spectral_l1(
    estimate: torch.Tensor,
    target: torch.Tensor,
    time_observed: torch.Tensor,
    valid_samples: torch.Tensor,
    *,
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
    epsilon: float = 1e-5,
) -> torch.Tensor:
    """Phase-invariant multi-resolution STFT log-magnitude L1 strictly on missing frames."""
    if not (estimate.shape == target.shape == time_observed.shape == valid_samples.shape):
        raise ValueError("All inputs must have identical [B, T] shapes")
    if estimate.ndim != 2:
        raise ValueError("Inputs must have shape [B, T]")

    missing_mask = ((~time_observed) & valid_samples).float()
    estimate_clean = torch.where(valid_samples, estimate, torch.zeros_like(estimate)).float()
    target_clean = torch.where(valid_samples, target, torch.zeros_like(target)).float()

    scale_losses = []
    for n_fft in fft_sizes:
        hop = n_fft // 4
        if estimate_clean.shape[-1] < n_fft:
            pad_amount = n_fft - estimate_clean.shape[-1]
            est_pad = F.pad(estimate_clean, (0, pad_amount))
            tgt_pad = F.pad(target_clean, (0, pad_amount))
            miss_pad = F.pad(missing_mask, (0, pad_amount))
        else:
            est_pad = estimate_clean
            tgt_pad = target_clean
            miss_pad = missing_mask

        window = torch.hann_window(n_fft, device=estimate.device, dtype=torch.float32)
        est_spec = torch.stft(
            est_pad, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True
        )
        tgt_spec = torch.stft(
            tgt_pad, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, return_complex=True
        )
        est_log = torch.log(est_spec.abs().clamp_min(epsilon))
        tgt_log = torch.log(tgt_spec.abs().clamp_min(epsilon))
        frame_diff = (est_log - tgt_log).abs().mean(dim=1)

        num_frames = frame_diff.shape[-1]
        frame_weights = F.interpolate(
            miss_pad.unsqueeze(1), size=num_frames, mode="area"
        ).squeeze(1)
        active = (frame_weights > 0).float()
        weighted = (frame_diff * active).sum(dim=-1) / active.sum(dim=-1).clamp_min(1.0)
        scale_losses.append(weighted)

    return torch.stack(scale_losses, dim=0).mean(dim=0)


def missing_region_envelope_l1(
    estimate: torch.Tensor,
    target: torch.Tensor,
    time_observed: torch.Tensor,
    valid_samples: torch.Tensor,
    *,
    window_samples: int = 160,
) -> torch.Tensor:
    """Short-time (10 ms) amplitude envelope L1 inside missing regions."""
    if not (estimate.shape == target.shape == time_observed.shape == valid_samples.shape):
        raise ValueError("All inputs must have identical [B, T] shapes")
    if window_samples < 1:
        raise ValueError("window_samples must be positive")

    pad = window_samples // 2
    est_env = F.avg_pool1d(
        estimate.float().abs().unsqueeze(1),
        kernel_size=window_samples,
        stride=1,
        padding=pad,
    ).squeeze(1)[:, : estimate.shape[-1]]
    tgt_env = F.avg_pool1d(
        target.float().abs().unsqueeze(1),
        kernel_size=window_samples,
        stride=1,
        padding=pad,
    ).squeeze(1)[:, : target.shape[-1]]

    missing = ((~time_observed) & valid_samples).float()
    diff = (est_env - tgt_env).abs() * missing
    return diff.sum(dim=-1) / missing.sum(dim=-1).clamp_min(1.0)


@torch.no_grad()
def evaluate_candidate_records(
    predict_fn: Callable[[dict[str, Any], torch.device], torch.Tensor],
    loader: Iterable[dict[str, Any]],
    device: torch.device,
    *,
    criterion: WaveformRestorationLoss | None = None,
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
) -> tuple[list[dict[str, str | float]], dict[str, Any]]:
    """Evaluate any restoration callable and return per-example paired records and summary."""
    records: list[dict[str, str | float]] = []
    sums: dict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: defaultdict[str, int] = defaultdict(int)
    maxima: defaultdict[str, float] = defaultdict(float)

    for batch in loader:
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch["model_inputs"].items()
        }
        clean = batch["targets"]["clean_waveform"].to(device)
        degraded = inputs["degraded_waveform"]
        observed = inputs["time_observed"]
        valid = inputs["valid_samples"]
        lengths = inputs["lengths"]

        restored = predict_fn(batch, device).to(device)
        if restored.shape != clean.shape:
            raise ValueError(f"Restored shape {restored.shape} does not match {clean.shape}")

        copy_spec_l1 = missing_region_log_spectral_l1(
            degraded, clean, observed, valid, fft_sizes=fft_sizes
        )
        model_spec_l1 = missing_region_log_spectral_l1(
            restored, clean, observed, valid, fft_sizes=fft_sizes
        )
        copy_env_l1 = missing_region_envelope_l1(degraded, clean, observed, valid)
        model_env_l1 = missing_region_envelope_l1(restored, clean, observed, valid)

        identifiers = batch["analysis_metadata"]["id"]
        degradations = batch["analysis_metadata"]["degradation"]

        for idx, identifier in enumerate(identifiers):
            val_i = valid[idx]
            obs_i = observed[idx] & val_i
            miss_i = (~observed[idx]) & val_i
            if not bool(miss_i.any()):
                raise ValueError(f"Evaluation example has no missing samples: {identifier}")

            copy_l1 = float((degraded[idx] - clean[idx]).abs()[miss_i].mean())
            model_l1 = float((restored[idx] - clean[idx]).abs()[miss_i].mean())
            obs_err = (
                float((restored[idx] - degraded[idx]).abs()[obs_i].max())
                if bool(obs_i.any())
                else 0.0
            )
            copy_sisdr = float(
                masked_si_sdr(degraded[idx : idx + 1], clean[idx : idx + 1], val_i[None, :])
            )
            model_sisdr = float(
                masked_si_sdr(restored[idx : idx + 1], clean[idx : idx + 1], val_i[None, :])
            )
            severity = str(degradations[idx]["severity"])

            row: dict[str, str | float] = {
                "id": str(identifier),
                "severity": severity,
                "copy_missing_l1": copy_l1,
                "model_missing_l1": model_l1,
                "missing_l1_difference": copy_l1 - model_l1,
                "copy_missing_spectral_l1": float(copy_spec_l1[idx]),
                "model_missing_spectral_l1": float(model_spec_l1[idx]),
                "copy_missing_envelope_l1": float(copy_env_l1[idx]),
                "model_missing_envelope_l1": float(model_env_l1[idx]),
                "copy_si_sdr_db": copy_sisdr,
                "model_si_sdr_db": model_sisdr,
                "observed_max_error": obs_err,
            }
            if criterion is not None:
                loss_breakdown = criterion(
                    restored[idx : idx + 1],
                    clean[idx : idx + 1],
                    observed[idx : idx + 1],
                    val_i[None, :],
                    lengths[idx : idx + 1],
                )
                row["total_loss"] = float(loss_breakdown.total)
                row["log_magnitude_l1"] = float(loss_breakdown.codec.multiscale_log_magnitude_l1)
                row["spectral_convergence"] = float(
                    loss_breakdown.codec.multiscale_spectral_convergence
                )
            records.append(row)

            for group in ("overall", severity):
                counts[group] += 1
                maxima[group] = max(maxima[group], obs_err)
                for key in (
                    "copy_missing_l1",
                    "model_missing_l1",
                    "copy_missing_spectral_l1",
                    "model_missing_spectral_l1",
                    "copy_missing_envelope_l1",
                    "model_missing_envelope_l1",
                    "copy_si_sdr_db",
                    "model_si_sdr_db",
                    "total_loss",
                    "log_magnitude_l1",
                    "spectral_convergence",
                ):
                    if key in row:
                        sums[group][key] += float(row[key])

    if not records:
        raise ValueError("Cannot evaluate an empty loader")

    def finalize(group: str) -> dict[str, float | int]:
        n = counts[group]
        summary_group: dict[str, float | int] = {
            key: value / n for key, value in sums[group].items()
        }
        copy_l1_mean = float(summary_group["copy_missing_l1"])
        model_l1_mean = float(summary_group["model_missing_l1"])
        copy_spec_mean = float(summary_group["copy_missing_spectral_l1"])
        model_spec_mean = float(summary_group["model_missing_spectral_l1"])
        summary_group["relative_missing_l1_improvement"] = 1.0 - model_l1_mean / copy_l1_mean
        summary_group["relative_missing_spectral_improvement"] = (
            1.0 - model_spec_mean / copy_spec_mean
        )
        summary_group["si_sdr_delta_db"] = float(summary_group["model_si_sdr_db"]) - float(
            summary_group["copy_si_sdr_db"]
        )
        summary_group["observed_max_error"] = maxima[group]
        summary_group["examples"] = n
        return summary_group

    summary = {
        "overall": finalize("overall"),
        "by_severity": {
            group: finalize(group) for group in sorted(counts) if group != "overall"
        },
    }
    return records, summary


def paired_bootstrap_model_comparison(
    candidate_records: Sequence[Mapping[str, Any]],
    reference_records: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "model_missing_l1",
    seed: int = 20260829,
    samples: int = 5_000,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """Bootstrap paired comparison between a candidate model and a reference model."""
    if not candidate_records or len(candidate_records) != len(reference_records):
        raise ValueError("Candidate and reference records must have equal non-zero length")
    if samples < 1:
        raise ValueError("Bootstrap samples must be positive")

    cand_by_id = {str(r["id"]): r for r in candidate_records}
    ref_by_id = {str(r["id"]): r for r in reference_records}
    if cand_by_id.keys() != ref_by_id.keys():
        raise ValueError("Candidate and reference record IDs do not match")

    ids = sorted(cand_by_id)
    cand = np.asarray([float(cand_by_id[i][metric_key]) for i in ids], dtype=np.float64)
    ref = np.asarray([float(ref_by_id[i][metric_key]) for i in ids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ids), size=(samples, len(ids)))
    cand_draws = cand[indices].mean(axis=1)
    ref_draws = ref[indices].mean(axis=1)

    if lower_is_better:
        if np.any(ref <= 0):
            raise ValueError("Reference values must be positive for relative reduction")
        point_rel = float(1.0 - cand.mean() / ref.mean())
        rel_draws = 1.0 - cand_draws / ref_draws
        diff_draws = ref_draws - cand_draws
        point_diff = float((ref - cand).mean())
        wins = float((cand < ref).mean())
    else:
        point_rel = float((cand.mean() - ref.mean()) / max(abs(ref.mean()), 1e-8))
        rel_draws = (cand_draws - ref_draws) / np.maximum(np.abs(ref_draws), 1e-8)
        diff_draws = cand_draws - ref_draws
        point_diff = float((cand - ref).mean())
        wins = float((cand > ref).mean())

    return {
        "metric": metric_key,
        "examples": len(ids),
        "bootstrap_samples": samples,
        "candidate_mean": float(cand.mean()),
        "reference_mean": float(ref.mean()),
        "relative_improvement": point_rel,
        "relative_improvement_ci95": [
            float(np.quantile(rel_draws, 0.025)),
            float(np.quantile(rel_draws, 0.975)),
        ],
        "mean_difference": point_diff,
        "mean_difference_ci95": [
            float(np.quantile(diff_draws, 0.025)),
            float(np.quantile(diff_draws, 0.975)),
        ],
        "example_win_fraction": wins,
    }


def build_comparison_leaderboard(
    model_results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build a unified leaderboard across baseline, pretrained, and hybrid models."""
    rows: list[dict[str, Any]] = []
    for model_name, payload in model_results.items():
        acoustic_overall = payload["acoustic"]["overall"]
        by_sev = payload["acoustic"].get("by_severity", {})
        asr = payload.get("asr", {})
        vs_wave = payload.get("vs_wave_unet", {})

        row: dict[str, Any] = {
            "model": model_name,
            "examples": int(acoustic_overall["examples"]),
            "missing_l1": float(acoustic_overall["model_missing_l1"]),
            "rel_missing_l1_vs_copy": float(
                acoustic_overall["relative_missing_l1_improvement"]
            ),
            "missing_spectral_l1": float(acoustic_overall["model_missing_spectral_l1"]),
            "rel_missing_spectral_vs_copy": float(
                acoustic_overall["relative_missing_spectral_improvement"]
            ),
            "missing_envelope_l1": float(acoustic_overall["model_missing_envelope_l1"]),
            "si_sdr_db": float(acoustic_overall["model_si_sdr_db"]),
            "si_sdr_delta_vs_copy_db": float(acoustic_overall["si_sdr_delta_db"]),
            "observed_max_error": float(acoustic_overall["observed_max_error"]),
        }
        for severity in ("mild", "medium", "severe"):
            if severity in by_sev:
                row[f"{severity}_missing_l1"] = float(by_sev[severity]["model_missing_l1"])
                row[f"{severity}_rel_vs_copy"] = float(
                    by_sev[severity]["relative_missing_l1_improvement"]
                )
                row[f"{severity}_missing_spectral_l1"] = float(
                    by_sev[severity]["model_missing_spectral_l1"]
                )
        if "missing_l1" in vs_wave:
            row["rel_missing_l1_vs_wave_unet"] = float(
                vs_wave["missing_l1"]["relative_improvement"]
            )
            row["win_fraction_vs_wave_unet"] = float(
                vs_wave["missing_l1"]["example_win_fraction"]
            )
        if "missing_spectral_l1" in vs_wave:
            row["rel_spectral_vs_wave_unet"] = float(
                vs_wave["missing_spectral_l1"]["relative_improvement"]
            )
        if "overall" in asr:
            row["wer_overall"] = float(asr["overall"]["wer"])
            row["cer_overall"] = float(asr["overall"]["cer"])
        for severity in ("mild", "medium", "severe"):
            if severity in asr:
                row[f"wer_{severity}"] = float(asr[severity]["wer"])
        rows.append(row)
    return rows
