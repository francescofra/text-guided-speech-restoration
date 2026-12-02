"""Unified multi-regime evaluation suite for General Speech Restoration (GSR).

Computes perceptual, intelligibility, and spectral metrics across all three
structured degradation regimes (``mild``, ``severe``, ``extreme``):

- **WER / CER** via frozen Whisper (``openai/whisper-base`` or ``small``),
  reusing ``speech_restore.training.text_metrics``;
- **UTMOS** (non-intrusive perceptual MOS via ``SpeechMOS`` / ``torch.hub``)
  with graceful ``NaN`` fallback when offline;
- **LSD (Log-Spectral Distance, dB)** — phase-invariant spectral fidelity;
- **PESQ** (wideband 16 kHz) & **STOI** — intrusive speech quality/intelligibility;
- **SI-SDR (dB)** — for direct continuity with the waveform baseline reports.

Supports controlled transcript conditioning modes at test time:
- ``oracle``: ground-truth manifest transcript;
- ``noisy_asr``: transcript predicted by Whisper on the degraded input audio;
- ``null``: empty transcript (tests unconditional fallback);
- ``shuffled``: mismatched transcript from another utterance (causal modality-collapse check).

Exports flat CSV tables, nested JSON summaries, and per-example JSONL logs
directly usable for report tables and figures.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from speech_restore.models.pretrained_restoration import prepare_controlled_text_conditioning

from .metrics import masked_si_sdr
from .text_metrics import (
    aggregate_error_rates,
    error_counts,
    paired_bootstrap_error_reduction,
)

TranscriptMode = str  # "oracle" | "noisy_asr" | "null" | "shuffled"


def log_spectral_distance_db(
    estimate: torch.Tensor,
    target: torch.Tensor,
    valid_samples: torch.Tensor | None = None,
    *,
    n_fft: int = 512,
    hop_length: int = 128,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Compute standard Log-Spectral Distance (LSD) in dB per item in a batch.

    Formula:
        ``LSD = mean_t( sqrt( mean_f( (10 * log10((|X|^2 + eps) / (|X_hat|^2 + eps)))^2 ) ) )``
    """
    if estimate.ndim == 1:
        estimate = estimate.unsqueeze(0)
        target = target.unsqueeze(0)
        if valid_samples is not None:
            valid_samples = valid_samples.unsqueeze(0)
    if estimate.shape != target.shape or estimate.ndim != 2:
        raise ValueError("estimate and target must have identical [B, T] shapes")

    scores: list[torch.Tensor] = []
    window = torch.hann_window(n_fft, device=estimate.device, dtype=torch.float32)
    for b in range(estimate.shape[0]):
        if valid_samples is not None:
            vlen = int(valid_samples[b].sum().item())
            est_1d = estimate[b, :vlen].float()
            tgt_1d = target[b, :vlen].float()
        else:
            est_1d = estimate[b].float()
            tgt_1d = target[b].float()
        if est_1d.numel() < n_fft:
            pad = n_fft - est_1d.numel()
            est_1d = torch.nn.functional.pad(est_1d, (0, pad))
            tgt_1d = torch.nn.functional.pad(tgt_1d, (0, pad))
        est_spec = torch.stft(
            est_1d, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=window, return_complex=True
        )
        tgt_spec = torch.stft(
            tgt_1d, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=window, return_complex=True
        )
        est_pow = est_spec.abs().square().clamp_min(epsilon)
        tgt_pow = tgt_spec.abs().square().clamp_min(epsilon)
        diff_db = 10.0 * (torch.log10(tgt_pow) - torch.log10(est_pow))
        frame_lsd = torch.sqrt(diff_db.square().mean(dim=0))
        scores.append(frame_lsd.mean())
    return torch.stack(scores)


def compute_pesq_score(
    estimate_1d: np.ndarray,
    target_1d: np.ndarray,
    sample_rate: int = 16_000,
) -> float:
    """Compute wideband PESQ if ``pesq`` is installed, else ``NaN``."""
    try:
        from pesq import pesq as pesq_fn  # type: ignore[import-not-found]

        mode = "wb" if sample_rate >= 16_000 else "nb"
        return float(pesq_fn(sample_rate, target_1d.astype(np.float32), estimate_1d.astype(np.float32), mode))
    except (ImportError, ValueError, RuntimeError):
        return float("nan")


def compute_stoi_score(
    estimate_1d: np.ndarray,
    target_1d: np.ndarray,
    sample_rate: int = 16_000,
) -> float:
    """Compute STOI if ``pystoi`` is installed, else ``NaN``."""
    try:
        from pystoi import stoi as stoi_fn  # type: ignore[import-not-found]

        return float(
            stoi_fn(target_1d.astype(np.float64), estimate_1d.astype(np.float64), sample_rate, extended=False)
        )
    except (ImportError, ValueError, RuntimeError):
        return float("nan")


class WhisperTranscriber:
    """Batched frozen Whisper ASR wrapper for WER evaluation and Noisy ASR transcripts."""

    def __init__(
        self,
        model_id: str = "openai/whisper-base",
        device: torch.device | str = "cpu",
        *,
        language: str = "en",
        batch_size: int = 16,
        max_new_tokens: int | None = None,
        no_repeat_ngram_size: int | None = None,
    ) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore[import-not-found]

        self.model_id = model_id
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.language = language
        self.max_new_tokens = int(max_new_tokens) if max_new_tokens is not None else None
        self.no_repeat_ngram_size = (
            int(no_repeat_ngram_size) if no_repeat_ngram_size is not None else None
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype).to(
            self.device
        )
        self.model.eval()
        self._is_english_only = model_id.endswith(".en")

    @property
    def decoding_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if not self._is_english_only:
            kwargs["language"] = self.language
            kwargs["task"] = "transcribe"
        if self.max_new_tokens is not None:
            kwargs["max_new_tokens"] = self.max_new_tokens
        if self.no_repeat_ngram_size is not None:
            kwargs["no_repeat_ngram_size"] = self.no_repeat_ngram_size
        return kwargs

    @torch.inference_mode()
    def transcribe_batch(
        self,
        waveforms_16k: Sequence[np.ndarray],
        sample_rate: int = 16_000,
    ) -> list[str]:
        if not waveforms_16k:
            return []
        outputs: list[str] = []
        gen_kwargs = self.decoding_kwargs
        for start in range(0, len(waveforms_16k), self.batch_size):
            chunk = [np.asarray(w, dtype=np.float32) for w in waveforms_16k[start : start + self.batch_size]]
            features = self.processor(
                chunk, sampling_rate=sample_rate, return_tensors="pt"
            ).input_features.to(device=self.device, dtype=self.model.dtype)
            predicted_ids = self.model.generate(features, **gen_kwargs)
            decoded = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)
            outputs.extend(str(text).strip() for text in decoded)
        return outputs


class UTMOSScorer:
    """Non-intrusive UTMOS perceptual quality scorer with safe offline fallback."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.predictor = None
        self.backend = "unavailable"
        try:
            self.predictor = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0",
                "utmos22_strong",
                trust_repo=True,
            ).to(self.device)
            self.predictor.eval()
            self.backend = "utmos22_strong"
        except (ImportError, OSError, RuntimeError, ValueError):
            self.predictor = None
            self.backend = "unavailable"

    @torch.inference_mode()
    def score_batch(self, waveforms_16k: Sequence[np.ndarray], sample_rate: int = 16_000) -> list[float]:
        if self.predictor is None:
            return [float("nan") for _ in waveforms_16k]
        scores: list[float] = []
        for wav in waveforms_16k:
            tensor = torch.as_tensor(wav, dtype=torch.float32, device=self.device).unsqueeze(0)
            score = self.predictor(tensor, sample_rate)
            scores.append(float(score.squeeze().item()))
        return scores


def _nanmean(values: Sequence[float]) -> float:
    finite = [v for v in values if not math.isnan(v) and not math.isinf(v)]
    if not finite:
        return float("nan")
    return float(sum(finite) / len(finite))


@dataclass
class GSREvaluationOptions:
    sample_rate: int = 16_000
    transcript_mode: TranscriptMode = "oracle"
    compute_pesq: bool = True
    compute_stoi: bool = True
    compute_utmos: bool = True
    compute_asr: bool = True


@torch.no_grad()
def evaluate_gsr_model(
    predict_fn: Callable[[dict[str, Any], list[str], torch.device], torch.Tensor],
    loader: Iterable[dict[str, Any]],
    device: torch.device,
    *,
    options: GSREvaluationOptions | None = None,
    transcriber: Any | None = None,
    utmos_scorer: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate any restoration callable across regimes with unified metrics.

    ``predict_fn(batch, conditioning_texts, device)`` must return restored 16 kHz
    waveforms of shape ``[B, T]``.
    """
    if options is None:
        options = GSREvaluationOptions()
    records: list[dict[str, Any]] = []
    restored_wavs_for_post: list[np.ndarray] = []

    for batch in loader:
        inputs = batch["model_inputs"]
        clean = batch["targets"]["clean_waveform"].to(device)
        degraded = inputs["degraded_waveform"].to(device)
        valid = inputs["valid_samples"].to(device)
        oracle_texts = [str(t) for t in inputs["text"]]
        ids = [str(i) for i in batch["analysis_metadata"]["id"]]
        regimes = [
            str(r)
            for r in batch["analysis_metadata"].get(
                "regime",
                [d.get("regime", d.get("severity", "unknown")) for d in batch["analysis_metadata"]["degradation"]],
            )
        ]

        # Prepare test-time transcript conditioning (oracle / noisy_asr / null / shuffled)
        if options.transcript_mode == "noisy_asr":
            if transcriber is None:
                raise ValueError("transcriber must be provided for transcript_mode='noisy_asr'")
            deg_list = [
                degraded[b, : int(valid[b].sum().item())].detach().cpu().numpy()
                for b in range(degraded.shape[0])
            ]
            conditioning_texts = list(
                transcriber.transcribe_batch(deg_list, sample_rate=options.sample_rate)
            )
        elif options.transcript_mode == "oracle":
            conditioning_texts = oracle_texts
        else:
            conditioning_texts = prepare_controlled_text_conditioning(
                oracle_texts, mode=options.transcript_mode
            )

        sanitized_inputs = dict(inputs)
        sanitized_inputs["text"] = list(conditioning_texts)
        sanitized_batch = {"model_inputs": sanitized_inputs}
        restored = predict_fn(sanitized_batch, conditioning_texts, device).to(device)
        if restored.shape != clean.shape:
            raise ValueError(f"Restored shape {tuple(restored.shape)} != clean {tuple(clean.shape)}")

        lsd_batch = log_spectral_distance_db(restored, clean, valid)
        deg_lsd_batch = log_spectral_distance_db(degraded, clean, valid)

        for b in range(clean.shape[0]):
            vlen = int(valid[b].sum().item())
            est_1d = restored[b, :vlen].detach().cpu().numpy().astype(np.float32)
            tgt_1d = clean[b, :vlen].detach().cpu().numpy().astype(np.float32)
            deg_1d = degraded[b, :vlen].detach().cpu().numpy().astype(np.float32)
            si_sdr_val = float(
                masked_si_sdr(restored[b : b + 1], clean[b : b + 1], valid[b : b + 1])
            )
            deg_si_sdr = float(
                masked_si_sdr(degraded[b : b + 1], clean[b : b + 1], valid[b : b + 1])
            )
            pesq_val = (
                compute_pesq_score(est_1d, tgt_1d, options.sample_rate)
                if options.compute_pesq
                else float("nan")
            )
            stoi_val = (
                compute_stoi_score(est_1d, tgt_1d, options.sample_rate)
                if options.compute_stoi
                else float("nan")
            )
            restored_wavs_for_post.append(est_1d)
            records.append(
                {
                    "id": ids[b],
                    "regime": regimes[b],
                    "transcript_mode": options.transcript_mode,
                    "oracle_text": oracle_texts[b],
                    "conditioning_text": conditioning_texts[b],
                    "lsd_db": float(lsd_batch[b].item()),
                    "degraded_lsd_db": float(deg_lsd_batch[b].item()),
                    "si_sdr_db": si_sdr_val,
                    "degraded_si_sdr_db": deg_si_sdr,
                    "pesq": pesq_val,
                    "stoi": stoi_val,
                    "utmos": float("nan"),
                    "degraded_rms": float(np.sqrt(np.mean(deg_1d**2) + 1e-12)),
                }
            )

    if not records:
        raise ValueError("Cannot evaluate an empty loader")

    # Batched UTMOS scoring
    if options.compute_utmos and utmos_scorer is not None:
        utmos_scores = utmos_scorer.score_batch(restored_wavs_for_post, sample_rate=options.sample_rate)
        for rec, score in zip(records, utmos_scores, strict=True):
            rec["utmos"] = float(score)

    # Batched Whisper ASR WER/CER scoring
    if options.compute_asr and transcriber is not None:
        hypotheses = transcriber.transcribe_batch(
            restored_wavs_for_post, sample_rate=options.sample_rate
        )
        for rec, hyp in zip(records, hypotheses, strict=True):
            counts = error_counts(str(rec["oracle_text"]), str(hyp))
            rec["asr_hypothesis"] = str(hyp)
            rec.update(counts)

    # Aggregate overall and per regime
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped["overall"].append(rec)
        grouped[str(rec["regime"])].append(rec)

    def _summarize(group_records: list[dict[str, Any]]) -> dict[str, Any]:
        pesq_vals = [float(r["pesq"]) for r in group_records]
        stoi_vals = [float(r["stoi"]) for r in group_records]
        utmos_vals = [float(r["utmos"]) for r in group_records]
        out: dict[str, Any] = {
            "examples": len(group_records),
            "lsd_db": _nanmean([float(r["lsd_db"]) for r in group_records]),
            "degraded_lsd_db": _nanmean([float(r["degraded_lsd_db"]) for r in group_records]),
            "si_sdr_db": _nanmean([float(r["si_sdr_db"]) for r in group_records]),
            "degraded_si_sdr_db": _nanmean([float(r["degraded_si_sdr_db"]) for r in group_records]),
            "pesq": _nanmean(pesq_vals),
            "pesq_valid_count": sum(1 for v in pesq_vals if not math.isnan(v) and not math.isinf(v)),
            "stoi": _nanmean(stoi_vals),
            "stoi_valid_count": sum(1 for v in stoi_vals if not math.isnan(v) and not math.isinf(v)),
            "utmos": _nanmean(utmos_vals),
            "utmos_valid_count": sum(1 for v in utmos_vals if not math.isnan(v) and not math.isinf(v)),
        }
        if all("word_errors" in r for r in group_records):
            asr_agg = aggregate_error_rates(group_records)
            out["wer"] = float(asr_agg["wer"])
            out["cer"] = float(asr_agg["cer"])
            out["word_errors"] = int(asr_agg["word_errors"])
            out["reference_words"] = int(asr_agg["reference_words"])
        else:
            out["wer"] = float("nan")
            out["cer"] = float("nan")
        return out

    summary = {
        "transcript_mode": options.transcript_mode,
        "overall": _summarize(grouped["overall"]),
        "by_regime": {
            regime: _summarize(grouped[regime])
            for regime in sorted(grouped)
            if regime != "overall"
        },
    }
    return records, summary


def export_gsr_evaluation_results(
    output_dir: Path,
    run_name: str,
    *,
    records: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write per-example JSONL, structured summary JSON, and report-ready CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / f"{run_name}_records.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

    full_summary = dict(summary)
    if extra_metadata:
        full_summary["metadata"] = dict(extra_metadata)
    json_path = output_dir / f"{run_name}_summary.json"
    json_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    csv_path = output_dir / f"{run_name}_metrics.csv"
    fieldnames = [
        "run_name",
        "transcript_mode",
        "regime",
        "examples",
        "wer",
        "cer",
        "utmos",
        "lsd_db",
        "degraded_lsd_db",
        "pesq",
        "stoi",
        "si_sdr_db",
        "degraded_si_sdr_db",
    ]
    rows_to_write: list[dict[str, Any]] = []
    mode = str(summary.get("transcript_mode", "oracle"))
    canonical_order = ("mild", "medium", "severe", "extreme")
    ordered_regimes: list[str] = ["overall"] + [
        r for r in canonical_order if r in summary.get("by_regime", {})
    ]
    for extra_r in sorted(summary.get("by_regime", {})):
        if extra_r not in ordered_regimes:
            ordered_regimes.append(extra_r)

    for reg in ordered_regimes:
        stats = summary["overall"] if reg == "overall" else summary["by_regime"][reg]
        rows_to_write.append(
            {
                "run_name": run_name,
                "transcript_mode": mode,
                "regime": reg,
                **{k: stats.get(k, "") for k in fieldnames[3:]},
            }
        )

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_to_write)

    return {"jsonl": jsonl_path, "json": json_path, "csv": csv_path}


def merge_ablation_csvs(csv_paths: Sequence[Path], output_csv: Path) -> Path:
    """Combine multiple ablation ``*_metrics.csv`` files into a single report CSV."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    for path in csv_paths:
        with Path(path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not fieldnames and reader.fieldnames:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                all_rows.append(dict(row))
    if not fieldnames:
        raise ValueError("No valid CSV rows found to merge")
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    return output_csv


def compute_paired_bootstrap_wer_table(
    records_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    reference_mode: str = "oracle",
    comparison_modes: Sequence[str] = ("null", "shuffled"),
    seed: int = 20_260_829,
    samples: int = 5_000,
) -> list[dict[str, Any]]:
    """Compute paired bootstrap WER/CER reductions (comparison - reference) per regime.

    A positive ``wer_absolute_reduction`` with ``ci95_low > 0`` proves that
    ``reference_mode`` (e.g. ``oracle``) significantly outperforms ``comparison_mode``
    (e.g. ``null`` or ``shuffled``) at the 95% confidence level.
    """
    if reference_mode not in records_by_mode:
        raise ValueError(f"reference_mode={reference_mode!r} not in records_by_mode")

    ref_all = list(records_by_mode[reference_mode])
    canonical = ("mild", "medium", "severe", "extreme")
    present_regimes = {str(r["regime"]) for r in ref_all}
    ordered_regimes = [r for r in canonical if r in present_regimes] + [
        r for r in sorted(present_regimes) if r not in canonical
    ]

    rows: list[dict[str, Any]] = []
    for comp_mode in comparison_modes:
        if comp_mode not in records_by_mode:
            continue
        comp_all = list(records_by_mode[comp_mode])
        for regime in ordered_regimes:
            ref_sub = [dict(r) for r in ref_all if str(r["regime"]) == regime]
            comp_sub = [dict(r) for r in comp_all if str(r["regime"]) == regime]
            if not ref_sub or len(ref_sub) != len(comp_sub):
                continue
            if not all("word_errors" in r for r in ref_sub) or not all(
                "word_errors" in r for r in comp_sub
            ):
                continue
            stats = paired_bootstrap_error_reduction(
                ref_sub, comp_sub, seed=seed, samples=samples
            )
            wer_ci = list(stats["wer_absolute_reduction_ci95"])  # type: ignore[arg-type]
            cer_ci = list(stats["cer_absolute_reduction_ci95"])  # type: ignore[arg-type]
            rows.append(
                {
                    "reference_mode": reference_mode,
                    "comparison_mode": comp_mode,
                    "regime": regime,
                    "examples": int(stats["examples"]),
                    "wer_reduction": float(stats["wer_absolute_reduction"]),
                    "wer_ci95_low": float(wer_ci[0]),
                    "wer_ci95_high": float(wer_ci[1]),
                    "significant_95": bool(float(wer_ci[0]) > 0.0),
                    "cer_reduction": float(stats["cer_absolute_reduction"]),
                    "cer_ci95_low": float(cer_ci[0]),
                    "cer_ci95_high": float(cer_ci[1]),
                }
            )
    return rows
