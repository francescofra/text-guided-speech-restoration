"""Structured 3-regime General Speech Restoration (GSR) degradation grid.

Implements three progressively harder degradation regimes designed to diagnose
and resolve modality collapse in text-guided speech restoration:

- ``mild``: Additive colored/white noise (SNR 5 to 15 dB) + mild synthetic reverb.
- ``severe``: Heavy noise (SNR -5 to 0 dB) + 4 kHz low-pass filter + clipping.
- ``extreme``: ``severe`` + contiguous time-masking / packet loss (20% to 30%
  of frames zeroed in 100-300 ms blocks), where acoustic context alone cannot
  recover missing phonemes and text conditioning becomes essential.

All corruptions are pure PyTorch/NumPy, deterministic per
``(example_id, epoch, regime, seed)``, and compatible with Kaggle without
requiring external noise or RIR corpora.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .shards import SpeechShardDataset

GSRRegime = str
GSR_REGIMES: tuple[str, ...] = ("mild", "severe", "extreme")


@dataclass(frozen=True)
class GSRRegimeConfig:
    snr_db_range: tuple[float, float] | None = None
    reverb_rt60_range: tuple[float, float] | None = None
    reverb_wet_range: tuple[float, float] | None = None
    lowpass_cutoff_hz: float | None = None
    clip_percentile_range: tuple[float, float] | None = None
    time_mask_ratio_range: tuple[float, float] | None = None
    time_mask_block_ms_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class GSRDegradationConfig:
    sample_rate: int = 16_000
    seed: int = 20_260_829
    regime_probabilities: tuple[float, ...] = (0.25, 0.35, 0.40)
    regime_names: tuple[str, ...] = ("mild", "severe", "extreme")
    mild: GSRRegimeConfig = GSRRegimeConfig(
        snr_db_range=(5.0, 15.0),
        reverb_rt60_range=(0.15, 0.35),
        reverb_wet_range=(0.15, 0.35),
    )
    medium: GSRRegimeConfig | None = None
    severe: GSRRegimeConfig = GSRRegimeConfig(
        snr_db_range=(-5.0, 0.0),
        reverb_rt60_range=None,
        reverb_wet_range=None,
        lowpass_cutoff_hz=4_000.0,
        clip_percentile_range=(0.65, 0.85),
    )
    extreme: GSRRegimeConfig = GSRRegimeConfig(
        snr_db_range=(-5.0, 0.0),
        reverb_rt60_range=None,
        reverb_wet_range=None,
        lowpass_cutoff_hz=4_000.0,
        clip_percentile_range=(0.65, 0.85),
        time_mask_ratio_range=(0.20, 0.30),
        time_mask_block_ms_range=(100.0, 300.0),
    )
    extra_regimes: tuple[tuple[str, GSRRegimeConfig], ...] = ()

    def regime_config(self, regime: GSRRegime) -> GSRRegimeConfig:
        for name, cfg in self.extra_regimes:
            if name == regime:
                return cfg
        if regime == "mild":
            return self.mild
        if regime == "medium" and self.medium is not None:
            return self.medium
        if regime == "severe":
            return self.severe
        if regime == "extreme":
            return self.extreme
        raise ValueError(f"Unsupported GSR regime: {regime!r}")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GSRDegradationConfig:
        def _parse_regime(raw: dict[str, Any]) -> GSRRegimeConfig:
            return GSRRegimeConfig(
                snr_db_range=(
                    (float(raw["snr_db_range"][0]), float(raw["snr_db_range"][1]))
                    if raw.get("snr_db_range") is not None
                    else None
                ),
                reverb_rt60_range=(
                    (float(raw["reverb_rt60_range"][0]), float(raw["reverb_rt60_range"][1]))
                    if raw.get("reverb_rt60_range") is not None
                    else None
                ),
                reverb_wet_range=(
                    (float(raw["reverb_wet_range"][0]), float(raw["reverb_wet_range"][1]))
                    if raw.get("reverb_wet_range") is not None
                    else None
                ),
                lowpass_cutoff_hz=(
                    float(raw["lowpass_cutoff_hz"])
                    if raw.get("lowpass_cutoff_hz") is not None
                    else None
                ),
                clip_percentile_range=(
                    (
                        float(raw["clip_percentile_range"][0]),
                        float(raw["clip_percentile_range"][1]),
                    )
                    if raw.get("clip_percentile_range") is not None
                    else None
                ),
                time_mask_ratio_range=(
                    (
                        float(raw["time_mask_ratio_range"][0]),
                        float(raw["time_mask_ratio_range"][1]),
                    )
                    if raw.get("time_mask_ratio_range") is not None
                    else None
                ),
                time_mask_block_ms_range=(
                    (
                        float(raw["time_mask_block_ms_range"][0]),
                        float(raw["time_mask_block_ms_range"][1]),
                    )
                    if raw.get("time_mask_block_ms_range") is not None
                    else None
                ),
            )

        regimes = payload.get("regimes", {})
        parsed = {str(name): _parse_regime(raw) for name, raw in regimes.items()}
        regime_names = tuple(parsed.keys()) if parsed else ("mild", "severe", "extreme")
        probs_raw = payload.get("regime_probabilities")
        if probs_raw is not None:
            probs = tuple(float(p) for p in probs_raw)
        elif len(regime_names) == 3:
            probs = (0.25, 0.35, 0.40)
        else:
            probs = tuple(1.0 / len(regime_names) for _ in regime_names)
        if len(probs) != len(regime_names):
            raise ValueError(
                f"regime_probabilities length ({len(probs)}) != regimes length ({len(regime_names)})"
            )
        known = {"mild", "medium", "severe", "extreme"}
        extras = tuple((k, v) for k, v in parsed.items() if k not in known)
        defaults = cls()
        return cls(
            sample_rate=int(payload.get("sample_rate", 16_000)),
            seed=int(payload.get("seed", 20_260_829)),
            regime_probabilities=probs,
            regime_names=regime_names,
            mild=parsed.get("mild", defaults.mild),
            medium=parsed.get("medium"),
            severe=parsed.get("severe", defaults.severe),
            extreme=parsed.get("extreme", defaults.extreme),
            extra_regimes=extras,
        )


DEFAULT_GSR_CONFIG = GSRDegradationConfig()


@dataclass
class GSRDegradationResult:
    waveform: torch.Tensor
    time_observed: torch.Tensor
    regime: GSRRegime
    analysis_metadata: dict[str, object]


def _seeded_rng(example_id: str, epoch: int, namespace: str, seed: int) -> np.random.Generator:
    payload = f"{seed}:{epoch}:{namespace}:{example_id}".encode()
    integer_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return np.random.default_rng(integer_seed)


def choose_gsr_regime(
    example_id: str,
    epoch: int,
    config: GSRDegradationConfig = DEFAULT_GSR_CONFIG,
) -> GSRRegime:
    """Deterministically select one of the configured degradation regimes for training."""
    rng = _seeded_rng(example_id, epoch, "gsr-regime", config.seed)
    probs = np.asarray(config.regime_probabilities, dtype=np.float64)
    probs = probs / probs.sum()
    names = config.regime_names
    index = int(rng.choice(len(names), p=probs))
    return names[index]


def _generate_colored_noise(length: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Generate realistic white, pink (1/f), or speech-shaped noise."""
    noise_type = str(rng.choice(["white", "pink", "brown", "speech_band"]))
    white = rng.standard_normal(length).astype(np.float32)
    if noise_type == "white":
        return white, noise_type
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0)
    freqs_safe = np.maximum(freqs, 1.0 / max(length, 2))
    if noise_type == "pink":
        scale = 1.0 / np.sqrt(freqs_safe)
    elif noise_type == "brown":
        scale = 1.0 / freqs_safe
    else:
        # Speech-band emphasis around 300 Hz - 3 kHz at 16 kHz (normalized ~0.02-0.19)
        scale = np.exp(-0.5 * ((np.log(freqs_safe + 1e-4) - math.log(0.06)) / 0.9) ** 2)
    scale[0] = 0.0
    colored = np.fft.irfft(spectrum * scale, n=length).astype(np.float32)
    std = float(np.std(colored))
    if std > 1e-8:
        colored /= std
    return colored, noise_type


def apply_additive_noise(
    audio: torch.Tensor,
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Mix deterministic colored or white noise at the requested SNR (dB)."""
    noise_np, noise_type = _generate_colored_noise(audio.numel(), rng)
    noise = torch.from_numpy(noise_np).to(device=audio.device, dtype=torch.float32)
    work = audio.float()
    signal_power = work.square().mean().clamp_min(1e-8)
    noise_power = noise.square().mean().clamp_min(1e-8)
    target_noise_power = signal_power * (10.0 ** (-snr_db / 10.0))
    scaled_noise = noise * torch.sqrt(target_noise_power / noise_power)
    mixed = work + scaled_noise
    return mixed.to(audio.dtype), {"snr_db": float(snr_db), "noise_type": noise_type}


def apply_synthetic_reverb(
    audio: torch.Tensor,
    sample_rate: int,
    rt60_s: float,
    wet_mix: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Convolve with a lightweight exponentially decaying synthetic RIR."""
    rir_len = max(32, min(round(rt60_s * sample_rate), sample_rate))
    t = np.arange(rir_len, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(rt60_s, 1e-3))
    rir_np = rng.standard_normal(rir_len).astype(np.float32) * decay
    rir_np[0] = 1.0
    # Smooth tail energy to avoid gain explosion
    tail_norm = float(np.sqrt(np.sum(rir_np[1:] ** 2)) + 1e-8)
    rir_np[1:] = rir_np[1:] / tail_norm * float(wet_mix)
    rir_np /= float(np.sqrt(np.sum(rir_np**2)) + 1e-8)

    work = audio.float()
    rir = torch.from_numpy(rir_np).to(device=audio.device, dtype=torch.float32)
    fft_size = 1 << (work.numel() + rir_len - 1).bit_length()
    conv = torch.fft.irfft(
        torch.fft.rfft(work, n=fft_size) * torch.fft.rfft(rir, n=fft_size),
        n=fft_size,
    )[: work.numel()]
    # Match input RMS to avoid artificial attenuation
    in_rms = work.square().mean().sqrt().clamp_min(1e-6)
    out_rms = conv.square().mean().sqrt().clamp_min(1e-6)
    conv = conv * (in_rms / out_rms)
    return conv.to(audio.dtype), {"rt60_s": float(rt60_s), "wet_mix": float(wet_mix)}


def apply_lowpass_filter(
    audio: torch.Tensor,
    sample_rate: int,
    cutoff_hz: float,
    *,
    transition_hz: float = 250.0,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Apply a smooth zero-phase frequency-domain low-pass filter."""
    work = audio.float()
    n = work.numel()
    spectrum = torch.fft.rfft(work)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sample_rate)).to(audio.device)
    # Smooth raised-cosine roll-off around cutoff_hz to avoid ringing
    low = max(0.0, cutoff_hz - transition_hz / 2.0)
    high = min(sample_rate / 2.0, cutoff_hz + transition_hz / 2.0)
    mask = torch.ones_like(freqs)
    if high > low:
        trans = (freqs > low) & (freqs < high)
        mask[trans] = 0.5 * (1.0 + torch.cos(math.pi * (freqs[trans] - low) / (high - low)))
    mask[freqs >= high] = 0.0
    filtered = torch.fft.irfft(spectrum * mask, n=n)
    return filtered.to(audio.dtype), {"cutoff_hz": float(cutoff_hz)}


def apply_clipping(
    audio: torch.Tensor,
    clip_percentile: float,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Apply hard/soft amplitude clipping at a quantile of |x| and restore peak."""
    work = audio.float()
    abs_audio = work.abs()
    peak = float(abs_audio.max().clamp_min(1e-6))
    threshold = float(torch.quantile(abs_audio, clip_percentile).clamp_min(1e-4))
    clipped = work.clamp(-threshold, threshold)
    # Re-normalize peak toward original dynamic range so downstream gain stays consistent
    clipped = clipped * (peak / max(threshold, 1e-6)) * 0.95
    clipped = clipped.clamp(-1.0, 1.0)
    clipped_fraction = float((abs_audio >= threshold).float().mean())
    return clipped.to(audio.dtype), {
        "clip_percentile": float(clip_percentile),
        "clip_threshold": threshold,
        "clipped_fraction": clipped_fraction,
    }


def apply_time_masking(
    audio: torch.Tensor,
    sample_rate: int,
    ratio_range: tuple[float, float],
    block_ms_range: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Zero out disjoint temporal bursts respecting both ratio budget and duration bounds."""
    if audio.ndim != 1:
        raise ValueError(f"Expected mono 1-D waveform, received shape {tuple(audio.shape)}")
    total_samples = audio.numel()
    if total_samples == 0:
        raise ValueError("Waveform cannot be empty")
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    r_lo, r_hi = float(ratio_range[0]), float(ratio_range[1])
    b_lo, b_hi = float(block_ms_range[0]), float(block_ms_range[1])
    if not (math.isfinite(r_lo) and math.isfinite(r_hi)) or not (0.0 <= r_lo <= r_hi <= 1.0):
        raise ValueError(f"Invalid ratio_range {ratio_range!r}; expected finite bounds in [0, 1]")
    if not (math.isfinite(b_lo) and math.isfinite(b_hi)) or not (0.0 < b_lo <= b_hi):
        raise ValueError(f"Invalid block_ms_range {block_ms_range!r}; expected positive ordered bounds")

    target_ratio = float(rng.uniform(r_lo, r_hi))
    raw_target = round(total_samples * target_ratio)
    if target_ratio == 0.0 or (r_lo == 0.0 and raw_target == 0):
        observed = torch.ones(total_samples, dtype=torch.bool, device=audio.device)
        return audio.clone(), observed, {
            "target_mask_ratio": target_ratio,
            "realized_mask_ratio": 0.0,
            "num_blocks": 0,
            "block_spans_samples": [],
            "block_spans_ms": [],
            "block_duration_clamped": False,
        }

    target_masked = max(1, min(total_samples, raw_target))

    min_block = max(1, round(b_lo * sample_rate / 1000.0))
    max_block = max(min_block, round(b_hi * sample_rate / 1000.0))
    max_block = min(max_block, max(min_block, total_samples))

    # Feasible number of disjoint bursts separated by at least 1 observed sample
    k_min = math.ceil(target_masked / max_block)
    k_max = min(target_masked // min_block, total_samples - target_masked + 1)

    block_duration_clamped = False
    if 1 <= k_min <= k_max:
        num_bursts = int(rng.integers(k_min, k_max + 1))
        cap = max_block - min_block
        remaining_extra = target_masked - num_bursts * min_block
        lengths = [min_block] * num_bursts
        order = rng.permutation(num_bursts).tolist()
        for pos_idx, slot in enumerate(order):
            slots_left = num_bursts - pos_idx - 1
            low = max(0, remaining_extra - slots_left * cap)
            high = min(cap, remaining_extra)
            add = int(rng.integers(low, high + 1)) if high > low else low
            lengths[slot] += add
            remaining_extra -= add
    else:
        # Infeasible duration constraint (e.g. target_masked < min_block): preserve ratio budget
        lengths = [target_masked]
        block_duration_clamped = True

    num_bursts = len(lengths)
    slack = total_samples - target_masked - (num_bursts - 1)
    if slack > 0:
        cuts = np.sort(rng.integers(0, slack + 1, size=num_bursts)).tolist()
        gaps = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, num_bursts)] + [slack - cuts[-1]]
    else:
        gaps = [0] * (num_bursts + 1)

    observed = torch.ones(total_samples, dtype=torch.bool, device=audio.device)
    cursor = gaps[0]
    for burst_idx, blen in enumerate(lengths):
        observed[cursor : cursor + blen] = False
        cursor += blen + 1 + gaps[burst_idx + 1]

    # Extract exact half-open sample spans and rounded millisecond spans from realized mask
    spans_samples: list[list[int]] = []
    spans_ms: list[list[float]] = []
    obs_list = observed.detach().cpu().tolist()
    in_gap = False
    gap_start = 0
    for idx_s, is_obs in enumerate(obs_list):
        if not is_obs and not in_gap:
            gap_start = idx_s
            in_gap = True
        elif is_obs and in_gap:
            spans_samples.append([gap_start, idx_s])
            spans_ms.append(
                [round(gap_start * 1000.0 / sample_rate, 1), round(idx_s * 1000.0 / sample_rate, 1)]
            )
            in_gap = False
    if in_gap:
        spans_samples.append([gap_start, total_samples])
        spans_ms.append(
            [
                round(gap_start * 1000.0 / sample_rate, 1),
                round(total_samples * 1000.0 / sample_rate, 1),
            ]
        )

    output = torch.where(observed, audio, torch.zeros_like(audio))
    realized_ratio = float((~observed).float().mean().item())
    return output, observed, {
        "target_mask_ratio": target_ratio,
        "realized_mask_ratio": realized_ratio,
        "num_blocks": len(spans_samples),
        "block_spans_samples": spans_samples,
        "block_spans_ms": spans_ms,
        "block_duration_clamped": block_duration_clamped,
    }


def apply_gsr_degradation(
    clean: torch.Tensor,
    example_id: str,
    epoch: int = 0,
    *,
    forced_regime: GSRRegime | None = None,
    config: GSRDegradationConfig = DEFAULT_GSR_CONFIG,
) -> GSRDegradationResult:
    """Apply deterministic 3-regime GSR degradation to a mono 1-D waveform."""
    if clean.ndim != 1:
        raise ValueError(f"Expected mono 1-D waveform, received shape {tuple(clean.shape)}")
    if clean.numel() == 0:
        raise ValueError("Waveform cannot be empty")

    regime = forced_regime or choose_gsr_regime(example_id, epoch, config)
    rcfg = config.regime_config(regime)
    rng = _seeded_rng(example_id, epoch, f"gsr-ops:{regime}", config.seed)

    work = clean.clone().float()
    meta: dict[str, object] = {"regime": regime, "sample_rate": config.sample_rate}

    # 1. Mild synthetic reverb (if enabled for regime)
    if rcfg.reverb_rt60_range is not None and rcfg.reverb_wet_range is not None:
        rt60 = float(rng.uniform(*rcfg.reverb_rt60_range))
        wet = float(rng.uniform(*rcfg.reverb_wet_range))
        work, reverb_meta = apply_synthetic_reverb(work, config.sample_rate, rt60, wet, rng)
        meta["reverb"] = reverb_meta

    # 2. Low-pass filter (if enabled)
    if rcfg.lowpass_cutoff_hz is not None:
        work, lpf_meta = apply_lowpass_filter(work, config.sample_rate, rcfg.lowpass_cutoff_hz)
        meta["lowpass"] = lpf_meta

    # 3. Clipping (if enabled)
    if rcfg.clip_percentile_range is not None:
        pct = float(rng.uniform(*rcfg.clip_percentile_range))
        work, clip_meta = apply_clipping(work, pct)
        meta["clipping"] = clip_meta

    # 4. Additive noise at target SNR (optional; skipped for clean gap-only inpainting)
    if rcfg.snr_db_range is not None:
        snr_db = float(rng.uniform(*rcfg.snr_db_range))
        work, noise_meta = apply_additive_noise(work, snr_db, rng)
        meta["noise"] = noise_meta
    else:
        meta["noise"] = None

    # Peak safety clamp before time-masking
    peak = float(work.abs().max())
    if peak > 1.0:
        work = work / peak

    # 5. Time-masking / packet loss (extreme regime)
    if rcfg.time_mask_ratio_range is not None and rcfg.time_mask_block_ms_range is not None:
        work, time_observed, mask_meta = apply_time_masking(
            work,
            config.sample_rate,
            rcfg.time_mask_ratio_range,
            rcfg.time_mask_block_ms_range,
            rng,
        )
        meta["time_masking"] = mask_meta
    else:
        time_observed = torch.ones_like(work, dtype=torch.bool)
        meta["time_masking"] = {"realized_mask_ratio": 0.0, "num_blocks": 0, "block_spans_ms": []}

    return GSRDegradationResult(
        waveform=work.to(clean.dtype),
        time_observed=time_observed,
        regime=regime,
        analysis_metadata=meta,
    )


class GSRSpeechShardDataset(SpeechShardDataset):
    """Stream clean targets and on-the-fly 3-regime GSR corruptions from TAR or unpacked shards."""

    def __init__(
        self,
        root: Path,
        split: str,
        *,
        training: bool,
        shuffle_buffer: int = 512,
        gsr_config: GSRDegradationConfig = DEFAULT_GSR_CONFIG,
        forced_regime: GSRRegime | None = None,
        verify_audio_hash: bool = True,
        include_ids: Iterable[str] | None = None,
        cache_in_memory: bool = False,
    ) -> None:
        import json

        from torch.utils.data import IterableDataset

        from .degradation import DEFAULT_PROTOCOL

        IterableDataset.__init__(self)
        self.root = Path(root)
        self.split = split
        self.training = training
        self.shuffle_buffer = shuffle_buffer
        self.protocol = DEFAULT_PROTOCOL
        self.verify_audio_hash = verify_audio_hash
        self.epoch = 0
        self.gsr_config = gsr_config
        self.forced_regime = forced_regime
        self.cache_in_memory = bool(cache_in_memory)
        self._cached_items: list[tuple[str, str, torch.Tensor]] | None = None

        manifest = self.root / "manifests" / f"{split}.jsonl"
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line]
        if include_ids is not None:
            requested = {str(example_id) for example_id in include_ids}
            records = [row for row in records if str(row["id"]) in requested]
            found = {str(row["id"]) for row in records}
            missing = requested - found
            if missing:
                preview = sorted(missing)[:5]
                raise ValueError(f"Subset IDs absent from {split!r} manifest: {preview}")
            if not records:
                raise ValueError("include_ids selected no records")

        if len({str(row["id"]) for row in records}) != len(records):
            raise ValueError(f"Duplicate utterance IDs detected in {split!r} manifest")
        self.by_member = {row["materialized_audio"]["member"]: row for row in records}
        if len(self.by_member) != len(records):
            raise ValueError(f"Duplicate shard member paths detected in {split!r} manifest")
        self._expected_ids = {str(row["id"]) for row in records}
        self._records_by_shard_stem: dict[str, list[dict[str, Any]]] = {}
        for row in records:
            shard_name = str(row["materialized_audio"].get("shard", ""))
            stem = Path(shard_name).stem if shard_name else ""
            if stem:
                self._records_by_shard_stem.setdefault(stem, []).append(row)

        shards_dir = self.root / "shards"
        tar_shards = sorted(shards_dir.glob(f"{split}-*.tar"))
        dir_shards = [p for p in sorted(shards_dir.glob(f"{split}-*")) if p.is_dir()]
        self.shards = tar_shards if tar_shards else dir_shards
        if not self.shards:
            raise FileNotFoundError(
                f"No TAR or unpacked directory shards found for split {split!r} under {shards_dir}"
            )

        if self.cache_in_memory:
            self._preload_into_ram()

    def _preload_into_ram(self) -> None:
        """Decode all selected utterances once into compact int16 PCM tensors in CPU RAM."""
        import tarfile
        from concurrent.futures import ThreadPoolExecutor

        cached: list[tuple[str, str, torch.Tensor]] = []
        seen_ids: set[str] = set()

        def _encode_entry(payload: bytes, record: dict[str, Any]) -> tuple[str, str, torch.Tensor]:
            clean = self._decode(payload, record)
            pcm16 = (clean * 32767.0).round().clamp(-32768.0, 32767.0).to(torch.int16)
            return str(record["id"]), str(record["text_normalized"]), pcm16

        for shard_path in self.shards:
            if shard_path.is_dir():
                candidates = self._records_by_shard_stem.get(shard_path.name)
                if candidates is None:
                    candidates = [
                        rec for rec in self.by_member.values() if str(rec["id"]) not in seen_ids
                    ]

                def _read_one(
                    record: dict[str, Any],
                    _shard: Path = shard_path,
                ) -> tuple[str, str, torch.Tensor] | None:
                    member_rel = str(record["materialized_audio"]["member"])
                    file_path = _shard / member_rel
                    if not file_path.is_file():
                        alt = _shard / Path(member_rel).name
                        if alt.is_file():
                            file_path = alt
                        else:
                            return None
                    return _encode_entry(file_path.read_bytes(), record)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    for item in pool.map(_read_one, candidates):
                        if item is not None and item[0] not in seen_ids:
                            seen_ids.add(item[0])
                            cached.append(item)
                continue

            with tarfile.open(shard_path, "r") as archive:
                for member in archive:
                    if not member.isfile() or member.name not in self.by_member:
                        continue
                    record = self.by_member[member.name]
                    if str(record["id"]) in seen_ids:
                        continue
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise ValueError(f"Could not extract {member.name} from {shard_path}")
                    item = _encode_entry(extracted.read(), record)
                    seen_ids.add(item[0])
                    cached.append(item)

        missing_payloads = self._expected_ids - seen_ids
        if missing_payloads:
            preview = sorted(missing_payloads)[:5]
            raise FileNotFoundError(
                f"Missing {len(missing_payloads)} audio payload(s) for split {self.split!r}: {preview}"
            )
        self._cached_items = cached

    def _build_from_clean(self, example_id: str, text: str, clean: torch.Tensor) -> dict[str, Any]:
        result = apply_gsr_degradation(
            clean,
            example_id,
            self.epoch if self.training else 0,
            forced_regime=self.forced_regime,
            config=self.gsr_config,
        )
        return {
            "id": example_id,
            "text": text,
            "clean": clean,
            "corrupted": result.waveform,
            "time_observed": result.time_observed,
            "regime": result.regime,
            "analysis_metadata": result.analysis_metadata,
        }

    def _build_item(self, payload: bytes, record: dict[str, Any]) -> dict[str, Any]:
        clean = self._decode(payload, record)
        return self._build_from_clean(str(record["id"]), str(record["text_normalized"]), clean)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self._cached_items is None:
            yield from super().__iter__()
            return

        import random

        from torch.utils.data import get_worker_info

        indices = list(range(len(self._cached_items)))
        if self.training:
            rng = random.Random(self.gsr_config.seed + self.epoch)
            rng.shuffle(indices)
        worker = get_worker_info()
        if worker is not None:
            indices = indices[worker.id :: worker.num_workers]
        for idx in indices:
            example_id, text, pcm16 = self._cached_items[idx]
            clean = pcm16.float() / 32767.0
            yield self._build_from_clean(example_id, text, clean)

    def _items(self, shards: Iterable[Path]) -> Iterator[dict[str, Any]]:
        import tarfile

        for shard_path in shards:
            if shard_path.is_dir():
                candidates = self._records_by_shard_stem.get(shard_path.name)
                if candidates is None:
                    candidates = list(self.by_member.values())
                for record in candidates:
                    member_rel = str(record["materialized_audio"]["member"])
                    file_path = shard_path / member_rel
                    if not file_path.is_file():
                        alt = shard_path / Path(member_rel).name
                        if alt.is_file():
                            file_path = alt
                        else:
                            continue
                    yield self._build_item(file_path.read_bytes(), record)
                continue

            with tarfile.open(shard_path, "r") as archive:
                for member in archive:
                    if not member.isfile() or member.name not in self.by_member:
                        continue
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise ValueError(f"Could not extract {member.name} from {shard_path}")
                    record = self.by_member[member.name]
                    yield self._build_item(extracted.read(), record)


def collate_gsr_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length GSR examples into padded tensors."""
    if not items:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([item["clean"].numel() for item in items], dtype=torch.long)
    max_samples = int(lengths.max())

    def pad_waveforms(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack([F.pad(value, (0, max_samples - value.numel())) for value in values])

    def pad_masks(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(
            [F.pad(value, (0, max_samples - value.numel()), value=False) for value in values]
        ).bool()

    valid_samples = torch.arange(max_samples).unsqueeze(0) < lengths.unsqueeze(1)
    return {
        "model_inputs": {
            "degraded_waveform": pad_waveforms([item["corrupted"] for item in items]),
            "time_observed": pad_masks([item["time_observed"] for item in items]),
            "valid_samples": valid_samples,
            "text": [str(item["text"]) for item in items],
            "lengths": lengths,
        },
        "targets": {
            "clean_waveform": pad_waveforms([item["clean"] for item in items]),
        },
        "analysis_metadata": {
            "id": [str(item["id"]) for item in items],
            "regime": [str(item["regime"]) for item in items],
            "degradation": [item["analysis_metadata"] for item in items],
        },
    }
