from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

Severity = Literal["mild", "medium", "severe"]
SEVERITIES: tuple[Severity, ...] = ("mild", "medium", "severe")


@dataclass(frozen=True)
class GilbertElliottPreset:
    loss_rate: float
    mean_burst_packets: float


@dataclass(frozen=True)
class DegradationProtocol:
    sample_rate: int = 16_000
    n_fft: int = 512
    hop_length: int = 128
    packet_duration_ms: int = 20
    seed: int = 20_260_829
    bandwidth_reduction: bool = False
    ensure_at_least_one_lost_packet: bool = True
    maximum_resampling_attempts: int = 64

    @property
    def packet_samples(self) -> int:
        return self.sample_rate * self.packet_duration_ms // 1000


DEFAULT_PROTOCOL = DegradationProtocol()
GE_PRESETS: dict[Severity, GilbertElliottPreset] = {
    "mild": GilbertElliottPreset(loss_rate=0.05, mean_burst_packets=3.0),
    "medium": GilbertElliottPreset(loss_rate=0.10, mean_burst_packets=5.0),
    "severe": GilbertElliottPreset(loss_rate=0.20, mean_burst_packets=8.0),
}
BANDWIDTH_CUTOFF_HZ: dict[Severity, int] = {
    "mild": 6_400,
    "medium": 4_000,
    "severe": 3_200,
}


@dataclass
class DegradationResult:
    waveform: torch.Tensor
    spectrogram_ri: torch.Tensor
    time_observed: torch.Tensor
    frequency_observed: torch.Tensor
    frame_observed: torch.Tensor
    tf_observed: torch.Tensor
    analysis_metadata: dict[str, object]


def seeded_rng(example_id: str, epoch: int, namespace: str, seed: int) -> np.random.Generator:
    payload = f"{seed}:{epoch}:{namespace}:{example_id}".encode()
    integer_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return np.random.default_rng(integer_seed)


def choose_severity(
    example_id: str, epoch: int, protocol: DegradationProtocol = DEFAULT_PROTOCOL
) -> Severity:
    """Choose a reproducible hidden band without exposing it to model inputs."""
    rng = seeded_rng(example_id, epoch, "severity-choice", protocol.seed)
    return SEVERITIES[int(rng.integers(0, len(SEVERITIES)))]


def apply_gilbert_elliott(
    audio: torch.Tensor,
    example_id: str,
    epoch: int,
    severity: Severity,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    preset = GE_PRESETS[severity]
    q_bad_to_good = 1.0 / preset.mean_burst_packets
    p_good_to_bad = preset.loss_rate * q_bad_to_good / (1.0 - preset.loss_rate)
    packet_count = math.ceil(audio.numel() / protocol.packet_samples)
    if packet_count == 0:
        raise ValueError("audio cannot be empty")

    lost = np.zeros(packet_count, dtype=bool)
    attempts = 0
    while True:
        namespace = f"ge:{severity}" if attempts == 0 else f"ge:{severity}:retry:{attempts}"
        rng = seeded_rng(example_id, epoch, namespace, protocol.seed)
        lost.fill(False)
        bad = bool(rng.random() < preset.loss_rate)
        for packet_index in range(packet_count):
            lost[packet_index] = bad
            bad = (
                not (rng.random() < q_bad_to_good)
                if bad
                else bool(rng.random() < p_good_to_bad)
            )
        attempts += 1
        if lost.any() or not protocol.ensure_at_least_one_lost_packet:
            break
        if attempts >= protocol.maximum_resampling_attempts:
            fallback_rng = seeded_rng(example_id, epoch, f"ge:{severity}:fallback", protocol.seed)
            lost[int(fallback_rng.integers(0, packet_count))] = True
            break

    output = audio.clone()
    observed = torch.ones_like(audio, dtype=torch.bool)
    for packet_index in np.flatnonzero(lost):
        start = packet_index * protocol.packet_samples
        end = min(start + protocol.packet_samples, audio.numel())
        output[start:end] = 0
        observed[start:end] = False

    metadata: dict[str, object] = {
        "packets": packet_count,
        "lost_packets": int(lost.sum()),
        "realized_loss_rate": float(lost.mean()),
        "p_good_to_bad": p_good_to_bad,
        "q_bad_to_good": q_bad_to_good,
        "sampling_attempts": attempts,
        "conditioned_on_nonzero_loss": protocol.ensure_at_least_one_lost_packet,
    }
    return output, observed, metadata


def apply_bandwidth_reduction(
    audio: torch.Tensor,
    severity: Severity,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    window = torch.hann_window(protocol.n_fft, device=audio.device)
    spectrum = torch.stft(
        audio,
        n_fft=protocol.n_fft,
        hop_length=protocol.hop_length,
        win_length=protocol.n_fft,
        window=window,
        return_complex=True,
    )
    frequencies = torch.linspace(
        0,
        protocol.sample_rate / 2,
        spectrum.shape[0],
        device=audio.device,
    )
    cutoff_hz = BANDWIDTH_CUTOFF_HZ[severity]
    observed = frequencies <= cutoff_hz
    masked = spectrum.clone()
    masked[~observed, :] = 0
    output = torch.istft(
        masked,
        n_fft=protocol.n_fft,
        hop_length=protocol.hop_length,
        win_length=protocol.n_fft,
        window=window,
        length=audio.numel(),
    )
    metadata: dict[str, object] = {
        "cutoff_hz": cutoff_hz,
        "removed_band_hz": [cutoff_hz, protocol.sample_rate / 2],
    }
    return output, observed.cpu(), metadata


def make_spectrogram_features(
    corrupted: torch.Tensor,
    time_observed: torch.Tensor,
    frequency_observed: torch.Tensor,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    window = torch.hann_window(protocol.n_fft, device=corrupted.device)
    spectrum = torch.stft(
        corrupted,
        n_fft=protocol.n_fft,
        hop_length=protocol.hop_length,
        win_length=protocol.n_fft,
        window=window,
        return_complex=True,
    )
    padded = F.pad(time_observed, (protocol.n_fft // 2,) * 2, value=True)
    frame_observed = padded.unfold(0, protocol.n_fft, protocol.hop_length).all(dim=1)
    if frame_observed.numel() != spectrum.shape[1]:
        raise RuntimeError("STFT/mask frame-count mismatch")
    tf_observed = frequency_observed[:, None] & frame_observed[None, :]
    return torch.view_as_real(spectrum), tf_observed, frame_observed


def degrade(
    clean: torch.Tensor,
    example_id: str,
    epoch: int,
    *,
    forced_severity: Severity | None = None,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> DegradationResult:
    if clean.ndim != 1:
        raise ValueError(f"Expected mono 1-D waveform, received shape {tuple(clean.shape)}")
    severity = forced_severity or choose_severity(example_id, epoch, protocol)
    ge_audio, time_observed, ge_metadata = apply_gilbert_elliott(
        clean, example_id, epoch, severity, protocol
    )
    frequency_bins = protocol.n_fft // 2 + 1
    if protocol.bandwidth_reduction:
        corrupted, frequency_observed, bandwidth_metadata = apply_bandwidth_reduction(
            ge_audio, severity, protocol
        )
        mode = "gilbert_elliott_plus_bandwidth_reduction"
    else:
        corrupted = ge_audio
        frequency_observed = torch.ones(
            frequency_bins, dtype=torch.bool, device=ge_audio.device
        )
        bandwidth_metadata = None
        mode = "gilbert_elliott_only"
    spectrogram_ri, tf_observed, frame_observed = make_spectrogram_features(
        corrupted, time_observed, frequency_observed, protocol
    )
    return DegradationResult(
        waveform=corrupted,
        spectrogram_ri=spectrogram_ri,
        time_observed=time_observed,
        frequency_observed=frequency_observed,
        frame_observed=frame_observed,
        tf_observed=tf_observed,
        analysis_metadata={
            "mode": mode,
            "severity": severity,
            "gilbert_elliott": ge_metadata,
            **(
                {"bandwidth_reduction": bandwidth_metadata}
                if bandwidth_metadata is not None
                else {}
            ),
        },
    )
