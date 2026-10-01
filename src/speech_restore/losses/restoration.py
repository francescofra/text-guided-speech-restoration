from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from speech_restore.data.degradation import DEFAULT_PROTOCOL, DegradationProtocol


def stft_ri(
    waveform: torch.Tensor,
    lengths: torch.Tensor | None = None,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> torch.Tensor:
    """Return complex STFTs as padded ``[B, F, T, 2]`` tensors.

    When lengths are supplied, every item is transformed before batch padding.
    This matches the dataset pipeline and avoids reflection-padding artefacts at
    the artificial end of shorter waveforms.
    """
    window = torch.hann_window(protocol.n_fft, device=waveform.device)
    if lengths is None:
        spectrum = torch.stft(
            waveform,
            n_fft=protocol.n_fft,
            hop_length=protocol.hop_length,
            win_length=protocol.n_fft,
            window=window,
            return_complex=True,
        )
        return torch.view_as_real(spectrum)

    spectra = []
    maximum_frames = 0
    for index, length in enumerate(lengths.tolist()):
        spectrum = torch.stft(
            waveform[index, : int(length)],
            n_fft=protocol.n_fft,
            hop_length=protocol.hop_length,
            win_length=protocol.n_fft,
            window=window,
            return_complex=True,
        )
        spectra.append(spectrum)
        maximum_frames = max(maximum_frames, spectrum.shape[-1])
    padded = [
        torch.nn.functional.pad(item, (0, maximum_frames - item.shape[-1])) for item in spectra
    ]
    return torch.view_as_real(torch.stack(padded))


def istft_from_ri(
    spectrogram_ri: torch.Tensor,
    lengths: torch.Tensor,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> torch.Tensor:
    """Invert a padded [B,F,L,2] batch, preserving each original length."""
    window = torch.hann_window(protocol.n_fft, device=spectrogram_ri.device)
    complex_spectrum = torch.view_as_complex(spectrogram_ri.contiguous())
    maximum = int(lengths.max())
    outputs = []
    for index, length in enumerate(lengths.tolist()):
        frame_count = int(length) // protocol.hop_length + 1
        waveform = torch.istft(
            complex_spectrum[index, :, :frame_count],
            n_fft=protocol.n_fft,
            hop_length=protocol.hop_length,
            win_length=protocol.n_fft,
            window=window,
            length=int(length),
        )
        outputs.append(torch.nn.functional.pad(waveform, (0, maximum - int(length))))
    return torch.stack(outputs)


@dataclass
class RestorationLossBreakdown:
    total: torch.Tensor
    complex_l1: torch.Tensor
    compressed_magnitude_l1: torch.Tensor
    missing_region_l1: torch.Tensor
    spectral_convergence: torch.Tensor
    waveform_l1: torch.Tensor


class RestorationLoss(nn.Module):
    def __init__(
        self,
        *,
        complex_weight: float = 0.5,
        compressed_magnitude_weight: float = 0.5,
        missing_weight: float = 2.0,
        spectral_convergence_weight: float = 1.0,
        waveform_weight: float = 0.5,
        protocol: DegradationProtocol = DEFAULT_PROTOCOL,
    ) -> None:
        super().__init__()
        self.complex_weight = complex_weight
        self.compressed_magnitude_weight = compressed_magnitude_weight
        self.missing_weight = missing_weight
        self.spectral_convergence_weight = spectral_convergence_weight
        self.waveform_weight = waveform_weight
        self.protocol = protocol

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask
        while expanded.ndim < values.ndim:
            expanded = expanded.unsqueeze(-1)
        expanded = expanded.expand_as(values)
        denominator = expanded.sum().clamp_min(1)
        return (values * expanded).sum() / denominator

    def forward(
        self,
        predicted_ri: torch.Tensor,
        clean_waveform: torch.Tensor,
        tf_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor,
    ) -> RestorationLossBreakdown:
        target_ri = stft_ri(clean_waveform, lengths, self.protocol)
        if predicted_ri.shape != target_ri.shape:
            raise ValueError(
                f"Prediction/target STFT mismatch: {predicted_ri.shape} vs {target_ri.shape}"
            )
        if tf_observed.shape != target_ri.shape[:3]:
            raise ValueError("TF mask does not match target STFT")

        frame_valid = torch.arange(target_ri.shape[2], device=lengths.device)[None, :] <= (
            lengths[:, None] // self.protocol.hop_length
        )
        valid_tf = frame_valid[:, None, :].expand_as(tf_observed)
        complex_error = (predicted_ri - target_ri).abs()
        complex_l1 = self._masked_mean(complex_error, valid_tf)

        predicted_complex = torch.view_as_complex(predicted_ri.contiguous())
        target_complex = torch.view_as_complex(target_ri.contiguous())
        missing_tf = (~tf_observed) & valid_tf
        missing_region_l1 = self._masked_mean(complex_error, missing_tf)

        # log1p is finite at zero and does not give the model a large reward for
        # filling silent/missing bins with tiny periodic energy.
        magnitude_error = (
            torch.log1p(10.0 * predicted_complex.abs()) - torch.log1p(10.0 * target_complex.abs())
        ).abs()
        compressed_magnitude_l1 = self._masked_mean(magnitude_error, missing_tf)

        valid_complex = valid_tf.unsqueeze(-1).expand_as(predicted_ri)
        difference = (predicted_ri - target_ri) * valid_complex
        reference = target_ri * valid_complex
        spectral_convergence = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(
            reference
        ).clamp_min(1e-8)

        predicted_waveform = istft_from_ri(predicted_ri, lengths, self.protocol)
        waveform_l1 = self._masked_mean((predicted_waveform - clean_waveform).abs(), valid_samples)
        total = (
            self.complex_weight * complex_l1
            + self.compressed_magnitude_weight * compressed_magnitude_l1
            + self.missing_weight * missing_region_l1
            + self.spectral_convergence_weight * spectral_convergence
            + self.waveform_weight * waveform_l1
        )
        return RestorationLossBreakdown(
            total=total,
            complex_l1=complex_l1,
            compressed_magnitude_l1=compressed_magnitude_l1,
            missing_region_l1=missing_region_l1,
            spectral_convergence=spectral_convergence,
            waveform_l1=waveform_l1,
        )
