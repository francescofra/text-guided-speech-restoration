from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class WaveformCodecLossBreakdown:
    total: torch.Tensor
    waveform_l1: torch.Tensor
    multiscale_log_magnitude_l1: torch.Tensor
    multiscale_spectral_convergence: torch.Tensor
    multiscale_complex_l1: torch.Tensor


class WaveformCodecLoss(nn.Module):
    """Masked waveform and multi-resolution STFT reconstruction objective."""

    def __init__(
        self,
        *,
        fft_sizes: tuple[int, ...] = (256, 512, 1024),
        waveform_weight: float = 1.0,
        magnitude_weight: float = 1.0,
        spectral_weight: float = 1.0,
        complex_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(int(value) for value in fft_sizes)
        self.waveform_weight = float(waveform_weight)
        self.magnitude_weight = float(magnitude_weight)
        self.spectral_weight = float(spectral_weight)
        self.complex_weight = float(complex_weight)

    @staticmethod
    def _masked_waveform_l1(
        estimate: torch.Tensor, target: torch.Tensor, valid_samples: torch.Tensor
    ) -> torch.Tensor:
        mask = valid_samples.to(estimate.dtype)
        return ((estimate - target).abs() * mask).sum() / mask.sum().clamp_min(1)

    def forward(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor,
    ) -> WaveformCodecLossBreakdown:
        if estimate.shape != target.shape or valid_samples.shape != target.shape:
            raise ValueError("Estimate, target and valid-sample mask must have identical shapes")
        waveform_l1 = self._masked_waveform_l1(estimate, target, valid_samples)
        magnitude_losses = []
        convergence_losses = []
        complex_losses = []
        for fft_size in self.fft_sizes:
            hop = fft_size // 4
            window = torch.hann_window(fft_size, device=target.device, dtype=target.dtype)
            predicted_complex = torch.stft(
                estimate, fft_size, hop_length=hop, win_length=fft_size,
                window=window, return_complex=True
            )
            reference_complex = torch.stft(
                target, fft_size, hop_length=hop, win_length=fft_size,
                window=window, return_complex=True
            )
            predicted = predicted_complex.abs()
            reference = reference_complex.abs()
            frame_lengths = torch.div(lengths, hop, rounding_mode="floor") + 1
            frame_mask = (
                torch.arange(reference.shape[-1], device=lengths.device)[None, :]
                < frame_lengths[:, None]
            )[:, None, :]
            mask = frame_mask.to(reference.dtype)
            denominator = mask.sum().clamp_min(1) * reference.shape[1]
            magnitude_losses.append(
                ((torch.log1p(predicted) - torch.log1p(reference)).abs() * mask).sum()
                / denominator
            )
            difference = (predicted - reference) * mask
            masked_reference = reference * mask
            per_example = torch.linalg.vector_norm(difference, dim=(1, 2)) / torch.linalg.vector_norm(
                masked_reference, dim=(1, 2)
            ).clamp_min(1e-8)
            convergence_losses.append(per_example.mean())
            predicted_components = torch.view_as_real(predicted_complex)
            reference_components = torch.view_as_real(reference_complex)
            component_mask = frame_mask[:, :, :, None].to(reference_components.dtype)
            complex_numerator = (
                (predicted_components - reference_components).abs() * component_mask
            ).sum(dim=(1, 2, 3))
            complex_denominator = (
                reference_components.abs() * component_mask
            ).sum(dim=(1, 2, 3)).clamp_min(1e-8)
            complex_losses.append((complex_numerator / complex_denominator).mean())
        magnitude = torch.stack(magnitude_losses).mean()
        convergence = torch.stack(convergence_losses).mean()
        complex_l1 = torch.stack(complex_losses).mean()
        total = (
            self.waveform_weight * waveform_l1
            + self.magnitude_weight * magnitude
            + self.spectral_weight * convergence
            + self.complex_weight * complex_l1
        )
        return WaveformCodecLossBreakdown(total, waveform_l1, magnitude, convergence, complex_l1)
