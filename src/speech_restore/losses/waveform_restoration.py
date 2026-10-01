"""Objectives for waveform-domain temporal speech inpainting."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .waveform_codec import WaveformCodecLoss, WaveformCodecLossBreakdown


@dataclass
class WaveformRestorationLossBreakdown:
    total: torch.Tensor
    missing_waveform_l1: torch.Tensor
    observed_waveform_l1: torch.Tensor
    codec: WaveformCodecLossBreakdown


class WaveformRestorationLoss(nn.Module):
    def __init__(
        self,
        *,
        fft_sizes: tuple[int, ...] = (256, 512, 1024),
        missing_waveform_weight: float = 5.0,
        waveform_weight: float = 1.0,
        magnitude_weight: float = 1.0,
        spectral_weight: float = 1.0,
        complex_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.missing_waveform_weight = float(missing_waveform_weight)
        self.codec = WaveformCodecLoss(
            fft_sizes=fft_sizes,
            waveform_weight=waveform_weight,
            magnitude_weight=magnitude_weight,
            spectral_weight=spectral_weight,
            complex_weight=complex_weight,
        )

    @staticmethod
    def _masked_l1(
        estimate: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        weights = mask.to(estimate.dtype)
        return ((estimate - target).abs() * weights).sum() / weights.sum().clamp_min(1)

    def forward(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor,
    ) -> WaveformRestorationLossBreakdown:
        if not (estimate.shape == target.shape == time_observed.shape == valid_samples.shape):
            raise ValueError("Waveforms and masks must have identical shapes")
        missing = (~time_observed) & valid_samples
        observed = time_observed & valid_samples
        missing_l1 = self._masked_l1(estimate, target, missing)
        observed_l1 = self._masked_l1(estimate, target, observed)
        codec = self.codec(estimate, target, valid_samples, lengths)
        total = codec.total + self.missing_waveform_weight * missing_l1
        return WaveformRestorationLossBreakdown(total, missing_l1, observed_l1, codec)
