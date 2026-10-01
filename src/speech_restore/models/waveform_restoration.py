"""Waveform-domain audio-only baseline for temporal speech inpainting."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .waveform_autoencoder import DilatedResidualUnit1d, WaveformAutoencoder


@dataclass
class WaveformRestorationOutput:
    restored_waveform: torch.Tensor
    predicted_waveform: torch.Tensor
    latent: torch.Tensor
    latent_lengths: torch.Tensor | None


class WaveformInpaintingNetwork(nn.Module):
    """Non-causal waveform inpainter with an explicit observation mask."""

    def __init__(
        self,
        *,
        base_channels: int = 16,
        latent_dim: int = 128,
        strides: tuple[int, ...] = (2, 4, 5, 8),
        context_dilations: tuple[int, ...] = (1, 3, 9, 27),
    ) -> None:
        super().__init__()
        self.backbone = WaveformAutoencoder(
            base_channels=base_channels, latent_dim=latent_dim, strides=strides
        )
        self.backbone.input = nn.Conv1d(3, base_channels, 7, padding=3)
        self.context = nn.Sequential(
            *(DilatedResidualUnit1d(latent_dim, dilation) for dilation in context_dilations)
        )

    @property
    def hop_length(self) -> int:
        return self.backbone.hop_length

    def forward(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> WaveformRestorationOutput:
        if degraded_waveform.ndim != 2:
            raise ValueError("degraded_waveform must have shape [B,T]")
        if time_observed.shape != degraded_waveform.shape:
            raise ValueError("time_observed must match degraded_waveform")
        if valid_samples.shape != degraded_waveform.shape:
            raise ValueError("valid_samples must match degraded_waveform")
        if time_observed.dtype != torch.bool or valid_samples.dtype != torch.bool:
            raise ValueError("time_observed and valid_samples must be boolean")
        model_input = torch.stack(
            (
                degraded_waveform,
                time_observed.to(degraded_waveform.dtype),
                valid_samples.to(degraded_waveform.dtype),
            ),
            dim=1,
        )
        padding = (-degraded_waveform.shape[-1]) % self.hop_length + self.hop_length
        padded = torch.nn.functional.pad(model_input, (0, padding))
        latent = self.backbone.to_latent(self.backbone.encoder_blocks(self.backbone.input(padded)))
        latent = self.context(latent)
        latent_lengths = None
        if lengths is not None:
            latent_lengths = torch.div(
                lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor"
            ).clamp_max(latent.shape[-1])
        predicted = self.backbone.decode(latent, degraded_waveform.shape[-1])
        observed_valid = time_observed & valid_samples
        restored = torch.where(observed_valid, degraded_waveform, predicted)
        restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
        return WaveformRestorationOutput(restored, predicted, latent, latent_lengths)
