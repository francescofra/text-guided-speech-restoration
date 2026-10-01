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


class DepthwiseDilatedResidual1d(nn.Module):
    """Long-context residual block with linear cost in the dilation span."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ELU(),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=7,
                dilation=dilation,
                padding=3 * dilation,
                groups=channels,
            ),
            nn.ELU(),
            nn.Conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.net(inputs)


class WaveUNetInpaintingNetwork(nn.Module):
    """Mask-conditioned non-causal Wave-U-Net for offline speech PLC.

    Four 2x reductions preserve a 1 kHz bottleneck rate at 16 kHz. Encoder skips
    retain local phase and pitch detail, while inexpensive dilated bottleneck blocks
    provide utterance-scale context for long bursts.
    """

    def __init__(
        self,
        *,
        base_channels: int = 16,
        levels: int = 4,
        block_dilations: tuple[int, ...] = (1, 3, 9),
        context_dilations: tuple[int, ...] = (1, 3, 9, 27, 81, 243),
    ) -> None:
        super().__init__()
        self.levels = int(levels)
        self.hop_length = 2**self.levels
        self.input = nn.Conv1d(3, base_channels, kernel_size=7, padding=3)
        self.encoder_refine = nn.ModuleList()
        self.downsample = nn.ModuleList()
        channels = base_channels
        for _ in range(self.levels):
            self.encoder_refine.append(
                nn.Sequential(
                    *(DilatedResidualUnit1d(channels, value) for value in block_dilations)
                )
            )
            self.downsample.append(
                nn.Conv1d(channels, channels * 2, kernel_size=4, stride=2, padding=1)
            )
            channels *= 2
        self.context = nn.Sequential(
            *(DepthwiseDilatedResidual1d(channels, value) for value in context_dilations)
        )
        self.upsample = nn.ModuleList()
        self.decoder_fuse = nn.ModuleList()
        self.decoder_refine = nn.ModuleList()
        for _ in range(self.levels):
            out_channels = channels // 2
            self.upsample.append(
                nn.ConvTranspose1d(
                    channels, out_channels, kernel_size=4, stride=2, padding=1
                )
            )
            self.decoder_fuse.append(nn.Conv1d(out_channels * 2, out_channels, kernel_size=1))
            self.decoder_refine.append(
                nn.Sequential(
                    *(
                        DilatedResidualUnit1d(out_channels, value)
                        for value in block_dilations
                    )
                )
            )
            channels = out_channels
        self.output = nn.Sequential(
            nn.ELU(), nn.Conv1d(base_channels, 1, kernel_size=7, padding=3), nn.Tanh()
        )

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

        features = torch.stack(
            (
                degraded_waveform,
                time_observed.to(degraded_waveform.dtype),
                valid_samples.to(degraded_waveform.dtype),
            ),
            dim=1,
        )
        original_length = degraded_waveform.shape[-1]
        padding = (-original_length) % self.hop_length
        if padding:
            features = torch.nn.functional.pad(features, (0, padding))

        encoded = self.input(features)
        skips = []
        for refine, downsample in zip(
            self.encoder_refine, self.downsample, strict=True
        ):
            encoded = refine(encoded)
            skips.append(encoded)
            encoded = downsample(encoded)
        latent = self.context(encoded)
        decoded = latent
        for upsample, fuse, refine, skip in zip(
            self.upsample,
            self.decoder_fuse,
            self.decoder_refine,
            reversed(skips),
            strict=True,
        ):
            decoded = upsample(decoded)
            if decoded.shape[-1] != skip.shape[-1]:
                decoded = torch.nn.functional.pad(
                    decoded, (0, skip.shape[-1] - decoded.shape[-1])
                )
            decoded = refine(fuse(torch.cat((decoded, skip), dim=1)))
        predicted = self.output(decoded).squeeze(1)[:, :original_length]

        latent_lengths = None
        if lengths is not None:
            latent_lengths = torch.div(
                lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor"
            ).clamp_max(latent.shape[-1])
        observed_valid = time_observed & valid_samples
        restored = torch.where(observed_valid, degraded_waveform, predicted)
        restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
        return WaveformRestorationOutput(restored, predicted, latent, latent_lengths)
