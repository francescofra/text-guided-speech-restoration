from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


class Snake1d(nn.Module):
    """Trainable periodic activation used by modern neural audio codecs."""

    def __init__(self, channels: int, *, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1, channels, 1), float(alpha)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.abs().clamp_min(1e-4)
        return inputs + torch.sin(alpha * inputs).square() / alpha


class DilatedResidualUnit1d(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        padding = 3 * int(dilation)
        self.net = nn.Sequential(
            Snake1d(channels),
            nn.Conv1d(channels, channels, 7, dilation=dilation, padding=padding),
            Snake1d(channels),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.net(inputs)


class WaveformEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, stride: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            DilatedResidualUnit1d(in_channels, 1),
            DilatedResidualUnit1d(in_channels, 3),
            DilatedResidualUnit1d(in_channels, 9),
            Snake1d(in_channels),
            nn.Conv1d(
                in_channels,
                in_channels * 2,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class WaveformDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, stride: int) -> None:
        super().__init__()
        out_channels = in_channels // 2
        self.upsample = nn.Sequential(
            Snake1d(in_channels),
            nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )
        self.residual = nn.Sequential(
            DilatedResidualUnit1d(out_channels, 1),
            DilatedResidualUnit1d(out_channels, 3),
            DilatedResidualUnit1d(out_channels, 9),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.residual(self.upsample(inputs))


@dataclass
class WaveformAutoencoderOutput:
    waveform: torch.Tensor
    latent: torch.Tensor
    latent_lengths: torch.Tensor | None


class WaveformAutoencoder(nn.Module):
    """A compact 16 kHz waveform autoencoder inspired by DAC's backbone.

    This is an original, dependency-free implementation for ProjectDL. It uses
    periodic activations, dilated residual units and a 320x temporal bottleneck
    (50 latent frames/s at 16 kHz). No external weights are used.
    """

    def __init__(
        self,
        *,
        base_channels: int = 16,
        latent_dim: int = 128,
        strides: tuple[int, ...] = (2, 4, 5, 8),
    ) -> None:
        super().__init__()
        self.strides = tuple(int(value) for value in strides)
        self.hop_length = math.prod(self.strides)
        self.latent_dim = int(latent_dim)
        self.input = nn.Conv1d(1, base_channels, 7, padding=3)
        channels = base_channels
        encoder = []
        for stride in self.strides:
            encoder.append(WaveformEncoderBlock(channels, stride))
            channels *= 2
        self.encoder_blocks = nn.Sequential(*encoder)
        self.to_latent = nn.Sequential(Snake1d(channels), nn.Conv1d(channels, latent_dim, 3, padding=1))
        self.from_latent = nn.Conv1d(latent_dim, channels, 3, padding=1)
        decoder = []
        for stride in reversed(self.strides):
            decoder.append(WaveformDecoderBlock(channels, stride))
            channels //= 2
        self.decoder_blocks = nn.Sequential(*decoder)
        self.output = nn.Sequential(Snake1d(channels), nn.Conv1d(channels, 1, 7, padding=3), nn.Tanh())

    def encode(
        self, waveform: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform [B,T], received {tuple(waveform.shape)}")
        # The odd stride in the 16 kHz factorization can make the mirrored
        # transposed convolutions a few samples shorter. One extra hop gives
        # the decoder deterministic surplus that is cropped after synthesis.
        padding = (-waveform.shape[-1]) % self.hop_length + self.hop_length
        padded = F.pad(waveform, (0, padding))
        latent = self.to_latent(self.encoder_blocks(self.input(padded.unsqueeze(1))))
        latent_lengths = None
        if lengths is not None:
            latent_lengths = torch.div(
                lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor"
            ).clamp_max(latent.shape[-1])
        return latent, latent_lengths

    def decode(self, latent: torch.Tensor, output_length: int) -> torch.Tensor:
        waveform = self.output(self.decoder_blocks(self.from_latent(latent))).squeeze(1)
        if waveform.shape[-1] < output_length:
            waveform = F.pad(waveform, (0, output_length - waveform.shape[-1]))
        return waveform[:, :output_length]

    def forward(
        self, waveform: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> WaveformAutoencoderOutput:
        latent, latent_lengths = self.encode(waveform, lengths)
        reconstructed = self.decode(latent, waveform.shape[-1])
        return WaveformAutoencoderOutput(reconstructed, latent, latent_lengths)
