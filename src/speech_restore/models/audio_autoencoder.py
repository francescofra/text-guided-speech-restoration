from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


class ResidualBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.net(inputs)


@dataclass
class RestorationOutput:
    restored_spectrogram_ri: torch.Tensor
    residual_spectrogram_ri: torch.Tensor
    latent: torch.Tensor


class AudioOnlyRestorer(nn.Module):
    """Continuous bottleneck baseline for complex-spectrogram restoration.

    Input/output spectrogram layout is [batch, frequency, frames, real_imag].
    No encoder-to-decoder skip connections are used: later post-hoc quantization
    must affect every path carrying restoration information.
    """

    def __init__(
        self,
        *,
        frequency_bins: int = 257,
        base_channels: int = 32,
        latent_dim: int = 64,
        temporal_layers: int = 4,
        temporal_heads: int = 4,
        temporal_ffn_dim: int = 256,
        temporal_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.frequency_bins = frequency_bins
        self.latent_dim = latent_dim
        self.frequency_seed = (frequency_bins + 3) // 4

        self.encoder = nn.Sequential(
            nn.Conv2d(3, base_channels, 5, stride=2, padding=2),
            ResidualBlock2d(base_channels),
            nn.Conv2d(base_channels, base_channels * 2, 5, stride=2, padding=2),
            ResidualBlock2d(base_channels * 2),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            ResidualBlock2d(base_channels * 4),
        )
        encoded_channels = base_channels * 4
        self.to_latent = nn.Linear(encoded_channels, latent_dim)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=temporal_heads,
            dim_feedforward=temporal_ffn_dim,
            dropout=temporal_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_model = nn.TransformerEncoder(
            temporal_layer,
            num_layers=temporal_layers,
            enable_nested_tensor=False,
        )
        self.temporal_norm = nn.LayerNorm(latent_dim)

        self.from_latent = nn.Linear(latent_dim, encoded_channels * self.frequency_seed)
        self.decoder = nn.Sequential(
            ResidualBlock2d(encoded_channels),
            nn.ConvTranspose2d(encoded_channels, base_channels * 2, 4, stride=2, padding=1),
            ResidualBlock2d(base_channels * 2),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),
            ResidualBlock2d(base_channels),
            nn.GroupNorm(min(8, base_channels), base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 2, 3, padding=1),
        )
        # Start as an exact copy-input baseline. The network must learn evidence
        # for a useful missing-region residual instead of injecting random noise.
        final_convolution = self.decoder[-1]
        nn.init.zeros_(final_convolution.weight)
        nn.init.zeros_(final_convolution.bias)

    @staticmethod
    def _positional_encoding(length: int, dimension: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
        scales = torch.exp(
            torch.arange(0, dimension, 2, device=device, dtype=torch.float32)
            * (-math.log(10_000.0) / dimension)
        )
        encoding = torch.zeros(length, dimension, device=device)
        encoding[:, 0::2] = torch.sin(positions * scales)
        encoding[:, 1::2] = torch.cos(positions * scales[: encoding[:, 1::2].shape[1]])
        return encoding

    def encode(
        self,
        degraded_ri: torch.Tensor,
        tf_observed: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if degraded_ri.ndim != 4 or degraded_ri.shape[-1] != 2:
            raise ValueError(f"Expected [B,F,L,2], received {tuple(degraded_ri.shape)}")
        if tf_observed.shape != degraded_ri.shape[:3]:
            raise ValueError("Time-frequency mask shape does not match spectrogram")
        channels_first = degraded_ri.permute(0, 3, 1, 2)
        model_input = torch.cat([channels_first, tf_observed[:, None].float()], dim=1)
        encoded = self.encoder(model_input)
        temporal = encoded.mean(dim=2).transpose(1, 2)
        latent = self.to_latent(temporal)
        latent = latent + self._positional_encoding(
            latent.shape[1], latent.shape[2], latent.device
        ).unsqueeze(0).to(latent.dtype)
        padding_mask = None
        if lengths is not None:
            input_frame_counts = lengths // 128 + 1
            encoded_frame_counts = (input_frame_counts + 3) // 4
            positions = torch.arange(latent.shape[1], device=latent.device)[None, :]
            padding_mask = positions >= encoded_frame_counts[:, None]
        return self.temporal_norm(self.temporal_model(latent, src_key_padding_mask=padding_mask))

    def decode(self, latent: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        batch, frames, _ = latent.shape
        expanded = self.from_latent(latent)
        expanded = expanded.view(batch, frames, -1, self.frequency_seed).permute(0, 2, 3, 1)
        residual = self.decoder(expanded)
        residual = F.interpolate(residual, size=output_size, mode="bilinear", align_corners=False)
        return residual.permute(0, 2, 3, 1)

    def forward(
        self,
        degraded_ri: torch.Tensor,
        tf_observed: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> RestorationOutput:
        latent = self.encode(degraded_ri, tf_observed, lengths)
        residual = self.decode(latent, degraded_ri.shape[1:3])
        # Observed coefficients are already evidence from the input. Hard
        # preservation prevents the network from trading faithful content for
        # an easier aggregate loss; restoration is restricted to missing TF bins.
        missing = (~tf_observed).unsqueeze(-1)
        masked_residual = residual * missing
        return RestorationOutput(
            restored_spectrogram_ri=degraded_ri + masked_residual,
            residual_spectrogram_ri=masked_residual,
            latent=latent,
        )
