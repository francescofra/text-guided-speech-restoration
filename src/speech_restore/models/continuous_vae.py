from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .audio_autoencoder import ResidualBlock2d


@dataclass
class VAEOutput:
    reconstructed_spectrogram_ri: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    latent: torch.Tensor
    latent_valid: torch.Tensor | None


class ContinuousSpeechVAE(nn.Module):
    """Continuous sequence VAE for clean complex speech spectrograms.

    No encoder-decoder skip connections are used, so reconstruction and later
    post-hoc quantization genuinely depend on the continuous latent sequence.
    """

    def __init__(
        self,
        *,
        frequency_bins: int = 257,
        base_channels: int = 32,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        self.frequency_bins = frequency_bins
        self.latent_dim = latent_dim
        self.frequency_seed = (frequency_bins + 3) // 4
        encoded_channels = base_channels * 4
        flattened_features = encoded_channels * self.frequency_seed

        self.encoder = nn.Sequential(
            nn.Conv2d(2, base_channels, 5, stride=2, padding=2),
            ResidualBlock2d(base_channels),
            nn.Conv2d(base_channels, base_channels * 2, 5, stride=2, padding=2),
            ResidualBlock2d(base_channels * 2),
            nn.Conv2d(base_channels * 2, encoded_channels, 3, padding=1),
            ResidualBlock2d(encoded_channels),
        )
        self.to_mu = nn.Linear(flattened_features, latent_dim)
        self.to_logvar = nn.Linear(flattened_features, latent_dim)
        # Begin with a narrow posterior (std ~= 0.135) so stochastic training
        # does not initially present the decoder with unit Gaussian noise.
        nn.init.zeros_(self.to_logvar.weight)
        nn.init.constant_(self.to_logvar.bias, -4.0)
        self.from_latent = nn.Linear(latent_dim, flattened_features)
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

    def encode(
        self, spectrogram_ri: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if spectrogram_ri.ndim != 4 or spectrogram_ri.shape[-1] != 2:
            raise ValueError(f"Expected [B,F,T,2], received {tuple(spectrogram_ri.shape)}")
        encoded = self.encoder(spectrogram_ri.permute(0, 3, 1, 2))
        batch, channels, frequencies, frames = encoded.shape
        sequence = encoded.permute(0, 3, 1, 2).reshape(batch, frames, channels * frequencies)
        latent_valid = None
        if lengths is not None:
            input_frame_counts = lengths // 128 + 1
            latent_frame_counts = (input_frame_counts + 3) // 4
            positions = torch.arange(frames, device=lengths.device)[None, :]
            latent_valid = positions < latent_frame_counts[:, None]
        return self.to_mu(sequence), self.to_logvar(sequence).clamp(-12.0, 8.0), latent_valid

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, latent: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        batch, frames, _ = latent.shape
        expanded = self.from_latent(latent).view(batch, frames, -1, self.frequency_seed)
        expanded = expanded.permute(0, 2, 3, 1)
        reconstruction = self.decoder(expanded)
        target_frequency, target_frames = output_size
        pad_frequency = max(0, target_frequency - reconstruction.shape[2])
        pad_frames = max(0, target_frames - reconstruction.shape[3])
        if pad_frequency or pad_frames:
            reconstruction = F.pad(reconstruction, (0, pad_frames, 0, pad_frequency))
        # Never interpolate real/imaginary STFT coefficients: mixing adjacent
        # complex values corrupts phase. Strided-convolution surplus is cropped.
        reconstruction = reconstruction[:, :, :target_frequency, :target_frames]
        return reconstruction.permute(0, 2, 3, 1)

    def forward(
        self,
        spectrogram_ri: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        sample: bool = True,
    ) -> VAEOutput:
        mu, logvar, latent_valid = self.encode(spectrogram_ri, lengths)
        latent = self.reparameterize(mu, logvar) if sample else mu
        reconstruction = self.decode(latent, spectrogram_ri.shape[1:3])
        return VAEOutput(reconstruction, mu, logvar, latent, latent_valid)
