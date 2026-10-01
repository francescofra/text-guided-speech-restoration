from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .waveform_autoencoder import WaveformAutoencoder


@dataclass
class WaveformVQVAEOutput:
    waveform: torch.Tensor
    encoded: torch.Tensor
    quantized: torch.Tensor
    code_indices: torch.Tensor
    latent_lengths: torch.Tensor | None
    codebook_loss: torch.Tensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    active_codes: torch.Tensor


class NormalizedFactorizedVectorQuantizer(nn.Module):
    """Single-codebook VQ with low-dimensional, unit-normalized lookup.

    Encoder and decoder keep their full latent width. Nearest-neighbour search is
    performed after a learned projection to a smaller code dimension, following
    the factorized-code and L2-normalized-codebook principles used by strong
    waveform codecs. This implementation is original and dependency-free.
    """

    def __init__(
        self,
        latent_dim: int,
        codebook_size: int = 1024,
        code_dim: int = 8,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.codebook_size = int(codebook_size)
        self.code_dim = int(code_dim)
        self.commitment_weight = float(commitment_weight)
        self.project_in = nn.Conv1d(self.latent_dim, self.code_dim, 1)
        self.project_out = nn.Conv1d(self.code_dim, self.latent_dim, 1)
        self.codebook = nn.Embedding(self.codebook_size, self.code_dim)
        nn.init.normal_(self.codebook.weight, std=self.code_dim**-0.5)

    @torch.no_grad()
    def initialize_from_data(
        self, latent: torch.Tensor, latent_lengths: torch.Tensor | None = None
    ) -> None:
        projected = F.normalize(self.project_in(latent).transpose(1, 2), dim=-1)
        if latent_lengths is None:
            vectors = projected.reshape(-1, self.code_dim)
        else:
            valid = torch.arange(projected.shape[1], device=latent.device)[None, :]
            valid = valid < latent_lengths[:, None]
            vectors = projected[valid]
        if vectors.shape[0] == 0:
            raise ValueError("Cannot initialize a codebook from zero valid vectors")
        generator = torch.Generator(device=latent.device).manual_seed(20260829)
        chosen = torch.randint(
            vectors.shape[0],
            (self.codebook_size,),
            generator=generator,
            device=latent.device,
        )
        self.codebook.weight.copy_(vectors[chosen])

    def forward(
        self,
        latent: torch.Tensor,
        latent_lengths: torch.Tensor | None = None,
        *,
        quantization_mix: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if latent.ndim != 3 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"Expected [B,{self.latent_dim},T], received {tuple(latent.shape)}")
        if not 0.0 <= quantization_mix <= 1.0:
            raise ValueError("quantization_mix must be between 0 and 1")
        projected = F.normalize(self.project_in(latent).transpose(1, 2), dim=-1)
        codes = F.normalize(self.codebook.weight, dim=-1)
        similarities = projected.reshape(-1, self.code_dim) @ codes.t()
        indices = similarities.argmax(dim=-1).view(projected.shape[:-1])
        quantized_raw = F.embedding(indices, codes)
        if latent_lengths is None:
            valid = torch.ones_like(indices, dtype=torch.bool)
        else:
            valid = torch.arange(indices.shape[1], device=latent.device)[None, :]
            valid = valid < latent_lengths[:, None]
        expanded = valid.unsqueeze(-1).expand_as(projected)
        denominator = expanded.sum().clamp_min(1)
        codebook_loss = ((quantized_raw - projected.detach()).square() * expanded).sum()
        codebook_loss = codebook_loss / denominator
        commitment_loss = ((projected - quantized_raw.detach()).square() * expanded).sum()
        commitment_loss = commitment_loss / denominator
        straight_through = projected + (quantized_raw - projected).detach()
        mixed = torch.lerp(projected, straight_through, quantization_mix)
        quantized = self.project_out(mixed.transpose(1, 2))
        counts = torch.bincount(indices[valid], minlength=self.codebook_size).float()
        probabilities = counts / counts.sum().clamp_min(1)
        perplexity = torch.exp(-(probabilities * probabilities.clamp_min(1e-10).log()).sum())
        active_codes = (counts > 0).sum()
        return quantized, indices, codebook_loss, commitment_loss, perplexity, active_codes

    @property
    def bitrate_per_second(self) -> float:
        raise AttributeError("Bitrate also requires the encoder frame rate")


class WaveformVQVAE(nn.Module):
    """Waveform autoencoder plus a single normalized, factorized codebook."""

    def __init__(
        self,
        *,
        base_channels: int = 16,
        latent_dim: int = 128,
        strides: tuple[int, ...] = (2, 4, 5, 8),
        codebook_size: int = 1024,
        code_dim: int = 8,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.autoencoder = WaveformAutoencoder(
            base_channels=base_channels, latent_dim=latent_dim, strides=strides
        )
        self.quantizer = NormalizedFactorizedVectorQuantizer(
            latent_dim, codebook_size, code_dim, commitment_weight
        )
        self.commitment_weight = float(commitment_weight)

    @property
    def hop_length(self) -> int:
        return self.autoencoder.hop_length

    def forward(
        self,
        waveform: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        quantization_mix: float = 1.0,
    ) -> WaveformVQVAEOutput:
        encoded, latent_lengths = self.autoencoder.encode(waveform, lengths)
        quantized, indices, codebook_loss, commitment_loss, perplexity, active_codes = (
            self.quantizer(encoded, latent_lengths, quantization_mix=quantization_mix)
        )
        reconstruction = self.autoencoder.decode(quantized, waveform.shape[-1])
        return WaveformVQVAEOutput(
            reconstruction,
            encoded,
            quantized,
            indices,
            latent_lengths,
            codebook_loss,
            commitment_loss,
            perplexity,
            active_codes,
        )


@dataclass
class ResidualWaveformVQVAEOutput:
    waveform: torch.Tensor
    encoded: torch.Tensor
    quantized: torch.Tensor
    code_indices: torch.Tensor
    latent_lengths: torch.Tensor | None
    codebook_loss: torch.Tensor
    commitment_loss: torch.Tensor
    perplexities: torch.Tensor
    active_codes: torch.Tensor
    num_quantizers: int


class ResidualWaveformVQVAE(nn.Module):
    """Waveform autoencoder with an ordered stack of residual quantizers."""

    def __init__(
        self,
        *,
        base_channels: int = 16,
        latent_dim: int = 128,
        strides: tuple[int, ...] = (2, 4, 5, 8),
        num_quantizers: int = 4,
        codebook_size: int = 1024,
        code_dim: int = 32,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        if num_quantizers < 1:
            raise ValueError("num_quantizers must be positive")
        self.autoencoder = WaveformAutoencoder(
            base_channels=base_channels, latent_dim=latent_dim, strides=strides
        )
        self.quantizers = nn.ModuleList(
            NormalizedFactorizedVectorQuantizer(
                latent_dim, codebook_size, code_dim, commitment_weight
            )
            for _ in range(num_quantizers)
        )
        self.num_codebooks = int(num_quantizers)
        self.codebook_size = int(codebook_size)
        self.commitment_weight = float(commitment_weight)

    @property
    def hop_length(self) -> int:
        return self.autoencoder.hop_length

    @torch.no_grad()
    def initialize_codebooks(
        self, latent: torch.Tensor, latent_lengths: torch.Tensor | None = None
    ) -> None:
        residual = latent
        for quantizer in self.quantizers:
            quantizer.initialize_from_data(residual, latent_lengths)
            contribution, *_ = quantizer(residual, latent_lengths, quantization_mix=1.0)
            residual = residual - contribution

    def forward(
        self,
        waveform: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        num_quantizers: int | None = None,
        quantization_mix: float = 1.0,
    ) -> ResidualWaveformVQVAEOutput:
        active_quantizers = self.num_codebooks if num_quantizers is None else int(num_quantizers)
        if not 1 <= active_quantizers <= self.num_codebooks:
            raise ValueError(f"num_quantizers must be in [1,{self.num_codebooks}]")
        encoded, latent_lengths = self.autoencoder.encode(waveform, lengths)
        residual = encoded
        quantized = torch.zeros_like(encoded)
        indices = []
        codebook_losses = []
        commitment_losses = []
        perplexities = []
        active_codes = []
        for quantizer in self.quantizers[:active_quantizers]:
            contribution, index, codebook, commitment, perplexity, active = quantizer(
                residual, latent_lengths, quantization_mix=quantization_mix
            )
            quantized = quantized + contribution
            residual = residual - contribution.detach()
            indices.append(index)
            codebook_losses.append(codebook)
            commitment_losses.append(commitment)
            perplexities.append(perplexity)
            active_codes.append(active)
        reconstruction = self.autoencoder.decode(quantized, waveform.shape[-1])
        return ResidualWaveformVQVAEOutput(
            reconstruction,
            encoded,
            quantized,
            torch.stack(indices, dim=1),
            latent_lengths,
            torch.stack(codebook_losses).sum(),
            torch.stack(commitment_losses).sum(),
            torch.stack(perplexities),
            torch.stack(active_codes),
            active_quantizers,
        )
