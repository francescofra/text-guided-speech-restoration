from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .continuous_vae import ContinuousSpeechVAE


@dataclass
class VQVAEOutput:
    reconstructed_spectrogram_ri: torch.Tensor
    encoded: torch.Tensor
    quantized: torch.Tensor
    code_indices: torch.Tensor
    latent_valid: torch.Tensor | None
    codebook_loss: torch.Tensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    active_codes: torch.Tensor


class EuclideanVectorQuantizer(nn.Module):
    """Nearest-neighbour VQ with the standard straight-through estimator."""

    def __init__(self, codebook_size: int, embedding_dim: int, commitment_weight: float = 0.25):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.embedding_dim = int(embedding_dim)
        self.commitment_weight = float(commitment_weight)
        self.embedding = nn.Embedding(self.codebook_size, self.embedding_dim)
        nn.init.uniform_(
            self.embedding.weight,
            -1.0 / self.codebook_size,
            1.0 / self.codebook_size,
        )

    @torch.no_grad()
    def initialize_from_data(self, encoded: torch.Tensor, valid: torch.Tensor | None = None) -> None:
        """Seed embeddings from encoder vectors to avoid an artificial one-code collapse at step zero."""
        vectors = encoded.reshape(-1, self.embedding_dim)
        if valid is not None:
            vectors = vectors[valid.reshape(-1).bool()]
        if vectors.shape[0] == 0:
            raise ValueError("Cannot initialize a codebook from zero valid vectors")
        generator = torch.Generator(device=vectors.device).manual_seed(20260829)
        if vectors.shape[0] >= self.codebook_size:
            chosen = torch.randperm(vectors.shape[0], generator=generator, device=vectors.device)[
                : self.codebook_size
            ]
            seeds = vectors[chosen]
        else:
            chosen = torch.randint(
                vectors.shape[0],
                (self.codebook_size,),
                generator=generator,
                device=vectors.device,
            )
            seeds = vectors[chosen]
        self.embedding.weight.copy_(seeds)

    def forward(
        self, encoded: torch.Tensor, valid: torch.Tensor | None = None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if encoded.ndim != 3 or encoded.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected [B,T,{self.embedding_dim}], received {tuple(encoded.shape)}"
            )
        flat = encoded.reshape(-1, self.embedding_dim)
        distances = (
            flat.square().sum(dim=1, keepdim=True)
            + self.embedding.weight.square().sum(dim=1)[None, :]
            - 2.0 * flat @ self.embedding.weight.t()
        )
        indices = distances.argmin(dim=1).view(encoded.shape[:-1])
        quantized_raw = self.embedding(indices)

        mask = torch.ones_like(indices, dtype=torch.bool) if valid is None else valid.bool()
        expanded = mask.unsqueeze(-1).expand_as(encoded)
        denominator = expanded.sum().clamp_min(1)
        codebook_loss = ((quantized_raw - encoded.detach()).square() * expanded).sum() / denominator
        commitment_loss = ((encoded - quantized_raw.detach()).square() * expanded).sum() / denominator
        quantized = encoded + (quantized_raw - encoded).detach()

        valid_indices = indices[mask]
        counts = torch.bincount(valid_indices, minlength=self.codebook_size).float()
        probabilities = counts / counts.sum().clamp_min(1.0)
        perplexity = torch.exp(-(probabilities * torch.log(probabilities.clamp_min(1e-10))).sum())
        active_codes = (counts > 0).sum()
        vq_loss = codebook_loss + self.commitment_weight * commitment_loss
        return quantized, indices, codebook_loss, commitment_loss, vq_loss, perplexity, active_codes


class EMAEuclideanVectorQuantizer(EuclideanVectorQuantizer):
    """Euclidean VQ with EMA codebook updates and deterministic dead-code revival."""

    def __init__(
        self,
        codebook_size: int,
        embedding_dim: int,
        commitment_weight: float = 0.25,
        *,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        dead_code_threshold: float = 1.0,
        dead_code_check_interval: int = 100,
    ) -> None:
        super().__init__(codebook_size, embedding_dim, commitment_weight)
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self.dead_code_threshold = float(dead_code_threshold)
        self.dead_code_check_interval = int(dead_code_check_interval)
        self.embedding.weight.requires_grad_(False)
        self.register_buffer("ema_cluster_size", torch.ones(codebook_size))
        self.register_buffer("ema_embedding_sum", self.embedding.weight.detach().clone())
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def initialize_from_data(self, encoded: torch.Tensor, valid: torch.Tensor | None = None) -> None:
        super().initialize_from_data(encoded, valid)
        self.ema_cluster_size.fill_(1.0)
        self.ema_embedding_sum.copy_(self.embedding.weight)
        self.ema_updates.zero_()

    @torch.no_grad()
    def _ema_update(self, vectors: torch.Tensor, indices: torch.Tensor) -> None:
        vectors = vectors.float()
        counts = torch.bincount(indices, minlength=self.codebook_size).float()
        sums = torch.zeros_like(self.ema_embedding_sum)
        sums.index_add_(0, indices, vectors)
        self.ema_cluster_size.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
        self.ema_embedding_sum.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)
        self.ema_updates.add_(1)

        total = self.ema_cluster_size.sum()
        smoothed = (
            (self.ema_cluster_size + self.epsilon)
            / (total + self.codebook_size * self.epsilon)
            * total
        )
        updated = self.ema_embedding_sum / smoothed.unsqueeze(1).clamp_min(self.epsilon)
        self.embedding.weight.copy_(updated)

        if int(self.ema_updates) % self.dead_code_check_interval == 0:
            dead = self.ema_cluster_size < self.dead_code_threshold
            if dead.any() and vectors.shape[0] > 0:
                generator = torch.Generator(device=vectors.device).manual_seed(
                    20260829 + int(self.ema_updates)
                )
                chosen = torch.randint(
                    vectors.shape[0],
                    (int(dead.sum()),),
                    generator=generator,
                    device=vectors.device,
                )
                replacements = vectors[chosen]
                self.embedding.weight[dead] = replacements
                self.ema_embedding_sum[dead] = replacements
                self.ema_cluster_size[dead] = 1.0

    def forward(
        self, encoded: torch.Tensor, valid: torch.Tensor | None = None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if encoded.ndim != 3 or encoded.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected [B,T,{self.embedding_dim}], received {tuple(encoded.shape)}"
            )
        flat = encoded.reshape(-1, self.embedding_dim)
        distances = (
            flat.square().sum(dim=1, keepdim=True)
            + self.embedding.weight.square().sum(dim=1)[None, :]
            - 2.0 * flat @ self.embedding.weight.t()
        )
        indices = distances.argmin(dim=1).view(encoded.shape[:-1])
        mask = torch.ones_like(indices, dtype=torch.bool) if valid is None else valid.bool()
        quantized_raw = self.embedding(indices)
        if self.training:
            self._ema_update(flat[mask.reshape(-1)], indices[mask])
        expanded = mask.unsqueeze(-1).expand_as(encoded)
        denominator = expanded.sum().clamp_min(1)
        commitment_loss = ((encoded - quantized_raw.detach()).square() * expanded).sum() / denominator
        quantized = encoded + (quantized_raw - encoded).detach()
        valid_indices = indices[mask]
        counts = torch.bincount(valid_indices, minlength=self.codebook_size).float()
        probabilities = counts / counts.sum().clamp_min(1.0)
        perplexity = torch.exp(-(probabilities * torch.log(probabilities.clamp_min(1e-10))).sum())
        active_codes = (counts > 0).sum()
        zero = encoded.new_zeros(())
        vq_loss = self.commitment_weight * commitment_loss
        return quantized, indices, zero, commitment_loss, vq_loss, perplexity, active_codes


class StandardSpeechVQVAE(nn.Module):
    """End-to-end Euclidean VQ-VAE with the same encoder/decoder capacity as the continuous VAE."""

    def __init__(
        self,
        *,
        frequency_bins: int = 257,
        base_channels: int = 32,
        latent_dim: int = 64,
        codebook_size: int = 512,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        template = ContinuousSpeechVAE(
            frequency_bins=frequency_bins,
            base_channels=base_channels,
            latent_dim=latent_dim,
        )
        self.frequency_bins = frequency_bins
        self.latent_dim = latent_dim
        self.encoder = template.encoder
        self.to_latent = template.to_mu
        self.from_latent = template.from_latent
        self.decoder = template.decoder
        self.frequency_seed = template.frequency_seed
        self.quantizer = EuclideanVectorQuantizer(
            codebook_size,
            latent_dim,
            commitment_weight,
        )

    def encode(
        self, spectrogram_ri: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if spectrogram_ri.ndim != 4 or spectrogram_ri.shape[-1] != 2:
            raise ValueError(f"Expected [B,F,T,2], received {tuple(spectrogram_ri.shape)}")
        encoded = self.encoder(spectrogram_ri.permute(0, 3, 1, 2))
        batch, channels, frequencies, frames = encoded.shape
        sequence = encoded.permute(0, 3, 1, 2).reshape(batch, frames, channels * frequencies)
        latent_valid = None
        if lengths is not None:
            input_frames = lengths // 128 + 1
            latent_frames = (input_frames + 3) // 4
            latent_valid = torch.arange(frames, device=lengths.device)[None, :] < latent_frames[:, None]
        return self.to_latent(sequence), latent_valid

    def decode(self, latent: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        batch, frames, _ = latent.shape
        expanded = self.from_latent(latent).view(batch, frames, -1, self.frequency_seed)
        expanded = expanded.permute(0, 2, 3, 1)
        reconstruction = self.decoder(expanded)
        target_frequency, target_frames = output_size
        pad_frequency = max(0, target_frequency - reconstruction.shape[2])
        pad_frames = max(0, target_frames - reconstruction.shape[3])
        if pad_frequency or pad_frames:
            reconstruction = torch.nn.functional.pad(
                reconstruction, (0, pad_frames, 0, pad_frequency)
            )
        return reconstruction[:, :, :target_frequency, :target_frames].permute(0, 2, 3, 1)

    def forward(
        self, spectrogram_ri: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> VQVAEOutput:
        encoded, latent_valid = self.encode(spectrogram_ri, lengths)
        (
            quantized,
            indices,
            codebook_loss,
            commitment_loss,
            _,
            perplexity,
            active_codes,
        ) = self.quantizer(encoded, latent_valid)
        reconstruction = self.decode(quantized, spectrogram_ri.shape[1:3])
        return VQVAEOutput(
            reconstruction,
            encoded,
            quantized,
            indices,
            latent_valid,
            codebook_loss,
            commitment_loss,
            perplexity,
            active_codes,
        )


class EMASpeechVQVAE(StandardSpeechVQVAE):
    """Standard VQ-VAE architecture with the common EMA codebook update variant."""

    def __init__(
        self,
        *,
        frequency_bins: int = 257,
        base_channels: int = 32,
        latent_dim: int = 64,
        codebook_size: int = 512,
        commitment_weight: float = 0.25,
        decay: float = 0.99,
        dead_code_threshold: float = 1.0,
        dead_code_check_interval: int = 100,
    ) -> None:
        super().__init__(
            frequency_bins=frequency_bins,
            base_channels=base_channels,
            latent_dim=latent_dim,
            codebook_size=codebook_size,
            commitment_weight=commitment_weight,
        )
        self.quantizer = EMAEuclideanVectorQuantizer(
            codebook_size,
            latent_dim,
            commitment_weight,
            decay=decay,
            dead_code_threshold=dead_code_threshold,
            dead_code_check_interval=dead_code_check_interval,
        )
