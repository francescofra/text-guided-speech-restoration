from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from speech_restore.models.vq_vae import VQVAEOutput

from .vae import ContinuousVAELoss, VAELossBreakdown


@dataclass
class VQVAELossBreakdown:
    total: torch.Tensor
    reconstruction: torch.Tensor
    codebook: torch.Tensor
    commitment: torch.Tensor
    reconstruction_details: VAELossBreakdown


class VQVAELoss(nn.Module):
    def __init__(self, *, commitment_weight: float = 0.25) -> None:
        super().__init__()
        self.commitment_weight = float(commitment_weight)
        self.reconstruction = ContinuousVAELoss()

    def forward(
        self,
        output: VQVAEOutput,
        clean_waveform: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor,
    ) -> VQVAELossBreakdown:
        zeros = torch.zeros_like(output.encoded)
        reconstruction = self.reconstruction(
            output.reconstructed_spectrogram_ri,
            clean_waveform,
            output.encoded,
            zeros,
            output.latent_valid,
            valid_samples,
            lengths,
            beta=0.0,
        )
        total = (
            reconstruction.reconstruction
            + output.codebook_loss
            + self.commitment_weight * output.commitment_loss
        )
        return VQVAELossBreakdown(
            total,
            reconstruction.reconstruction,
            output.codebook_loss,
            output.commitment_loss,
            reconstruction,
        )
