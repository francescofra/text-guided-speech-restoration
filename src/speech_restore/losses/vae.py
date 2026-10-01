from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from speech_restore.data.degradation import DEFAULT_PROTOCOL, DegradationProtocol

from .restoration import istft_from_ri, stft_ri


@dataclass
class VAELossBreakdown:
    total: torch.Tensor
    reconstruction: torch.Tensor
    complex_l1: torch.Tensor
    compressed_magnitude_l1: torch.Tensor
    spectral_convergence: torch.Tensor
    waveform_l1: torch.Tensor
    kl: torch.Tensor
    beta: float


class ContinuousVAELoss(nn.Module):
    def __init__(
        self,
        *,
        complex_weight: float = 1.0,
        magnitude_weight: float = 0.5,
        spectral_weight: float = 1.0,
        waveform_weight: float = 0.5,
        protocol: DegradationProtocol = DEFAULT_PROTOCOL,
    ) -> None:
        super().__init__()
        self.complex_weight = complex_weight
        self.magnitude_weight = magnitude_weight
        self.spectral_weight = spectral_weight
        self.waveform_weight = waveform_weight
        self.protocol = protocol

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        expanded = mask
        while expanded.ndim < values.ndim:
            expanded = expanded.unsqueeze(-1)
        expanded = expanded.expand_as(values)
        return (values * expanded).sum() / expanded.sum().clamp_min(1)

    def forward(
        self,
        predicted_ri: torch.Tensor,
        clean_waveform: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        latent_valid: torch.Tensor | None,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor,
        *,
        beta: float,
    ) -> VAELossBreakdown:
        target_ri = stft_ri(clean_waveform, lengths, self.protocol)
        frames = target_ri.shape[2]
        frame_valid = torch.arange(frames, device=lengths.device)[None, :] <= (
            lengths[:, None] // self.protocol.hop_length
        )
        valid_tf = frame_valid[:, None, :].expand(target_ri.shape[:3])
        complex_l1 = self._masked_mean((predicted_ri - target_ri).abs(), valid_tf)

        predicted_complex = torch.view_as_complex(predicted_ri.contiguous())
        target_complex = torch.view_as_complex(target_ri.contiguous())
        compressed_magnitude_l1 = self._masked_mean(
            (
                torch.log1p(10.0 * predicted_complex.abs())
                - torch.log1p(10.0 * target_complex.abs())
            ).abs(),
            valid_tf,
        )
        valid_components = valid_tf.unsqueeze(-1).expand_as(predicted_ri)
        spectral_convergence = torch.linalg.vector_norm(
            (predicted_ri - target_ri) * valid_components
        ) / torch.linalg.vector_norm(target_ri * valid_components).clamp_min(1e-8)
        predicted_waveform = istft_from_ri(predicted_ri, lengths, self.protocol)
        waveform_l1 = self._masked_mean((predicted_waveform - clean_waveform).abs(), valid_samples)
        reconstruction = (
            self.complex_weight * complex_l1
            + self.magnitude_weight * compressed_magnitude_l1
            + self.spectral_weight * spectral_convergence
            + self.waveform_weight * waveform_l1
        )

        kl_values = 0.5 * (mu.square() + logvar.exp() - 1.0 - logvar)
        if latent_valid is None:
            kl = kl_values.mean()
        else:
            kl = self._masked_mean(kl_values, latent_valid)
        total = reconstruction + float(beta) * kl
        return VAELossBreakdown(
            total,
            reconstruction,
            complex_l1,
            compressed_magnitude_l1,
            spectral_convergence,
            waveform_l1,
            kl,
            float(beta),
        )
