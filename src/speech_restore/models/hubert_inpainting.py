"""Frozen-HuBERT feasibility model for informed waveform inpainting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn


class HubertLikeEncoder(Protocol):
    config: object

    def parameters(self): ...

    def eval(self): ...

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor): ...

    def __call__(self, *args, **kwargs): ...


@dataclass
class HubertInpaintingOutput:
    restored_waveform: torch.Tensor
    predicted_waveform: torch.Tensor
    acoustic_features: torch.Tensor
    feature_lengths: torch.Tensor


class VocoderResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for dilation in dilations:
            padding = dilation * (kernel_size - 1) // 2
            self.layers.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        padding=padding,
                        dilation=dilation,
                    ),
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        padding=(kernel_size - 1) // 2,
                    ),
                )
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        result = inputs
        for layer in self.layers:
            result = result + layer(result)
        return result


class CompactHubertVocoder(nn.Module):
    """Small HiFi-GAN-style generator from 50 Hz features to 16 kHz waveform."""

    def __init__(
        self,
        *,
        feature_dim: int = 256,
        initial_channels: int = 256,
        upsample_rates: tuple[int, ...] = (5, 4, 4, 4),
        resblock_kernels: tuple[int, ...] = (3, 7, 11),
        resblock_dilations: tuple[int, ...] = (1, 3, 5),
    ) -> None:
        super().__init__()
        if torch.tensor(upsample_rates).prod().item() != 320:
            raise ValueError("HuBERT at 50 Hz requires a total 320x upsampling at 16 kHz")
        self.input = nn.Conv1d(feature_dim, initial_channels, 7, padding=3)
        self.upsample = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        channels = initial_channels
        for rate in upsample_rates:
            next_channels = max(16, channels // 2)
            kernel = 2 * rate
            padding = (kernel - rate + 1) // 2
            output_padding = rate - (kernel - 2 * padding)
            self.upsample.append(
                nn.ConvTranspose1d(
                    channels,
                    next_channels,
                    kernel,
                    stride=rate,
                    padding=padding,
                    output_padding=output_padding,
                )
            )
            self.resblocks.append(
                nn.ModuleList(
                    VocoderResidualBlock(next_channels, kernel_size, resblock_dilations)
                    for kernel_size in resblock_kernels
                )
            )
            channels = next_channels
        self.output = nn.Sequential(
            nn.LeakyReLU(0.1), nn.Conv1d(channels, 1, 7, padding=3), nn.Tanh()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        result = self.input(features)
        for upsample, bank in zip(self.upsample, self.resblocks, strict=True):
            result = F.leaky_relu(result, 0.1)
            result = upsample(result)
            result = torch.stack([block(result) for block in bank]).mean(dim=0)
        return self.output(result).squeeze(1)


class HubertInpaintingNetwork(nn.Module):
    """Frozen HuBERT plus a compact trainable contextual waveform decoder.

    Explicit latent masks invoke HuBERT's original masked-prediction mechanism.
    The final hard composition guarantees exact preservation of observed samples.
    """

    def __init__(
        self,
        hubert: HubertLikeEncoder,
        *,
        hidden_dim: int = 256,
        context_layers: int = 3,
        attention_heads: int = 4,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
        vocoder_channels: int = 256,
    ) -> None:
        super().__init__()
        self.hubert = hubert
        for parameter in self.hubert.parameters():
            parameter.requires_grad_(False)
        hubert_dim = int(hubert.config.hidden_size)
        self.acoustic_projection = nn.Linear(hubert_dim + 3, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, num_layers=context_layers, enable_nested_tensor=False
        )
        self.vocoder = CompactHubertVocoder(
            feature_dim=hidden_dim, initial_channels=vocoder_channels
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.hubert.eval()
        return self

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return a compact checkpoint without the reproducible frozen encoder."""
        return {
            name: value
            for name, value in self.state_dict().items()
            if not name.startswith("hubert.")
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore a compact checkpoint while retaining loaded HuBERT weights."""
        unexpected = [name for name in state if name.startswith("hubert.")]
        if unexpected:
            raise ValueError("Compact state must not contain frozen HuBERT parameters")
        incompatible = self.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys}")
        non_hubert_missing = [
            name for name in incompatible.missing_keys if not name.startswith("hubert.")
        ]
        if non_hubert_missing:
            raise ValueError(f"Missing trainable checkpoint keys: {non_hubert_missing}")

    @staticmethod
    def _resize_mask(mask: torch.Tensor, frames: int) -> torch.Tensor:
        return F.interpolate(mask[:, None].float(), size=frames, mode="nearest")[:, 0].bool()

    def forward(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> HubertInpaintingOutput:
        if degraded_waveform.ndim != 2:
            raise ValueError("degraded_waveform must have shape [B,T]")
        if time_observed.shape != degraded_waveform.shape:
            raise ValueError("time_observed must match degraded_waveform")
        if valid_samples.shape != degraded_waveform.shape:
            raise ValueError("valid_samples must match degraded_waveform")
        if time_observed.dtype != torch.bool or valid_samples.dtype != torch.bool:
            raise ValueError("time_observed and valid_samples must be boolean")
        if lengths is None:
            lengths = valid_samples.sum(dim=1)

        feature_lengths = self.hubert._get_feat_extract_output_lengths(lengths).long()
        maximum_frames = int(
            self.hubert._get_feat_extract_output_lengths(
                torch.tensor(degraded_waveform.shape[-1], device=lengths.device)
            )
        )
        missing_frames = self._resize_mask(~time_observed & valid_samples, maximum_frames)
        valid_frames = torch.arange(maximum_frames, device=lengths.device)[None] < feature_lengths[:, None]
        attention_mask = valid_samples.long()

        self.hubert.eval()
        with torch.no_grad():
            encoded = self.hubert(
                degraded_waveform,
                attention_mask=attention_mask,
                mask_time_indices=missing_frames,
                return_dict=True,
            ).last_hidden_state

        observed_frames = (~missing_frames & valid_frames).to(encoded.dtype)
        relative_position = torch.linspace(
            -1.0, 1.0, encoded.shape[1], device=encoded.device, dtype=encoded.dtype
        ).expand(encoded.shape[0], -1)
        conditioning = torch.cat(
            (
                encoded,
                missing_frames[..., None].to(encoded.dtype),
                observed_frames[..., None],
                relative_position[..., None],
            ),
            dim=-1,
        )
        features = self.context(
            self.acoustic_projection(conditioning), src_key_padding_mask=~valid_frames
        )
        predicted = self.vocoder(features.transpose(1, 2))
        target_length = degraded_waveform.shape[-1]
        if predicted.shape[-1] < target_length:
            predicted = F.pad(predicted, (0, target_length - predicted.shape[-1]))
        predicted = predicted[:, :target_length]
        observed_valid = time_observed & valid_samples
        restored = torch.where(observed_valid, degraded_waveform, predicted)
        restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
        return HubertInpaintingOutput(restored, predicted, encoded, feature_lengths)
