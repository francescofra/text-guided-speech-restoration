"""Compact phoneme-conditioned Wave-U-Net for fixed-duration speech inpainting."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .waveform_restoration import WaveformRestorationOutput, WaveUNetInpaintingNetwork


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, dimension: int, maximum_length: int = 4096) -> None:
        super().__init__()
        positions = torch.arange(maximum_length, dtype=torch.float32).unsqueeze(1)
        scales = torch.exp(
            torch.arange(0, dimension, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / dimension)
        )
        table = torch.zeros(maximum_length, dimension)
        table[:, 0::2] = torch.sin(positions * scales)
        table[:, 1::2] = torch.cos(positions * scales)
        self.register_buffer("table", table, persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[1] > self.table.shape[0]:
            raise ValueError("Sequence exceeds positional encoding maximum")
        return values + self.table[: values.shape[1]].to(values.dtype)


class BidirectionalSemanticBlock(nn.Module):
    def __init__(self, dimension: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dimension)
        self.self_attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(dimension)
        self.cross_attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )
        self.ff_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, dimension),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        acoustic: torch.Tensor,
        phonemes: torch.Tensor,
        *,
        acoustic_padding: torch.Tensor,
        phoneme_padding: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.self_norm(acoustic)
        attended, _ = self.self_attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=acoustic_padding,
            need_weights=False,
        )
        acoustic = acoustic + attended
        query = self.cross_norm(acoustic)
        attended, _ = self.cross_attention(
            query,
            phonemes,
            phonemes,
            key_padding_mask=phoneme_padding,
            need_weights=False,
        )
        acoustic = acoustic + attended
        return acoustic + self.feedforward(self.ff_norm(acoustic))


class PhonemeConditionedWaveUNet(nn.Module):
    """Wave-U-Net plus a low-rate bidirectional phoneme-conditioning path."""

    def __init__(
        self,
        *,
        vocabulary_size: int,
        pad_id: int = 0,
        base_channels: int = 16,
        levels: int = 4,
        block_dilations: tuple[int, ...] = (1, 3, 9),
        context_dilations: tuple[int, ...] = (1, 3, 9, 27, 81, 243),
        text_dimension: int = 192,
        text_layers: int = 4,
        semantic_layers: int = 4,
        attention_heads: int = 6,
        feedforward_dimension: int = 768,
        semantic_stride: int = 20,
        dropout: float = 0.1,
        initial_gate_logit: float = -4.0,
    ) -> None:
        super().__init__()
        if vocabulary_size <= 6:
            raise ValueError("vocabulary_size must include non-special phonemes")
        self.pad_id = int(pad_id)
        self.semantic_stride = int(semantic_stride)
        self.audio = WaveUNetInpaintingNetwork(
            base_channels=base_channels,
            levels=levels,
            block_dilations=block_dilations,
            context_dilations=context_dilations,
        )
        bottleneck_channels = base_channels * (2**levels)
        self.phoneme_embedding = nn.Embedding(
            vocabulary_size, text_dimension, padding_idx=self.pad_id
        )
        self.text_position = SinusoidalPositionEncoding(text_dimension, 256)
        text_layer = nn.TransformerEncoderLayer(
            d_model=text_dimension,
            nhead=attention_heads,
            dim_feedforward=feedforward_dimension,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.text_encoder = nn.TransformerEncoder(
            text_layer, num_layers=text_layers, enable_nested_tensor=False
        )
        self.acoustic_projection = nn.Conv1d(bottleneck_channels + 1, text_dimension, 1)
        self.semantic_downsample = nn.Conv1d(
            text_dimension,
            text_dimension,
            kernel_size=self.semantic_stride,
            stride=self.semantic_stride,
            groups=text_dimension,
        )
        self.semantic_position = SinusoidalPositionEncoding(text_dimension)
        self.semantic_blocks = nn.ModuleList(
            BidirectionalSemanticBlock(
                text_dimension, attention_heads, feedforward_dimension, dropout
            )
            for _ in range(semantic_layers)
        )
        self.film = nn.Conv1d(text_dimension, bottleneck_channels * 2, 1)
        self.audio_norm = nn.GroupNorm(1, bottleneck_channels)
        self.gate_logit = nn.Parameter(torch.tensor(float(initial_gate_logit)))

    def load_audio_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load a checkpoint created by ``WaveUNetInpaintingNetwork``."""
        self.audio.load_state_dict(state_dict, strict=True)

    def text_parameters(self):
        audio_ids = {id(parameter) for parameter in self.audio.parameters()}
        return (parameter for parameter in self.parameters() if id(parameter) not in audio_ids)

    def _semantic_fusion(
        self,
        latent: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        phoneme_ids: torch.Tensor,
        phoneme_padding: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        phonemes = self.phoneme_embedding(phoneme_ids)
        phonemes = self.text_position(phonemes)
        phonemes = self.text_encoder(phonemes, src_key_padding_mask=phoneme_padding)

        bottleneck_valid = F.interpolate(
            valid_samples[:, None].float(), size=latent.shape[-1], mode="nearest"
        ).bool().squeeze(1)
        bottleneck_observed = F.interpolate(
            time_observed[:, None].float(), size=latent.shape[-1], mode="nearest"
        )
        acoustic = self.acoustic_projection(torch.cat((latent, bottleneck_observed), dim=1))
        acoustic = self.semantic_downsample(acoustic).transpose(1, 2)
        latent_lengths = torch.div(
            lengths + self.audio.hop_length - 1,
            self.audio.hop_length,
            rounding_mode="floor",
        )
        semantic_lengths = torch.div(
            latent_lengths + self.semantic_stride - 1,
            self.semantic_stride,
            rounding_mode="floor",
        ).clamp_max(acoustic.shape[1])
        acoustic_padding = (
            torch.arange(acoustic.shape[1], device=lengths.device)[None, :]
            >= semantic_lengths[:, None]
        )
        acoustic = self.semantic_position(acoustic)
        for block in self.semantic_blocks:
            acoustic = block(
                acoustic,
                phonemes,
                acoustic_padding=acoustic_padding,
                phoneme_padding=phoneme_padding,
            )
        acoustic = acoustic.masked_fill(acoustic_padding[:, :, None], 0)
        upsampled = F.interpolate(
            acoustic.transpose(1, 2), size=latent.shape[-1], mode="linear", align_corners=False
        )
        gamma, beta = self.film(upsampled).chunk(2, dim=1)
        residual = gamma * self.audio_norm(latent) + beta
        residual = residual.masked_fill(~bottleneck_valid[:, None], 0)
        return latent + torch.sigmoid(self.gate_logit) * residual

    def forward(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        phoneme_ids: torch.Tensor,
        phoneme_padding: torch.Tensor,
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
        if lengths is None:
            lengths = valid_samples.sum(dim=1)
        if phoneme_ids.ndim != 2 or phoneme_padding.shape != phoneme_ids.shape:
            raise ValueError("phoneme_ids and phoneme_padding must have shape [B,P]")
        if phoneme_ids.dtype != torch.long or phoneme_padding.dtype != torch.bool:
            raise ValueError("phoneme_ids must be long and phoneme_padding must be boolean")

        features = torch.stack(
            (
                degraded_waveform,
                time_observed.to(degraded_waveform.dtype),
                valid_samples.to(degraded_waveform.dtype),
            ),
            dim=1,
        )
        original_length = degraded_waveform.shape[-1]
        padding = (-original_length) % self.audio.hop_length
        if padding:
            features = F.pad(features, (0, padding))
        encoded = self.audio.input(features)
        skips = []
        for refine, downsample in zip(
            self.audio.encoder_refine, self.audio.downsample, strict=True
        ):
            encoded = refine(encoded)
            skips.append(encoded)
            encoded = downsample(encoded)
        latent = self.audio.context(encoded)
        latent = self._semantic_fusion(
            latent,
            time_observed,
            valid_samples,
            phoneme_ids,
            phoneme_padding,
            lengths,
        )
        decoded = latent
        for upsample, fuse, refine, skip in zip(
            self.audio.upsample,
            self.audio.decoder_fuse,
            self.audio.decoder_refine,
            reversed(skips),
            strict=True,
        ):
            decoded = upsample(decoded)
            if decoded.shape[-1] != skip.shape[-1]:
                decoded = F.pad(decoded, (0, skip.shape[-1] - decoded.shape[-1]))
            decoded = refine(fuse(torch.cat((decoded, skip), dim=1)))
        predicted = self.audio.output(decoded).squeeze(1)[:, :original_length]
        observed_valid = time_observed & valid_samples
        restored = torch.where(observed_valid, degraded_waveform, predicted)
        restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
        latent_lengths = torch.div(
            lengths + self.audio.hop_length - 1,
            self.audio.hop_length,
            rounding_mode="floor",
        ).clamp_max(latent.shape[-1])
        return WaveformRestorationOutput(restored, predicted, latent, latent_lengths)


class TemporallyAlignedPhonemeWaveUNet(nn.Module):
    """Wave-U-Net conditioned by phoneme IDs aligned at waveform resolution."""

    def __init__(
        self,
        *,
        vocabulary_size: int,
        pad_id: int,
        base_channels: int = 16,
        levels: int = 4,
        block_dilations: tuple[int, ...] = (1, 3, 9),
        context_dilations: tuple[int, ...] = (1, 3, 9, 27, 81, 243),
        phoneme_dimension: int = 96,
        conditioning_layers: int = 3,
        dropout: float = 0.1,
        initial_gate_logit: float = -2.0,
    ) -> None:
        super().__init__()
        if vocabulary_size <= 6:
            raise ValueError("vocabulary_size must include non-special phonemes")
        if conditioning_layers < 1:
            raise ValueError("conditioning_layers must be positive")
        self.pad_id = int(pad_id)
        self.audio = WaveUNetInpaintingNetwork(
            base_channels=base_channels,
            levels=levels,
            block_dilations=block_dilations,
            context_dilations=context_dilations,
        )
        bottleneck_channels = base_channels * (2**levels)
        self.phoneme_embedding = nn.Embedding(
            vocabulary_size, phoneme_dimension, padding_idx=self.pad_id
        )
        blocks: list[nn.Module] = []
        for _ in range(conditioning_layers):
            blocks.extend(
                (
                    nn.Conv1d(phoneme_dimension, phoneme_dimension, 3, padding=1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
        self.conditioning = nn.Sequential(*blocks)
        self.film = nn.Conv1d(phoneme_dimension + 1, bottleneck_channels * 2, 1)
        self.audio_norm = nn.GroupNorm(1, bottleneck_channels)
        self.gate_logit = nn.Parameter(torch.tensor(float(initial_gate_logit)))

    def load_audio_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.audio.load_state_dict(state_dict, strict=True)

    def conditioning_parameters(self):
        audio_ids = {id(parameter) for parameter in self.audio.parameters()}
        return (parameter for parameter in self.parameters() if id(parameter) not in audio_ids)

    def forward(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        aligned_phoneme_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> WaveformRestorationOutput:
        if degraded_waveform.ndim != 2:
            raise ValueError("degraded_waveform must have shape [B,T]")
        if time_observed.shape != degraded_waveform.shape:
            raise ValueError("time_observed must match degraded_waveform")
        if valid_samples.shape != degraded_waveform.shape:
            raise ValueError("valid_samples must match degraded_waveform")
        if aligned_phoneme_ids.shape != degraded_waveform.shape:
            raise ValueError("aligned_phoneme_ids must match degraded_waveform")
        if time_observed.dtype != torch.bool or valid_samples.dtype != torch.bool:
            raise ValueError("time_observed and valid_samples must be boolean")
        if aligned_phoneme_ids.dtype != torch.long:
            raise ValueError("aligned_phoneme_ids must be long")
        if lengths is None:
            lengths = valid_samples.sum(dim=1)

        features = torch.stack(
            (
                degraded_waveform,
                time_observed.to(degraded_waveform.dtype),
                valid_samples.to(degraded_waveform.dtype),
            ),
            dim=1,
        )
        original_length = degraded_waveform.shape[-1]
        padding = (-original_length) % self.audio.hop_length
        if padding:
            features = F.pad(features, (0, padding))
        encoded = self.audio.input(features)
        skips = []
        for refine, downsample in zip(
            self.audio.encoder_refine, self.audio.downsample, strict=True
        ):
            encoded = refine(encoded)
            skips.append(encoded)
            encoded = downsample(encoded)
        latent = self.audio.context(encoded)

        aligned = F.interpolate(
            aligned_phoneme_ids[:, None].float(), size=latent.shape[-1], mode="nearest"
        ).long().squeeze(1)
        phonemes = self.phoneme_embedding(aligned).transpose(1, 2)
        phonemes = self.conditioning(phonemes)
        observed = F.interpolate(
            time_observed[:, None].float(), size=latent.shape[-1], mode="nearest"
        )
        gamma, beta = self.film(torch.cat((phonemes, observed), dim=1)).chunk(2, dim=1)
        residual = gamma * self.audio_norm(latent) + beta
        bottleneck_valid = F.interpolate(
            valid_samples[:, None].float(), size=latent.shape[-1], mode="nearest"
        ).bool()
        latent = latent + torch.sigmoid(self.gate_logit) * residual.masked_fill(
            ~bottleneck_valid, 0
        )

        decoded = latent
        for upsample, fuse, refine, skip in zip(
            self.audio.upsample,
            self.audio.decoder_fuse,
            self.audio.decoder_refine,
            reversed(skips),
            strict=True,
        ):
            decoded = upsample(decoded)
            if decoded.shape[-1] != skip.shape[-1]:
                decoded = F.pad(decoded, (0, skip.shape[-1] - decoded.shape[-1]))
            decoded = refine(fuse(torch.cat((decoded, skip), dim=1)))
        predicted = self.audio.output(decoded).squeeze(1)[:, :original_length]
        observed_valid = time_observed & valid_samples
        restored = torch.where(observed_valid, degraded_waveform, predicted)
        restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
        latent_lengths = torch.div(
            lengths + self.audio.hop_length - 1,
            self.audio.hop_length,
            rounding_mode="floor",
        ).clamp_max(latent.shape[-1])
        return WaveformRestorationOutput(restored, predicted, latent, latent_lengths)
