"""Pretrained and hybrid boundary-aware speech inpainting wrappers.

This module provides strictly non-leaky wrappers and in-gap fusion operators for
comparing pretrained audio-only (e.g., UniPASE DeWavLM-Omni, HuBERT-HiFi-GAN) and
text-guided (e.g., F5-TTS Flow-Matching) models against the Wave-U-Net baseline
under the frozen 16 kHz Gilbert-Elliott packet-loss protocol.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .waveform_restoration import WaveUNetInpaintingNetwork


@dataclass
class PretrainedRestorationOutput:
    restored_waveform: torch.Tensor
    predicted_waveform: torch.Tensor
    raw_pretrained_waveform: torch.Tensor
    edit_frame_mask: torch.Tensor | None = None


def verify_anti_leakage_signature(fn: Callable[..., object]) -> None:
    """Ensure an inference callable cannot accept clean/target audio arguments."""
    forbidden = {"clean", "clean_waveform", "target", "target_waveform", "targets", "oracle"}
    parameters = set(inspect.signature(fn).parameters)
    leaked = sorted(parameters & forbidden)
    if leaked:
        raise ValueError(f"Inference callable violates anti-leakage contract: {leaked}")


def prepare_controlled_text_conditioning(
    texts: Sequence[str],
    mode: str = "correct",
    *,
    fallback_shuffled_text: str = "unrelated reference sentence for mismatched control",
) -> list[str]:
    """Prepare transcript conditioning under correct, null, or shuffled controls."""
    items = [str(text) for text in texts]
    if mode == "correct":
        return items
    if mode == "null":
        return ["" for _ in items]
    if mode == "shuffled":
        if len(items) <= 1:
            return [fallback_shuffled_text for _ in items]
        return items[1:] + items[:1]
    raise ValueError(f"Unsupported text conditioning mode: {mode!r}")


def bandlimited_resample_waveform(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    *,
    target_length: int | None = None,
) -> torch.Tensor:
    """Bandlimited Fourier resampler in pure PyTorch for [T] or [B, T] waveforms."""
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Sample rates must be positive")
    squeeze = waveform.ndim == 1
    if squeeze:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError("waveform must have shape [T] or [B, T]")

    orig_length = waveform.shape[-1]
    if target_length is None:
        target_length = max(1, round(orig_length * new_freq / orig_freq))
    if orig_freq == new_freq and target_length == orig_length:
        return waveform.squeeze(0) if squeeze else waveform

    orig_dtype = waveform.dtype
    work = waveform.float()
    spectrum = torch.fft.rfft(work, n=orig_length, dim=-1)
    new_bins = target_length // 2 + 1
    shared_bins = min(spectrum.shape[-1], new_bins)

    resized_spectrum = torch.zeros(
        (work.shape[0], new_bins), dtype=spectrum.dtype, device=work.device
    )
    resized_spectrum[:, :shared_bins] = spectrum[:, :shared_bins]
    if orig_length % 2 == 0 and target_length > orig_length and shared_bins > 1:
        resized_spectrum[:, shared_bins - 1] = 0.5 * resized_spectrum[:, shared_bins - 1]
    elif target_length < orig_length and target_length % 2 == 0 and shared_bins > 1:
        resized_spectrum[:, -1] = 2.0 * resized_spectrum[:, -1].real + 0j

    resampled = torch.fft.irfft(resized_spectrum, n=target_length, dim=-1)
    resampled = resampled * (float(target_length) / float(orig_length))
    resampled = resampled.to(orig_dtype)
    return resampled.squeeze(0) if squeeze else resampled


def project_sample_mask_to_frames(
    time_observed: torch.Tensor,
    valid_samples: torch.Tensor,
    num_frames: int,
    hop_length: int,
    *,
    sample_rate_ratio: float = 1.0,
    conservative_missing: bool = True,
) -> torch.Tensor:
    """Project a 16 kHz sample-level mask onto a frame grid (e.g. 24 kHz mel frames).

    Returns a boolean ``edit_mask [B, num_frames]`` where ``True`` marks frames that
    are completely observed and ``False`` marks frames overlapping missing regions.
    """
    if time_observed.shape != valid_samples.shape or time_observed.ndim != 2:
        raise ValueError("time_observed and valid_samples must have shape [B, T]")
    if num_frames < 1 or hop_length < 1:
        raise ValueError("num_frames and hop_length must be positive")
    if sample_rate_ratio <= 0:
        raise ValueError("sample_rate_ratio must be positive")

    batch_size, total_samples = time_observed.shape
    device = time_observed.device
    missing_samples = (~time_observed) & valid_samples
    frame_indices = torch.arange(num_frames, device=device, dtype=torch.float32)
    start_samples = torch.floor(frame_indices * hop_length / sample_rate_ratio).long()
    end_samples = torch.ceil((frame_indices + 1.0) * hop_length / sample_rate_ratio).long()
    start_samples = start_samples.clamp(0, max(total_samples - 1, 0))
    end_samples = torch.maximum(start_samples + 1, end_samples.clamp(1, total_samples))

    edit_mask = torch.ones((batch_size, num_frames), dtype=torch.bool, device=device)
    for frame_idx in range(num_frames):
        left = int(start_samples[frame_idx])
        right = int(end_samples[frame_idx])
        span_missing = missing_samples[:, left:right]
        if conservative_missing:
            frame_is_missing = span_missing.any(dim=-1)
        else:
            frame_is_missing = span_missing.float().mean(dim=-1) >= 0.5
        edit_mask[:, frame_idx] = ~frame_is_missing
    return edit_mask


def find_missing_bursts(
    time_observed_1d: torch.Tensor, valid_length: int
) -> list[tuple[int, int]]:
    """Return contiguous (start, end) sample intervals where samples are missing."""
    if time_observed_1d.ndim != 1:
        raise ValueError("time_observed_1d must be 1D")
    valid_length = min(int(valid_length), int(time_observed_1d.numel()))
    if valid_length <= 0:
        return []
    missing = (~time_observed_1d[:valid_length].bool()).cpu().tolist()
    bursts: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_missing in enumerate(missing):
        if is_missing and start is None:
            start = index
        elif not is_missing and start is not None:
            bursts.append((start, index))
            start = None
    if start is not None:
        bursts.append((start, valid_length))
    return bursts


def in_gap_boundary_align_and_blend(
    degraded_waveform: torch.Tensor,
    pretrained_prediction: torch.Tensor,
    time_observed: torch.Tensor,
    valid_samples: torch.Tensor,
    *,
    wave_unet_prediction: torch.Tensor | None = None,
    context_window_samples: int = 800,
    edge_ramp_samples: int = 64,
    max_lag_samples: int = 16,
    hybrid_short_burst_samples: int = 320,
    hybrid_long_burst_samples: int = 1600,
    max_pretrained_weight: float = 0.85,
    match_local_rms: bool = True,
    align_polarity: bool = True,
) -> PretrainedRestorationOutput:
    """Align and optionally blend pretrained predictions strictly inside missing bursts.

    Observed samples (``time_observed & valid_samples``) are copied bit-for-bit from
    ``degraded_waveform``, guaranteeing ``observed_max_error == 0.0``.
    """
    if degraded_waveform.ndim != 2:
        raise ValueError("degraded_waveform must have shape [B, T]")
    if (
        pretrained_prediction.shape != degraded_waveform.shape
        or time_observed.shape != degraded_waveform.shape
        or valid_samples.shape != degraded_waveform.shape
    ):
        raise ValueError("All waveform and mask tensors must have identical [B, T] shapes")
    if wave_unet_prediction is not None and wave_unet_prediction.shape != degraded_waveform.shape:
        raise ValueError("wave_unet_prediction must match degraded_waveform shape")
    if time_observed.dtype != torch.bool or valid_samples.dtype != torch.bool:
        raise ValueError("time_observed and valid_samples must be boolean")

    predicted = pretrained_prediction.clone()
    batch_size = degraded_waveform.shape[0]
    epsilon = 1e-6

    for b in range(batch_size):
        valid_len = int(valid_samples[b].sum().item())
        raw_full = pretrained_prediction[b, :valid_len].float()
        obs_full = degraded_waveform[b, :valid_len].float()
        obs_mask_full = time_observed[b, :valid_len]
        bursts = find_missing_bursts(time_observed[b], valid_len)
        for start, end in bursts:
            length = end - start
            if length <= 0:
                continue
            anchor = (
                wave_unet_prediction[b, start:end].float()
                if wave_unet_prediction is not None
                else None
            )

            # 0. Observed-collar lag & polarity alignment (compensates vocoder group delay)
            best_lag = 0
            best_sign = 1.0
            collar_w = min(240, context_window_samples // 2)
            c_left = max(0, start - collar_w)
            c_right = min(valid_len, end + collar_w)
            collar_indices = torch.cat(
                (
                    torch.arange(c_left, start, device=raw_full.device),
                    torch.arange(end, c_right, device=raw_full.device),
                )
            )
            if collar_indices.numel() > 0:
                collar_indices = collar_indices[obs_mask_full.index_select(0, collar_indices)]

            if align_polarity and max_lag_samples >= 0 and collar_indices.numel() >= 16:
                ref_collar = obs_full.index_select(0, collar_indices)
                ref_centered = ref_collar - ref_collar.mean()
                ref_norm = ref_centered.norm().clamp_min(epsilon)
                best_corr = -1.0
                for lag in range(-max_lag_samples, max_lag_samples + 1):
                    shifted_idx = (collar_indices + lag).clamp(0, valid_len - 1)
                    cand_collar = raw_full.index_select(0, shifted_idx)
                    cand_centered = cand_collar - cand_collar.mean()
                    cand_norm = cand_centered.norm().clamp_min(epsilon)
                    corr = float((ref_centered * cand_centered).sum() / (ref_norm * cand_norm))
                    if abs(corr) > best_corr and abs(corr) > 0.15:
                        best_corr = abs(corr)
                        best_lag = lag
                        best_sign = -1.0 if corr < 0.0 else 1.0

            gap_indices = (
                torch.arange(start, end, device=raw_full.device) + best_lag
            ).clamp(0, valid_len - 1)
            cand = best_sign * raw_full.index_select(0, gap_indices).clone()

            # 1. Local DC & RMS matching from observed surrounding context only
            ctx_left = max(0, start - context_window_samples)
            ctx_right = min(valid_len, end + context_window_samples)
            ctx_obs_mask = time_observed[b, ctx_left:ctx_right]
            if match_local_rms and bool(ctx_obs_mask.any()):
                ctx_obs = degraded_waveform[b, ctx_left:ctx_right][ctx_obs_mask].float()
                obs_mean = ctx_obs.mean()
                obs_rms = (ctx_obs - obs_mean).square().mean().sqrt()
                cand_mean = cand.mean()
                cand_centered = cand - cand_mean
                cand_rms = cand_centered.square().mean().sqrt()
                if float(cand_rms) > 1e-4 and float(obs_rms) > 1e-4:
                    if anchor is not None:
                        anchor_rms = (anchor - anchor.mean()).square().mean().sqrt()
                        target_rms = 0.65 * obs_rms + 0.35 * anchor_rms
                    else:
                        target_rms = 0.95 * obs_rms
                    gain = (target_rms / cand_rms.clamp_min(epsilon)).clamp(0.25, 3.5)
                    cand = cand_centered * gain + obs_mean

            # 2. Polarity fallback check against phase-locked anchor inside the gap
            if align_polarity and anchor is not None and length >= 8:
                edge = min(length // 2, max(16, edge_ramp_samples))
                edge_indices = torch.cat(
                    (
                        torch.arange(0, edge, device=cand.device),
                        torch.arange(length - edge, length, device=cand.device),
                    )
                )
                c_edge = cand.index_select(0, edge_indices)
                a_edge = anchor.index_select(0, edge_indices)
                denom = (c_edge.norm() * a_edge.norm()).clamp_min(epsilon)
                cosine = float((c_edge * a_edge).sum() / denom)
                if cosine < -0.15:
                    cand = -cand

            # 3. In-gap boundary continuity ramp to eliminate step clicks at s-1 and end
            ramp_len = min(edge_ramp_samples, max(1, length // 2))
            if start > 0 and time_observed[b, start - 1]:
                left_target = (
                    float(anchor[0])
                    if anchor is not None
                    else float(degraded_waveform[b, start - 1])
                )
                left_delta = left_target - float(cand[0])
                t_ramp = torch.linspace(0.0, 1.0, ramp_len, device=cand.device)
                decay = 0.5 * (1.0 + torch.cos(math.pi * t_ramp))
                cand[:ramp_len] = cand[:ramp_len] + left_delta * decay

            if end < valid_len and time_observed[b, end]:
                right_target = (
                    float(anchor[-1])
                    if anchor is not None
                    else float(degraded_waveform[b, end])
                )
                right_delta = right_target - float(cand[-1])
                t_ramp = torch.linspace(1.0, 0.0, ramp_len, device=cand.device)
                decay = 0.5 * (1.0 + torch.cos(math.pi * t_ramp))
                cand[-ramp_len:] = cand[-ramp_len:] + right_delta * decay

            # 4. Duration- and boundary-distance-adaptive hybrid fusion with Wave-U-Net
            if anchor is not None:
                if hybrid_long_burst_samples <= hybrid_short_burst_samples:
                    duration_ratio = 1.0
                else:
                    duration_ratio = min(
                        1.0,
                        max(
                            0.0,
                            (length - hybrid_short_burst_samples)
                            / float(hybrid_long_burst_samples - hybrid_short_burst_samples),
                        ),
                    )
                alpha_max = (0.25 + 0.75 * duration_ratio) * float(max_pretrained_weight)
                positions = torch.arange(length, device=cand.device, dtype=torch.float32)
                dist_from_edge = torch.minimum(positions, (length - 1) - positions)
                ramp_denom = float(max(1, min(edge_ramp_samples, max(1, length // 2))))
                normalized_dist = (dist_from_edge / ramp_denom).clamp(0.0, 1.0)
                interior_window = 0.5 * (1.0 - torch.cos(math.pi * normalized_dist))
                alpha = alpha_max * interior_window
                cand = (1.0 - alpha) * anchor + alpha * cand

            predicted[b, start:end] = cand.clamp(-1.0, 1.0).to(predicted.dtype)

    observed_valid = time_observed & valid_samples
    restored = torch.where(observed_valid, degraded_waveform, predicted)
    restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
    return PretrainedRestorationOutput(
        restored_waveform=restored,
        predicted_waveform=predicted,
        raw_pretrained_waveform=pretrained_prediction,
        edit_frame_mask=None,
    )


class PretrainedAudioOnlyInpaintingWrapper(nn.Module):
    """Non-leaky audio-only wrapper for pretrained generators (UniPASE / HuBERT-HiFiGAN)."""

    def __init__(
        self,
        generator_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        wave_unet: WaveUNetInpaintingNetwork | None = None,
        align_in_gap: bool = True,
        max_pretrained_weight: float = 0.85,
        edge_ramp_samples: int = 64,
    ) -> None:
        super().__init__()
        verify_anti_leakage_signature(generator_fn)
        self.generator_fn = generator_fn
        self.wave_unet = wave_unet
        self.align_in_gap = bool(align_in_gap)
        self.max_pretrained_weight = float(max_pretrained_weight)
        self.edge_ramp_samples = int(edge_ramp_samples)
        if self.wave_unet is not None:
            self.wave_unet.eval()
            for parameter in self.wave_unet.parameters():
                parameter.requires_grad_(False)

    def forward(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> PretrainedRestorationOutput:
        if degraded_waveform.ndim != 2:
            raise ValueError("degraded_waveform must have shape [B, T]")
        if time_observed.shape != degraded_waveform.shape:
            raise ValueError("time_observed must match degraded_waveform")
        if valid_samples.shape != degraded_waveform.shape:
            raise ValueError("valid_samples must match degraded_waveform")
        if lengths is None:
            lengths = valid_samples.sum(dim=1)

        raw_prediction = self.generator_fn(degraded_waveform, time_observed, lengths)
        if raw_prediction.shape[-1] < degraded_waveform.shape[-1]:
            raw_prediction = F.pad(
                raw_prediction, (0, degraded_waveform.shape[-1] - raw_prediction.shape[-1])
            )
        raw_prediction = raw_prediction[:, : degraded_waveform.shape[-1]].to(
            device=degraded_waveform.device, dtype=degraded_waveform.dtype
        )

        if not self.align_in_gap and self.wave_unet is None:
            observed_valid = time_observed & valid_samples
            restored = torch.where(observed_valid, degraded_waveform, raw_prediction)
            restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
            return PretrainedRestorationOutput(
                restored_waveform=restored,
                predicted_waveform=raw_prediction,
                raw_pretrained_waveform=raw_prediction,
            )

        wave_pred = None
        if self.wave_unet is not None:
            with torch.no_grad():
                wave_pred = self.wave_unet(
                    degraded_waveform, time_observed, valid_samples, lengths
                ).predicted_waveform

        return in_gap_boundary_align_and_blend(
            degraded_waveform,
            raw_prediction,
            time_observed,
            valid_samples,
            wave_unet_prediction=wave_pred,
            edge_ramp_samples=self.edge_ramp_samples,
            max_pretrained_weight=self.max_pretrained_weight,
            match_local_rms=self.align_in_gap,
            align_polarity=self.align_in_gap,
        )


class F5TTSInpaintingWrapper(nn.Module):
    """Non-leaky 16 kHz <-> 24 kHz wrapper for F5-TTS flow-matching speech infilling."""

    def __init__(
        self,
        f5_generate_24k_fn: Callable[[torch.Tensor, torch.Tensor, list[str]], torch.Tensor],
        *,
        wave_unet: WaveUNetInpaintingNetwork | None = None,
        project_sample_rate: int = 16000,
        f5_sample_rate: int = 24000,
        f5_hop_length: int = 256,
        align_in_gap: bool = True,
        max_pretrained_weight: float = 0.85,
        edge_ramp_samples: int = 64,
    ) -> None:
        super().__init__()
        verify_anti_leakage_signature(f5_generate_24k_fn)
        self.f5_generate_24k_fn = f5_generate_24k_fn
        self.wave_unet = wave_unet
        self.project_sample_rate = int(project_sample_rate)
        self.f5_sample_rate = int(f5_sample_rate)
        self.f5_hop_length = int(f5_hop_length)
        self.align_in_gap = bool(align_in_gap)
        self.max_pretrained_weight = float(max_pretrained_weight)
        self.edge_ramp_samples = int(edge_ramp_samples)
        if self.wave_unet is not None:
            self.wave_unet.eval()
            for parameter in self.wave_unet.parameters():
                parameter.requires_grad_(False)

    def forward(
        self,
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_samples: torch.Tensor,
        texts: Sequence[str],
        lengths: torch.Tensor | None = None,
        *,
        text_mode: str = "correct",
    ) -> PretrainedRestorationOutput:
        if degraded_waveform.ndim != 2:
            raise ValueError("degraded_waveform must have shape [B, T]")
        if time_observed.shape != degraded_waveform.shape:
            raise ValueError("time_observed must match degraded_waveform")
        if valid_samples.shape != degraded_waveform.shape:
            raise ValueError("valid_samples must match degraded_waveform")
        if len(texts) != degraded_waveform.shape[0]:
            raise ValueError("Length of texts must equal batch size")
        if lengths is None:
            lengths = valid_samples.sum(dim=1)

        conditioned_texts = prepare_controlled_text_conditioning(texts, mode=text_mode)
        ratio = float(self.f5_sample_rate) / float(self.project_sample_rate)
        target_24k_len = max(1, round(degraded_waveform.shape[-1] * ratio))
        degraded_24k = bandlimited_resample_waveform(
            degraded_waveform,
            self.project_sample_rate,
            self.f5_sample_rate,
            target_length=target_24k_len,
        )
        num_frames = max(1, math.ceil(target_24k_len / self.f5_hop_length))
        edit_mask = project_sample_mask_to_frames(
            time_observed,
            valid_samples,
            num_frames=num_frames,
            hop_length=self.f5_hop_length,
            sample_rate_ratio=ratio,
            conservative_missing=True,
        )

        generated_24k = self.f5_generate_24k_fn(degraded_24k, edit_mask, conditioned_texts)
        raw_16k = bandlimited_resample_waveform(
            generated_24k,
            self.f5_sample_rate,
            self.project_sample_rate,
            target_length=degraded_waveform.shape[-1],
        ).to(device=degraded_waveform.device, dtype=degraded_waveform.dtype)

        if not self.align_in_gap and self.wave_unet is None:
            observed_valid = time_observed & valid_samples
            restored = torch.where(observed_valid, degraded_waveform, raw_16k)
            restored = torch.where(valid_samples, restored, torch.zeros_like(restored))
            return PretrainedRestorationOutput(
                restored_waveform=restored,
                predicted_waveform=raw_16k,
                raw_pretrained_waveform=raw_16k,
                edit_frame_mask=edit_mask,
            )

        wave_pred = None
        if self.wave_unet is not None:
            with torch.no_grad():
                wave_pred = self.wave_unet(
                    degraded_waveform, time_observed, valid_samples, lengths
                ).predicted_waveform

        result = in_gap_boundary_align_and_blend(
            degraded_waveform,
            raw_16k,
            time_observed,
            valid_samples,
            wave_unet_prediction=wave_pred,
            edge_ramp_samples=self.edge_ramp_samples,
            max_pretrained_weight=self.max_pretrained_weight,
            match_local_rms=self.align_in_gap,
            align_polarity=self.align_in_gap,
        )
        result.edit_frame_mask = edit_mask
        return result
