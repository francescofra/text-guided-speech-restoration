from __future__ import annotations

import math

import pytest
import torch

from speech_restore.losses import WaveformRestorationLoss
from speech_restore.models import (
    F5TTSInpaintingWrapper,
    PretrainedAudioOnlyInpaintingWrapper,
    WaveUNetInpaintingNetwork,
    bandlimited_resample_waveform,
    find_missing_bursts,
    in_gap_boundary_align_and_blend,
    prepare_controlled_text_conditioning,
    project_sample_mask_to_frames,
    verify_anti_leakage_signature,
)
from speech_restore.training import (
    build_comparison_leaderboard,
    evaluate_candidate_records,
    missing_region_envelope_l1,
    missing_region_log_spectral_l1,
    paired_bootstrap_model_comparison,
)


def test_anti_leakage_signature_rejects_clean_parameters() -> None:
    def valid_fn(degraded_waveform: torch.Tensor, time_observed: torch.Tensor) -> torch.Tensor:
        return degraded_waveform

    def leaky_fn(
        degraded_waveform: torch.Tensor, clean_waveform: torch.Tensor
    ) -> torch.Tensor:
        return clean_waveform

    verify_anti_leakage_signature(valid_fn)
    with pytest.raises(ValueError, match="anti-leakage"):
        verify_anti_leakage_signature(leaky_fn)


def test_controlled_text_conditioning_modes() -> None:
    texts = ["hello world", "second clip", "third utterance"]
    assert prepare_controlled_text_conditioning(texts, "correct") == texts
    assert prepare_controlled_text_conditioning(texts, "null") == ["", "", ""]
    shuffled = prepare_controlled_text_conditioning(texts, "shuffled")
    assert len(shuffled) == len(texts)
    assert all(a != b for a, b in zip(texts, shuffled, strict=True))

    single = prepare_controlled_text_conditioning(["only one"], "shuffled")
    assert single[0] != "only one"


def test_bandlimited_resample_roundtrip_16k_24k_16k() -> None:
    t = torch.linspace(0.0, 0.2, 3200, dtype=torch.float32)
    clean = (0.4 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.2 * torch.cos(2.0 * math.pi * 440.0 * t)).unsqueeze(0)
    up_24k = bandlimited_resample_waveform(clean, 16000, 24000, target_length=4800)
    assert up_24k.shape == (1, 4800)
    back_16k = bandlimited_resample_waveform(up_24k, 24000, 16000, target_length=3200)
    assert back_16k.shape == (1, 3200)
    assert float((back_16k - clean).abs().mean()) < 1e-4


def test_project_sample_mask_to_frames_marks_missing_spans() -> None:
    observed = torch.ones((2, 3200), dtype=torch.bool)
    valid = torch.ones((2, 3200), dtype=torch.bool)
    observed[0, 640:1280] = False  # 40 ms burst
    edit_mask = project_sample_mask_to_frames(
        observed,
        valid,
        num_frames=19,
        hop_length=256,
        sample_rate_ratio=1.5,
        conservative_missing=True,
    )
    assert edit_mask.shape == (2, 19)
    assert bool(edit_mask[1].all())
    assert not bool(edit_mask[0].all())
    assert bool(edit_mask[0, 0])
    assert bool(edit_mask[0, -1])


def test_in_gap_boundary_align_and_blend_improves_inverted_and_shifted_vocoder() -> None:
    t = torch.linspace(0.0, 0.2, 3200, dtype=torch.float32)
    clean = (0.3 * torch.sin(2.0 * math.pi * 250.0 * t)).unsqueeze(0)
    observed = torch.ones((1, 3200), dtype=torch.bool)
    valid = torch.ones((1, 3200), dtype=torch.bool)
    valid[0, 3000:] = False
    observed[0, 3000:] = False
    observed[0, 800:1760] = False  # 60 ms burst

    degraded = torch.where(observed & valid, clean, torch.zeros_like(clean))
    # Simulate a vocoder output with inverted polarity and 2.5x gain mismatch
    raw_vocoder = -2.5 * clean + 0.15
    # Simulate a Wave-U-Net anchor that matches phase near edges but attenuates in the middle
    envelope = torch.ones_like(clean)
    envelope[0, 960:1600] = 0.2
    wave_anchor = clean * envelope

    aligned = in_gap_boundary_align_and_blend(
        degraded,
        raw_vocoder,
        observed,
        valid,
        wave_unet_prediction=wave_anchor,
        edge_ramp_samples=32,
        max_pretrained_weight=0.85,
    )

    miss = (~observed) & valid
    obs = observed & valid
    raw_l1 = float((raw_vocoder[miss] - clean[miss]).abs().mean())
    wave_l1 = float((wave_anchor[miss] - clean[miss]).abs().mean())
    hybrid_l1 = float((aligned.restored_waveform[miss] - clean[miss]).abs().mean())

    assert float((aligned.restored_waveform[obs] - degraded[obs]).abs().max()) == 0.0
    assert float(aligned.restored_waveform[:, 3000:].abs().max()) == 0.0
    assert hybrid_l1 < raw_l1
    assert hybrid_l1 < wave_l1


def test_audio_only_and_f5tts_wrappers_preserve_observed_samples() -> None:
    torch.manual_seed(7)
    wave_unet = WaveUNetInpaintingNetwork(
        base_channels=8,
        levels=2,
        block_dilations=(1, 2),
        context_dilations=(1, 2, 4),
    )
    t = torch.linspace(0.0, 0.1, 1600, dtype=torch.float32)
    clean = torch.stack(
        (0.25 * torch.sin(2.0 * math.pi * 200.0 * t), 0.2 * torch.cos(2.0 * math.pi * 300.0 * t))
    )
    observed = torch.ones_like(clean, dtype=torch.bool)
    observed[:, 400:800] = False
    valid = torch.ones_like(clean, dtype=torch.bool)
    valid[1, 1400:] = False
    observed[1, 1400:] = False
    degraded = torch.where(observed & valid, clean, torch.zeros_like(clean))
    lengths = valid.sum(dim=1)

    def dummy_unipase(
        degraded_waveform: torch.Tensor,
        time_observed: torch.Tensor,
        valid_lengths: torch.Tensor,
    ) -> torch.Tensor:
        return 0.9 * clean

    audio_wrapper = PretrainedAudioOnlyInpaintingWrapper(
        dummy_unipase, wave_unet=wave_unet, align_in_gap=True
    )
    audio_out = audio_wrapper(degraded, observed, valid, lengths)
    obs_mask = observed & valid
    assert float((audio_out.restored_waveform[obs_mask] - degraded[obs_mask]).abs().max()) == 0.0
    assert float(audio_out.restored_waveform[~valid].abs().max()) == 0.0

    def dummy_f5_24k(
        degraded_24k: torch.Tensor, edit_mask: torch.Tensor, texts: list[str]
    ) -> torch.Tensor:
        freq = 300.0 if texts[0] else 550.0
        grid = torch.linspace(0.0, 0.1, degraded_24k.shape[-1], device=degraded_24k.device)
        wave = 0.2 * torch.sin(2.0 * math.pi * freq * grid).unsqueeze(0).expand_as(degraded_24k)
        assert not bool(edit_mask.all())
        return wave

    f5_wrapper = F5TTSInpaintingWrapper(dummy_f5_24k, wave_unet=wave_unet)
    out_correct = f5_wrapper(
        degraded, observed, valid, ["first text", "second text"], lengths, text_mode="correct"
    )
    out_null = f5_wrapper(
        degraded, observed, valid, ["first text", "second text"], lengths, text_mode="null"
    )
    assert float((out_correct.restored_waveform[obs_mask] - degraded[obs_mask]).abs().max()) == 0.0
    assert out_correct.edit_frame_mask is not None
    assert float((out_correct.restored_waveform - out_null.restored_waveform).abs().max()) > 0.0


def test_benchmark_evaluation_and_leaderboard() -> None:
    t = torch.linspace(0.0, 0.1, 1600, dtype=torch.float32)
    clean = torch.stack(
        (0.3 * torch.sin(2.0 * math.pi * 220.0 * t), 0.25 * torch.sin(2.0 * math.pi * 330.0 * t))
    )
    observed = torch.ones_like(clean, dtype=torch.bool)
    observed[:, 320:960] = False
    valid = torch.ones_like(clean, dtype=torch.bool)
    degraded = torch.where(observed, clean, torch.zeros_like(clean))
    lengths = valid.sum(dim=1)

    batch = {
        "model_inputs": {
            "degraded_waveform": degraded,
            "time_observed": observed,
            "valid_samples": valid,
            "lengths": lengths,
            "text": ["alpha", "beta"],
        },
        "targets": {"clean_waveform": clean},
        "analysis_metadata": {
            "id": ["clip_1", "clip_2"],
            "degradation": [{"severity": "mild"}, {"severity": "severe"}],
        },
    }
    criterion = WaveformRestorationLoss(fft_sizes=(256, 512))
    device = torch.device("cpu")

    baseline_records, baseline_summary = evaluate_candidate_records(
        lambda b, d: torch.where(
            b["model_inputs"]["time_observed"],
            b["model_inputs"]["degraded_waveform"],
            0.4 * b["targets"]["clean_waveform"],
        ),
        [batch],
        device,
        criterion=criterion,
        fft_sizes=(256, 512),
    )
    hybrid_records, hybrid_summary = evaluate_candidate_records(
        lambda b, d: torch.where(
            b["model_inputs"]["time_observed"],
            b["model_inputs"]["degraded_waveform"],
            0.85 * b["targets"]["clean_waveform"],
        ),
        [batch],
        device,
        criterion=criterion,
        fft_sizes=(256, 512),
    )

    vs_wave = {
        "missing_l1": paired_bootstrap_model_comparison(
            hybrid_records, baseline_records, metric_key="model_missing_l1", samples=200
        ),
        "missing_spectral_l1": paired_bootstrap_model_comparison(
            hybrid_records, baseline_records, metric_key="model_missing_spectral_l1", samples=200
        ),
    }
    assert vs_wave["missing_l1"]["relative_improvement"] > 0.5
    assert vs_wave["missing_l1"]["example_win_fraction"] == 1.0

    leaderboard = build_comparison_leaderboard(
        {
            "wave_unet_05b": {"acoustic": baseline_summary},
            "hybrid_pretrained": {"acoustic": hybrid_summary, "vs_wave_unet": vs_wave},
        }
    )
    assert len(leaderboard) == 2
    assert leaderboard[1]["missing_l1"] < leaderboard[0]["missing_l1"]
    assert leaderboard[1]["observed_max_error"] == 0.0
    assert len(find_missing_bursts(observed[0], 1600)) == 1
    assert float(missing_region_envelope_l1(clean, degraded, observed, valid).mean()) > 0.0
    assert float(missing_region_log_spectral_l1(clean, degraded, observed, valid, fft_sizes=(256,)).mean()) > 0.0
