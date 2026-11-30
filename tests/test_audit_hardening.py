"""Regression tests for code-review audit findings (D01, D04, M03, M07, E01, E04, N01-N09)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from speech_restore.data.gsr_degradation import (
    GSRSpeechShardDataset,
    apply_time_masking,
)
from speech_restore.models.mini_flowse import MiniFlowSE, MiniFlowSEConfig
from speech_restore.models.pretrained_restoration import bandlimited_resample_waveform
from speech_restore.training.gsr_eval import GSREvaluationOptions, evaluate_gsr_model
from speech_restore.training.text_metrics import (
    aggregate_error_rates,
    paired_bootstrap_error_reduction,
)


def test_m03_fourier_resampler_nyquist_amplitude_unit() -> None:
    """M03: even-length Nyquist signal [1,-1,1,-1] upsampled 4->8 Hz preserves unit amplitude."""
    x = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
    up = bandlimited_resample_waveform(x, 4, 8, target_length=8)
    expected = torch.tensor([1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0], dtype=torch.float32)
    assert torch.allclose(up, expected, atol=1e-5)

    back = bandlimited_resample_waveform(up, 8, 4, target_length=4)
    assert torch.allclose(back, x, atol=1e-5)


def test_e04_paired_bootstrap_rejects_duplicates_and_mismatched_denominators() -> None:
    """E04: duplicate IDs and discordant denominators must raise ValueError."""
    rec = {
        "id": "a",
        "word_errors": 1,
        "reference_words": 5,
        "character_errors": 2,
        "reference_characters": 20,
    }
    with pytest.raises(ValueError, match="Duplicate IDs"):
        paired_bootstrap_error_reduction([rec, rec], [rec, rec], seed=1, samples=10)

    rec_bad_denom = dict(rec, reference_words=6)
    with pytest.raises(ValueError, match="Mismatched reference_words"):
        paired_bootstrap_error_reduction([rec], [rec_bad_denom], seed=1, samples=10)

    with pytest.raises(ValueError, match="positive"):
        paired_bootstrap_error_reduction([rec], [rec], seed=1, samples=0)

    # N01: zero/negative/non-finite counts and denominators must fail explicitly
    rec_zero = dict(rec, reference_words=0, reference_characters=0, word_errors=0, character_errors=0)
    with pytest.raises(ValueError, match="Non-positive"):
        paired_bootstrap_error_reduction([rec_zero], [rec_zero], seed=1, samples=10)

    rec_neg = dict(rec, word_errors=-1)
    with pytest.raises(ValueError, match="Negative"):
        paired_bootstrap_error_reduction([rec_neg], [rec], seed=1, samples=10)

    rec_nan = dict(rec, word_errors=float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        paired_bootstrap_error_reduction([rec_nan], [rec], seed=1, samples=10)


def test_d04_apply_time_masking_respects_budget_and_records_disjoint_spans() -> None:
    """D04 + N02: ratio budget and burst durations hold across all feasible 1-4s regime fixtures."""
    audio = torch.ones(16_000, dtype=torch.float32)
    _, observed, meta = apply_time_masking(
        audio, 16_000, (0.05, 0.05), (80.0, 80.0), np.random.default_rng(1)
    )
    assert meta["realized_mask_ratio"] <= 0.05 + 1e-6
    assert int((~observed).sum().item()) == 800
    assert meta["block_duration_clamped"] is True

    regimes = [
        ((0.05, 0.08), (40.0, 80.0)),
        ((0.12, 0.16), (80.0, 160.0)),
        ((0.22, 0.32), (150.0, 300.0)),
    ]
    for duration_s in (1, 2, 4):
        wav = torch.ones(duration_s * 16_000, dtype=torch.float32)
        for ratio_range, block_range in regimes:
            for seed in range(50):
                _, _, m = apply_time_masking(
                    wav, 16_000, ratio_range, block_range, np.random.default_rng(seed)
                )
                assert ratio_range[0] - 1e-4 <= float(m["realized_mask_ratio"]) <= ratio_range[1] + 1e-4
                assert m["block_duration_clamped"] is False
                spans = m["block_spans_ms"]
                assert isinstance(spans, list) and len(spans) >= 1
                for start_ms, end_ms in spans:
                    dur_ms = end_ms - start_ms
                    assert block_range[0] - 0.11 <= dur_ms <= block_range[1] + 0.11
                for prev, cur in itertools.pairwise(spans):
                    assert prev[1] < cur[0]


def test_d01_gsr_dataset_fails_fast_on_missing_shard_payload(tmp_path: Path) -> None:
    """D01: RAM preload must fail explicitly if any manifest ID payload is missing."""
    manifests = tmp_path / "manifests"
    shard_dir = tmp_path / "shards" / "test-00000"
    manifests.mkdir(parents=True)
    shard_dir.mkdir(parents=True)

    # Write only 1 of 2 manifest audio files
    wav = np.zeros(16_000, dtype=np.float32)
    sf.write(shard_dir / "clip_1.flac", wav, 16_000)

    rows = [
        {
            "id": "clip_1",
            "speaker_id": "s1",
            "duration_s": 1.0,
            "text_normalized": "hello world",
            "materialized_audio": {"shard": "test-00000.tar", "member": "clip_1.flac", "sha256": ""},
        },
        {
            "id": "clip_2",
            "speaker_id": "s2",
            "duration_s": 1.0,
            "text_normalized": "missing file",
            "materialized_audio": {"shard": "test-00000.tar", "member": "clip_2.flac", "sha256": ""},
        },
    ]
    (manifests / "test.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="Missing 1 audio payload"):
        GSRSpeechShardDataset(
            tmp_path,
            "test",
            training=False,
            verify_audio_hash=False,
            cache_in_memory=True,
        )


def test_e01_evaluate_gsr_model_sanitizes_targets_and_oracle_text() -> None:
    """E01: predict_fn must never receive clean_waveform targets or oracle text under null mode."""
    clean = torch.randn(2, 4_000)
    degraded = clean.clone()
    obs = torch.ones(2, 4_000, dtype=torch.bool)
    obs[:, 1_000:1_500] = False
    degraded[~obs] = 0.0
    valid = torch.ones(2, 4_000, dtype=torch.bool)

    batch = {
        "model_inputs": {
            "degraded_waveform": degraded,
            "time_observed": obs,
            "valid_samples": valid,
            "lengths": torch.tensor([4_000, 4_000]),
            "text": ["secret oracle one", "secret oracle two"],
        },
        "targets": {"clean_waveform": clean},
        "analysis_metadata": {
            "id": ["u1", "u2"],
            "regime": ["mild", "mild"],
            "degradation": [{"regime": "mild"}, {"regime": "mild"}],
        },
    }

    seen_batches: list[dict] = []

    def _predict(b: dict, cond_texts: list[str], dev: torch.device) -> torch.Tensor:
        seen_batches.append(b)
        assert "targets" not in b
        assert b["model_inputs"]["text"] == cond_texts == ["", ""]
        return b["model_inputs"]["degraded_waveform"].to(dev)

    opts = GSREvaluationOptions(
        transcript_mode="null",
        compute_pesq=False,
        compute_stoi=False,
        compute_utmos=False,
        compute_asr=False,
    )
    records, _ = evaluate_gsr_model(_predict, [batch], torch.device("cpu"), options=opts)
    assert len(records) == 2
    assert len(seen_batches) == 1


def test_m07_mini_flowse_validates_solver_steps_and_monotonic_schedule() -> None:
    """M07: invalid solver, non-positive steps, negative CFG, or non-monotonic sway must fail."""
    cfg = MiniFlowSEConfig(
        use_text=False,
        use_wavlm=False,
        vocoder_type="hifigan_16k",
        hidden_dim=32,
        depth=1,
        heads=2,
        ff_dim=64,
        time_dim=16,
    )
    model = MiniFlowSE(cfg)
    wav = torch.zeros(1, 2_048)
    obs = torch.ones(1, 2_048, dtype=torch.bool)
    valid = torch.ones(1, 2_048, dtype=torch.bool)

    with pytest.raises(ValueError, match="Unsupported ODE solver"):
        model.sample_mel(wav, obs, valid, nfe_steps=2, solver="rk4")
    with pytest.raises(ValueError, match="positive"):
        model.sample_mel(wav, obs, valid, nfe_steps=0, solver="midpoint")
    with pytest.raises(ValueError, match="non-negative"):
        model.sample_mel(wav, obs, valid, nfe_steps=2, cfg_scale=-0.5)
    with pytest.raises(ValueError, match="Non-monotonic"):
        MiniFlowSE._build_time_schedule(8, torch.device("cpu"), sway_coef=-5.0)


def test_n06_n09_text_metrics_rejects_fractional_boolean_and_zero_counts() -> None:
    """N06 + N09: both aggregate_error_rates and bootstrap reject fractional, bool, and zero denoms."""
    frac_a = {
        "id": "a",
        "word_errors": 1.9,
        "reference_words": 10.2,
        "character_errors": 2,
        "reference_characters": 20,
    }
    frac_b = {
        "id": "a",
        "word_errors": 2.9,
        "reference_words": 10.8,
        "character_errors": 3,
        "reference_characters": 20,
    }
    with pytest.raises(ValueError, match="Fractional"):
        paired_bootstrap_error_reduction([frac_a], [frac_b], seed=1, samples=10)
    with pytest.raises(ValueError, match="Fractional"):
        aggregate_error_rates([frac_a])

    bool_rec = {
        "id": "a",
        "word_errors": True,
        "reference_words": 5,
        "character_errors": 1,
        "reference_characters": 10,
    }
    with pytest.raises(TypeError, match="Boolean"):
        aggregate_error_rates([bool_rec])
    with pytest.raises(TypeError, match="Boolean"):
        paired_bootstrap_error_reduction([bool_rec], [bool_rec], seed=1, samples=10)

    zero_rec = {
        "id": "a",
        "word_errors": 0,
        "reference_words": 0,
        "character_errors": 0,
        "reference_characters": 10,
    }
    with pytest.raises(ValueError, match="Non-positive"):
        aggregate_error_rates([zero_rec])

    # Insertions can produce WER > 1 and must remain valid for integer counts
    ins_rec = {
        "id": "a",
        "word_errors": 7,
        "reference_words": 3,
        "character_errors": 15,
        "reference_characters": 10,
    }
    agg = aggregate_error_rates([ins_rec])
    assert agg["wer"] == pytest.approx(7 / 3)


def test_n07_apply_time_masking_edge_inputs_and_zero_ratio() -> None:
    """N07: ratio=0 keeps all samples observed; invalid shapes/ranges/empty audio raise ValueError."""
    tiny = torch.ones(10, dtype=torch.float32)
    out, obs, meta = apply_time_masking(tiny, 16_000, (0.0, 0.0), (40.0, 80.0), np.random.default_rng(0))
    assert bool(obs.all().item())
    assert torch.equal(out, tiny)
    assert meta["realized_mask_ratio"] == 0.0
    assert meta["num_blocks"] == 0
    assert meta["block_spans_samples"] == []

    # Full erasure ratio=1.0 masks every sample cleanly
    out_full, obs_full, meta_full = apply_time_masking(
        tiny, 16_000, (1.0, 1.0), (1.0, 5.0), np.random.default_rng(0)
    )
    assert not bool(obs_full.any().item())
    assert float(out_full.abs().sum().item()) == 0.0
    assert meta_full["realized_mask_ratio"] == 1.0

    with pytest.raises(ValueError, match="empty"):
        apply_time_masking(torch.empty(0), 16_000, (0.1, 0.2), (40.0, 80.0), np.random.default_rng(0))
    with pytest.raises(ValueError, match="mono"):
        apply_time_masking(torch.ones(2, 16), 16_000, (0.1, 0.2), (40.0, 80.0), np.random.default_rng(0))
    with pytest.raises(ValueError, match="ratio_range"):
        apply_time_masking(tiny, 16_000, (0.5, 0.2), (40.0, 80.0), np.random.default_rng(0))
    with pytest.raises(ValueError, match="ratio_range"):
        apply_time_masking(tiny, 16_000, (float("nan"), 0.2), (40.0, 80.0), np.random.default_rng(0))
    with pytest.raises(ValueError, match="block_ms_range"):
        apply_time_masking(tiny, 16_000, (0.1, 0.2), (80.0, 40.0), np.random.default_rng(0))


def test_n08_apply_time_masking_exact_sample_spans_reconstruct_mask() -> None:
    """N08: block_spans_samples reconstructs the realized boolean mask bit-for-bit."""
    wav = torch.ones(16_000, dtype=torch.float32)
    _, observed, meta = apply_time_masking(
        wav, 16_000, (0.22, 0.32), (150.0, 300.0), np.random.default_rng(7)
    )
    rebuilt = torch.ones_like(observed)
    for start_s, end_s in meta["block_spans_samples"]:
        rebuilt[start_s:end_s] = False
    assert torch.equal(rebuilt, observed)

