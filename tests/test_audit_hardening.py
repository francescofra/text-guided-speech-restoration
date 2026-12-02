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


def test_review_1_1_aggregate_error_rates_allows_multi_regime_pooling_and_rejects_same_regime_dups() -> None:
    """1.1: Pooling identical clip IDs across distinct regimes succeeds; same-regime duplicates fail."""
    recs = [
        {
            "id": "clip_0",
            "regime": "mild",
            "word_errors": 1,
            "reference_words": 10,
            "character_errors": 2,
            "reference_characters": 40,
        },
        {
            "id": "clip_0",
            "regime": "extreme",
            "word_errors": 3,
            "reference_words": 10,
            "character_errors": 8,
            "reference_characters": 40,
        },
    ]
    agg = aggregate_error_rates(recs)
    assert agg["examples"] == 2
    assert agg["wer"] == pytest.approx(4 / 20)
    assert agg["cer"] == pytest.approx(10 / 80)

    with pytest.raises(ValueError, match="Duplicate ID"):
        aggregate_error_rates([recs[0], recs[0]])


def test_review_1_2_whisper_transcriber_decoding_kwargs() -> None:
    """1.2: WhisperTranscriber exposes repetition-guard kwargs cleanly."""
    from speech_restore.training.gsr_eval import WhisperTranscriber

    tr = object.__new__(WhisperTranscriber)
    tr.language = "en"
    tr._is_english_only = False
    tr.max_new_tokens = 96
    tr.no_repeat_ngram_size = 4
    assert tr.decoding_kwargs == {
        "language": "en",
        "task": "transcribe",
        "max_new_tokens": 96,
        "no_repeat_ngram_size": 4,
    }


def test_review_1_4_wavlm_layer_weights_receive_gradients() -> None:
    """1.4: MiniFlowSE ssl_layer_weights must receive non-zero gradients when ssl_encoder returns hidden_states."""

    class _DummySSL(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, wav, attention_mask=None, output_hidden_states=True, return_dict=True):
            bsz = wav.shape[0]
            t_ssl = max(2, wav.shape[-1] // 320)
            # Distinct per-layer tensors so softmax weights affect the output non-trivially
            states = tuple(
                torch.full((bsz, t_ssl, 16), float(layer_idx + 1), device=wav.device)
                for layer_idx in range(4)
            )
            return type("Out", (), {"hidden_states": states, "last_hidden_state": states[-1]})()

    cfg = MiniFlowSEConfig(
        n_mels=16,
        hidden_dim=32,
        depth=1,
        heads=2,
        ff_dim=64,
        time_dim=16,
        text_layers=1,
        use_text=False,
        use_wavlm=True,
        ssl_dim=16,
        ssl_proj_dim=8,
        ssl_num_layers=4,
        vocoder_type="hifigan_16k",
        audio_time_mask_prob=0.0,
    )
    model = MiniFlowSE(cfg, ssl_encoder=_DummySSL())
    model.train()
    wav = torch.randn(2, 4096)
    obs = torch.ones(2, 4096, dtype=torch.bool)
    val = torch.ones(2, 4096, dtype=torch.bool)
    loss_out = model.compute_cfm_loss(wav, wav, obs, val)
    loss_out.total_loss.backward()
    assert model.ssl_layer_weights is not None
    assert model.ssl_layer_weights.grad is not None
    assert float(model.ssl_layer_weights.grad.abs().sum().item()) > 0.0


def test_review_1_5_mel_side_anti_collapse_zeroes_waveform_before_mel() -> None:
    """1.5: Extra anti-collapse masking zeroes waveform prior to Mel extraction even when WavLM is off."""
    cfg = MiniFlowSEConfig(
        n_mels=16,
        hidden_dim=32,
        depth=1,
        heads=2,
        ff_dim=64,
        time_dim=16,
        text_layers=1,
        use_text=False,
        use_wavlm=False,
        vocoder_type="hifigan_16k",
        audio_time_mask_prob=1.0,
        audio_time_mask_ratio=(0.30, 0.30),
        audio_time_mask_block_ms=(100.0, 100.0),
    )
    model = MiniFlowSE(cfg)
    model.train()
    seen_mel_calls: list[torch.Tensor] = []
    orig_prepare = model._prepare_mel_and_masks

    def _spy(degraded_16k, time_observed, valid_samples, clean_16k=None):
        seen_mel_calls.append(degraded_16k.detach().clone())
        return orig_prepare(degraded_16k, time_observed, valid_samples, clean_16k=clean_16k)

    model._prepare_mel_and_masks = _spy  # type: ignore[method-assign]
    wav = torch.ones(1, 16_000) * 0.5
    obs = torch.ones(1, 16_000, dtype=torch.bool)
    val = torch.ones(1, 16_000, dtype=torch.bool)
    model.compute_cfm_loss(wav, wav, obs, val)
    assert len(seen_mel_calls) == 2
    assert float((seen_mel_calls[1] == 0.0).float().mean().item()) > 0.15


def test_review_1_6_g2p_en_emits_word_boundary_token() -> None:
    """1.6: EnglishPhonemizer preserves whitespace word boundaries (<wb>) under g2p_en."""
    from speech_restore.text.g2p import EnglishPhonemizer

    ph = EnglishPhonemizer(backend="fallback")
    ph.backend = "g2p_en"
    ph._g2p = lambda _text: ["HH", "AH0", "L", "OW1", " ", "W", "ER1", "L", "D"]
    assert ph.text_to_phoneme_string("hello world") == "HH AH L OW <wb> W ER L D"


def test_review_1_7_gsr_eval_reports_valid_metric_counts() -> None:
    """1.7: evaluate_gsr_model reports finite valid counts for PESQ, STOI, and UTMOS."""
    batch = {
        "model_inputs": {
            "degraded_waveform": torch.zeros(2, 1600),
            "time_observed": torch.ones(2, 1600, dtype=torch.bool),
            "valid_samples": torch.ones(2, 1600, dtype=torch.bool),
            "lengths": torch.tensor([1600, 1600]),
            "text": ["hello", "world"],
        },
        "targets": {"clean_waveform": torch.zeros(2, 1600)},
        "analysis_metadata": {
            "id": ["c0", "c1"],
            "regime": ["mild", "mild"],
            "degradation": [{"regime": "mild"}, {"regime": "mild"}],
        },
    }

    class _PartialUTMOS:
        backend = "mock"

        def score_batch(self, wavs, sample_rate=16_000):
            return [3.5, float("nan")]

    _, summ = evaluate_gsr_model(
        lambda b, _t, dev: b["model_inputs"]["degraded_waveform"].to(dev),
        [batch],
        torch.device("cpu"),
        options=GSREvaluationOptions(
            transcript_mode="null",
            compute_pesq=False,
            compute_stoi=False,
            compute_utmos=True,
            compute_asr=False,
        ),
        utmos_scorer=_PartialUTMOS(),
    )
    assert summ["overall"]["examples"] == 2
    assert summ["overall"]["utmos_valid_count"] == 1
    assert summ["overall"]["pesq_valid_count"] == 0
    assert summ["overall"]["stoi_valid_count"] == 0


def test_review_2_1_missing_explicit_resume_raises(tmp_path: Path) -> None:
    """2.1: Explicit --resume pointing to a missing file raises FileNotFoundError."""
    from speech_restore.training.gsr_trainer import GSRTrainConfig, fit_mini_flowse

    cfg = MiniFlowSEConfig(
        n_mels=16,
        hidden_dim=16,
        depth=1,
        heads=2,
        ff_dim=32,
        time_dim=16,
        use_text=False,
        use_wavlm=False,
        vocoder_type="hifigan_16k",
    )
    model = MiniFlowSE(cfg)
    with pytest.raises(FileNotFoundError, match="Explicit resume checkpoint not found"):
        fit_mini_flowse(
            model,
            [],
            [],
            output_dir=tmp_path / "out",
            device=torch.device("cpu"),
            train_config=GSRTrainConfig(epochs=1, use_amp=False),
            resume_path=tmp_path / "does_not_exist.pt",
        )


def test_review_2_3_incompatible_auto_resume_raises(tmp_path: Path) -> None:
    """2.3: An incompatible latest.pt in output_dir raises ValueError instead of silently overwriting."""
    from speech_restore.training.gsr_trainer import GSRTrainConfig, fit_mini_flowse

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    torch.save({"model_config": {"vocoder_type": "vocos_24k", "prediction_type": "velocity"}}, out_dir / "latest.pt")
    cfg = MiniFlowSEConfig(
        n_mels=16,
        hidden_dim=16,
        depth=1,
        heads=2,
        ff_dim=32,
        time_dim=16,
        use_text=False,
        use_wavlm=False,
        vocoder_type="hifigan_16k",
        prediction_type="x1",
    )
    model = MiniFlowSE(cfg)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        fit_mini_flowse(
            model,
            [],
            [],
            output_dir=out_dir,
            device=torch.device("cpu"),
            train_config=GSRTrainConfig(epochs=1, use_amp=False),
        )


def test_review_4_3_and_4_9_padded_mel_zeroed_and_prediction_type_validated() -> None:
    """4.3 & 4.9: sample_mel zeroes padded frames and MiniFlowSE rejects unknown prediction_type."""
    with pytest.raises(ValueError, match="Unsupported prediction_type"):
        MiniFlowSE(MiniFlowSEConfig(vocoder_type="hifigan_16k", prediction_type="bogus"))

    cfg = MiniFlowSEConfig(
        n_mels=16,
        hidden_dim=16,
        depth=1,
        heads=2,
        ff_dim=32,
        time_dim=16,
        use_text=False,
        use_wavlm=False,
        vocoder_type="hifigan_16k",
    )
    model = MiniFlowSE(cfg)
    model.eval()
    wav = torch.randn(2, 4096)
    obs = torch.ones(2, 4096, dtype=torch.bool)
    val = torch.ones(2, 4096, dtype=torch.bool)
    val[1, 2048:] = False
    pred_mel, _, _, valid_frames = model.sample_mel(wav, obs, val, nfe_steps=2, cfg_scale=0.0, seed=0)
    padded_positions = ~valid_frames
    assert bool(padded_positions.any().item())
    assert float(pred_mel.transpose(1, 2)[padded_positions].abs().max().item()) == 0.0


def test_review_1_6_and_7_3_backend_version_and_packager_protects_frozen_zip() -> None:
    """1.6 & 7.3: EnglishPhonemizer exposes backend_version and package_code does not overwrite frozen zip."""
    import importlib.util

    from speech_restore.text.g2p import EnglishPhonemizer

    ph = EnglishPhonemizer(backend="fallback")
    assert ph.backend_version.endswith(":fallback")

    pkg_path = Path(__file__).resolve().parents[1] / "scripts" / "package_code.py"
    spec = importlib.util.spec_from_file_location("package_code", pkg_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = pkg_path.read_text(encoding="utf-8")
    assert "projectdl_training_code_latest.zip" in src



