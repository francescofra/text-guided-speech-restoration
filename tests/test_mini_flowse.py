"""Unit tests for Mini-FlowSE, EnglishPhonemizer, and GSR trainer/checkpointing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from speech_restore.data.gsr_degradation import apply_gsr_degradation, collate_gsr_batch
from speech_restore.models.mini_flowse import MiniFlowSE, MiniFlowSEConfig
from speech_restore.text.g2p import ARPABET_VOCABULARY, EnglishPhonemizer
from speech_restore.training.gsr_trainer import GSRTrainConfig, fit_mini_flowse


class _MockFrozenWavLM(nn.Module):
    def __init__(self, hidden_size: int = 32, num_layers: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv1d(1, hidden_size, kernel_size=320, stride=320)
        self.num_layers = num_layers

    def forward(self, wav: torch.Tensor, attention_mask=None, output_hidden_states=True, return_dict=True):
        feat = self.proj(wav.unsqueeze(1)).transpose(1, 2)  # [B, T_50hz, D]
        states = tuple(feat * (1.0 + 0.05 * i) for i in range(self.num_layers))
        return SimpleNamespace(last_hidden_state=states[-1], hidden_states=states)


class _MockFrozenVocos(nn.Module):
    def __init__(self, hop_length: int = 256, n_mels: int = 100) -> None:
        super().__init__()
        self.hop_length = hop_length
        self.head = nn.ConvTranspose1d(n_mels, 1, kernel_size=hop_length, stride=hop_length)

    def decode(self, mel: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(mel)).squeeze(1)


def _make_dummy_batch(batch_size: int = 2, length: int = 16_000) -> dict:
    items = []
    texts = ["the quick brown fox", "speech restoration with text"]
    for i in range(batch_size):
        t = torch.arange(length, dtype=torch.float32) / 16_000.0
        clean = 0.3 * torch.sin(2 * torch.pi * (300 + 80 * i) * t)
        deg = apply_gsr_degradation(clean, f"ex_{i}", epoch=0, forced_regime="extreme")
        items.append(
            {
                "id": f"ex_{i}",
                "text": texts[i % len(texts)],
                "clean": clean,
                "corrupted": deg.waveform,
                "time_observed": deg.time_observed,
                "regime": deg.regime,
                "analysis_metadata": deg.analysis_metadata,
            }
        )
    return collate_gsr_batch(items)


def test_default_mini_flowse_parameter_budget_within_5_to_20m() -> None:
    cfg_path = (
        Path(__file__).resolve().parents[1] / "configs" / "gsr" / "ablation_3_flowse_text_full.json"
    )
    cfg = MiniFlowSEConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8"))["model"])
    model = MiniFlowSE(cfg, ssl_encoder=None, vocos_model=None)
    params = model.trainable_parameter_count()
    assert 5_000_000 <= params <= 20_000_000, f"Unexpected trainable parameter count: {params:,}"


def test_phonemizer_fallback_encodes_without_unk() -> None:
    phonemizer = EnglishPhonemizer(backend="fallback")
    ids, pad = phonemizer.encode_batch(["hello world", ""])
    assert ids.shape[0] == 2
    assert ids.dtype == torch.long
    assert pad.dtype == torch.bool
    unk_id = ARPABET_VOCABULARY.tokens.index("<unk>")
    null_id = ARPABET_VOCABULARY.tokens.index("<null>")
    assert not bool((ids[0] == unk_id).any())
    assert null_id in ids[1].tolist()


def test_mini_flowse_cfm_loss_gradients_cfg_and_vocos_restore() -> None:
    cfg = MiniFlowSEConfig(
        hidden_dim=48,
        depth=2,
        heads=4,
        ff_dim=96,
        time_dim=32,
        text_layers=1,
        use_text=True,
        use_wavlm=True,
        ssl_dim=32,
        ssl_proj_dim=16,
        ssl_num_layers=4,
        audio_time_mask_prob=1.0,
        text_dropout_prob=0.5,
    )
    ssl = _MockFrozenWavLM(hidden_size=32, num_layers=4)
    vocos = _MockFrozenVocos(hop_length=cfg.vocos_hop_length, n_mels=cfg.n_mels)
    model = MiniFlowSE(cfg, ssl_encoder=ssl, vocos_model=vocos)
    phonemizer = EnglishPhonemizer(backend="fallback")

    batch = _make_dummy_batch(batch_size=2, length=12_000)
    inp = batch["model_inputs"]
    p_ids, p_pad = phonemizer.encode_batch(inp["text"])

    model.train()
    loss_out = model.compute_cfm_loss(
        inp["degraded_waveform"],
        batch["targets"]["clean_waveform"],
        inp["time_observed"],
        inp["valid_samples"],
        phoneme_ids=p_ids,
        phoneme_padding=p_pad,
    )
    assert torch.isfinite(loss_out.total_loss)
    assert loss_out.masked_frame_fraction > 0.0
    loss_out.total_loss.backward()

    # Verify frozen modules received NO gradients and text conditioning received gradients
    assert all(p.grad is None for p in ssl.parameters())
    assert all(p.grad is None for p in vocos.parameters())
    assert model.phoneme_embedding is not None and model.phoneme_embedding.weight.grad is not None
    assert float(model.phoneme_embedding.weight.grad.abs().sum()) > 0.0

    # Verify compact checkpoint excludes frozen modules
    compact = model.trainable_state_dict()
    assert not any(k.startswith(("ssl_encoder.", "vocos.")) for k in compact)
    model.load_trainable_state_dict(compact)

    # Verify CFG ODE sampling and waveform decoding
    model.eval()
    restored_cfg = model.restore_waveform(
        inp["degraded_waveform"],
        inp["time_observed"],
        inp["valid_samples"],
        phoneme_ids=p_ids,
        phoneme_padding=p_pad,
        nfe_steps=3,
        cfg_scale=1.8,
        seed=42,
    )
    assert restored_cfg.restored_waveform.shape == inp["degraded_waveform"].shape
    assert torch.isfinite(restored_cfg.restored_waveform).all()


def test_mini_flowse_audio_only_and_trainer_resume(tmp_path: Path) -> None:
    cfg = MiniFlowSEConfig(
        hidden_dim=32,
        depth=2,
        heads=4,
        ff_dim=64,
        time_dim=32,
        use_text=False,
        use_wavlm=False,
    )
    model = MiniFlowSE(cfg)
    loader = [_make_dummy_batch(batch_size=2, length=8_000)]

    train_cfg = GSRTrainConfig(
        epochs=2,
        learning_rate=1e-3,
        warmup_steps=1,
        grad_accum_steps=1,
        use_amp=False,
        ema_decay=0.9,
    )
    summary = fit_mini_flowse(
        model,
        loader,
        loader,
        output_dir=tmp_path / "run",
        device=torch.device("cpu"),
        train_config=train_cfg,
        estimated_steps_per_epoch=1,
    )
    assert summary["epochs_completed"] == 2
    assert (tmp_path / "run" / "best.pt").is_file()
    assert (tmp_path / "run" / "latest.pt").is_file()
    assert (tmp_path / "run" / "history.json").is_file()


def test_x1_residual_ode_recovers_mel_degraded_when_delta_zero() -> None:
    cfg = MiniFlowSEConfig(
        hidden_dim=32,
        depth=1,
        heads=4,
        ff_dim=64,
        time_dim=32,
        use_text=False,
        use_wavlm=False,
        prediction_type="x1",
    )
    model = MiniFlowSE(cfg)
    with torch.no_grad():
        model.final_proj.weight.zero_()
        model.final_proj.bias.zero_()
    model.eval()

    t = torch.arange(8_000, dtype=torch.float32) / 16_000.0
    wav = (0.3 * torch.sin(2 * torch.pi * 440.0 * t)).unsqueeze(0)
    obs = torch.ones_like(wav, dtype=torch.bool)
    valid = torch.ones_like(wav, dtype=torch.bool)

    pred_mel, deg_mel, _, _ = model.sample_mel(
        wav, obs, valid, nfe_steps=10, cfg_scale=0.0, sway_coef=0.0, solver="midpoint", seed=7
    )
    assert float((pred_mel - deg_mel).abs().mean()) < 1e-2


def test_hifigan_16k_mel_extractor_shape_and_floor() -> None:
    from speech_restore.models.mini_flowse import HiFiGAN16kMelExtractor

    ext = HiFiGAN16kMelExtractor()
    wav = torch.zeros(2, 16_000)
    mel_raw = ext.extract_raw(wav)
    assert mel_raw.shape[0] == 2 and mel_raw.shape[1] == 80
    assert mel_raw.shape[2] == 62  # (16000 + 2*384 - 1024)//256 + 1 == 62
    assert torch.isfinite(mel_raw).all()
    assert abs(float(mel_raw.min()) - float(torch.log(torch.tensor(1e-5)))) < 1e-4


def test_method_a_flowse_16k_ctc_loss_and_bit_exact_observed_composition() -> None:
    cfg = MiniFlowSEConfig(
        vocoder_type="hifigan_16k",
        n_mels=80,
        mel_mean=-6.0,
        mel_std=2.5,
        hidden_dim=48,
        depth=2,
        heads=4,
        ff_dim=96,
        time_dim=32,
        text_layers=1,
        use_text=True,
        use_wavlm=True,
        ssl_dim=32,
        ssl_proj_dim=16,
        ssl_num_layers=4,
        audio_time_mask_prob=1.0,
        text_dropout_prob=0.0,
        masked_loss_weight=4.0,
        ctc_loss_weight=0.25,
        compose_observed_waveform=True,
    )
    ssl = _MockFrozenWavLM(hidden_size=32, num_layers=4)
    vocoder = _MockFrozenVocos(hop_length=cfg.vocos_hop_length, n_mels=80)
    model = MiniFlowSE(cfg, ssl_encoder=ssl, vocoder=vocoder)
    phonemizer = EnglishPhonemizer(backend="fallback")

    batch = _make_dummy_batch(batch_size=2, length=16_000)
    inp = batch["model_inputs"]
    p_ids, p_pad = phonemizer.encode_batch(inp["text"])

    model.train()
    loss_out = model.compute_cfm_loss(
        inp["degraded_waveform"],
        batch["targets"]["clean_waveform"],
        inp["time_observed"],
        inp["valid_samples"],
        phoneme_ids=p_ids,
        phoneme_padding=p_pad,
    )
    assert loss_out.ctc_loss is not None
    assert torch.isfinite(loss_out.ctc_loss)
    assert torch.isfinite(loss_out.total_loss)
    loss_out.total_loss.backward()

    assert model.ctc_head is not None and model.ctc_head.weight.grad is not None
    assert float(model.ctc_head.weight.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in ssl.parameters())
    assert all(p.grad is None for p in vocoder.parameters())

    compact = model.trainable_state_dict()
    model.load_trainable_state_dict(compact)

    model.eval()
    restored = model.restore_waveform(
        inp["degraded_waveform"],
        inp["time_observed"],
        inp["valid_samples"],
        phoneme_ids=p_ids,
        phoneme_padding=p_pad,
        nfe_steps=3,
        cfg_scale=1.5,
        seed=123,
    )
    obs_valid = inp["time_observed"] & inp["valid_samples"]
    obs_max_err = float(
        (restored.restored_waveform[obs_valid] - inp["degraded_waveform"][obs_valid]).abs().max()
    )
    assert obs_max_err == 0.0, f"Expected bit-exact observed samples, got {obs_max_err}"


def test_method_a_inpainting_full_parameter_budget() -> None:
    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "inpainting"
        / "ablation_3_flowse16k_text_ctc_cfg.json"
    )
    cfg = MiniFlowSEConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8"))["model"])
    model = MiniFlowSE(cfg, ssl_encoder=None, vocoder=None)
    params = model.trainable_parameter_count()
    assert 5_000_000 <= params <= 20_000_000, f"Unexpected trainable parameter count: {params:,}"


def test_hifigan_wrapper_strips_symmetric_inference_padding() -> None:
    from speech_restore.models.mini_flowse import HiFiGAN16kVocoderWrapper

    class _PaddedMockHiFiGAN(nn.Module):
        def decode_batch(self, mel: torch.Tensor) -> torch.Tensor:
            # Simulate SpeechBrain inference_padding=5 frames on each side (5*256 = 1280 samples)
            bsz, _, frames = mel.shape
            core = torch.arange(frames * 256, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            pad = torch.full((bsz, 5 * 256), -999.0)
            return torch.cat((pad, core, pad), dim=-1).unsqueeze(1)

    wrapper = HiFiGAN16kVocoderWrapper(_PaddedMockHiFiGAN(), device="cpu", hop_length=256)
    mel = torch.zeros(2, 80, 10)
    wav = wrapper.decode(mel)
    assert wav.shape == (2, 10 * 256)
    assert float(wav[0, 0]) == 0.0
    assert float(wav[0, -1]) == float(10 * 256 - 1)
