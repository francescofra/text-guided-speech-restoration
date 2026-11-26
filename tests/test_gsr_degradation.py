"""Unit tests for the 3-regime GSR degradation grid and dataset loader."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from speech_restore.data.gsr_degradation import (
    DEFAULT_GSR_CONFIG,
    GSR_REGIMES,
    GSRDegradationConfig,
    GSRSpeechShardDataset,
    apply_gsr_degradation,
    apply_lowpass_filter,
    collate_gsr_batch,
)


def _sine_wave(seconds: float = 2.0, sample_rate: int = 16_000) -> torch.Tensor:
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float32) / sample_rate
    return 0.4 * torch.sin(2 * torch.pi * 440.0 * t) + 0.2 * torch.sin(2 * torch.pi * 6000.0 * t)


def test_gsr_regimes_deterministic_and_distinct() -> None:
    clean = _sine_wave(2.5)
    r1 = apply_gsr_degradation(clean, "utt-001", epoch=0, forced_regime="mild")
    r2 = apply_gsr_degradation(clean, "utt-001", epoch=0, forced_regime="mild")
    assert torch.allclose(r1.waveform, r2.waveform)
    assert torch.equal(r1.time_observed, r2.time_observed)
    assert bool(r1.time_observed.all())
    assert "reverb" in r1.analysis_metadata
    assert 5.0 <= float(r1.analysis_metadata["noise"]["snr_db"]) <= 15.0  # type: ignore[index]

    r_sev = apply_gsr_degradation(clean, "utt-001", epoch=0, forced_regime="severe")
    assert bool(r_sev.time_observed.all())
    assert -5.0 <= float(r_sev.analysis_metadata["noise"]["snr_db"]) <= 0.0  # type: ignore[index]
    assert "lowpass" in r_sev.analysis_metadata
    assert "clipping" in r_sev.analysis_metadata

    r_ext = apply_gsr_degradation(clean, "utt-001", epoch=0, forced_regime="extreme")
    missing_frac = float((~r_ext.time_observed).float().mean().item())
    assert 0.15 <= missing_frac <= 0.45
    assert bool((r_ext.waveform[~r_ext.time_observed] == 0.0).all())
    assert int(r_ext.analysis_metadata["time_masking"]["num_blocks"]) >= 1  # type: ignore[index]


def test_lowpass_filter_attenuates_high_frequencies() -> None:
    clean = _sine_wave(1.0)
    filtered, _ = apply_lowpass_filter(clean, 16_000, cutoff_hz=4_000.0)
    freqs = torch.fft.rfftfreq(clean.numel(), d=1.0 / 16_000.0)
    before_hi = torch.fft.rfft(clean)[freqs > 5_000.0].abs().mean()
    after_hi = torch.fft.rfft(filtered)[freqs > 5_000.0].abs().mean()
    assert after_hi < before_hi * 0.05


def test_gsr_config_json_roundtrip() -> None:
    grid_path = Path(__file__).resolve().parents[1] / "configs" / "gsr" / "degradation_grid.json"
    cfg = GSRDegradationConfig.from_dict(json.loads(grid_path.read_text(encoding="utf-8")))
    assert cfg.sample_rate == 16_000
    assert cfg.mild.snr_db_range == (5.0, 15.0)
    assert cfg.severe.lowpass_cutoff_hz == 4_000.0
    assert cfg.extreme.time_mask_ratio_range == (0.20, 0.30)
    assert cfg.extreme.time_mask_block_ms_range == (100.0, 300.0)


def test_gsr_shard_dataset_and_collate(tmp_path: Path) -> None:
    import hashlib

    manifests_dir = tmp_path / "manifests"
    shards_dir = tmp_path / "shards"
    manifests_dir.mkdir()
    shards_dir.mkdir()

    shard_path = shards_dir / "validation-000.tar"
    rows = []
    with tarfile.open(shard_path, "w") as tar:
        for idx, dur in enumerate((1.2, 1.8)):
            wav = _sine_wave(dur).numpy().astype(np.float32)
            buf = io.BytesIO()
            sf.write(buf, wav, 16_000, format="FLAC")
            raw = buf.getvalue()
            member = f"utt_{idx}.flac"
            info = tarfile.TarInfo(name=member)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
            rows.append(
                {
                    "id": f"utt_{idx}",
                    "text_normalized": "hello world speech restoration",
                    "materialized_audio": {
                        "member": member,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    },
                }
            )
    (manifests_dir / "validation.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    for regime in GSR_REGIMES:
        ds = GSRSpeechShardDataset(
            tmp_path,
            "validation",
            training=False,
            gsr_config=DEFAULT_GSR_CONFIG,
            forced_regime=regime,
        )
        items = list(ds)
        assert len(items) == 2
        assert all(item["regime"] == regime for item in items)
        batch = collate_gsr_batch(items)
        assert batch["model_inputs"]["degraded_waveform"].shape == batch["targets"]["clean_waveform"].shape
        assert batch["analysis_metadata"]["regime"] == [regime, regime]


def test_gsr_unpacked_directory_shards(tmp_path: Path) -> None:
    import hashlib

    manifests_dir = tmp_path / "manifests"
    shard_dir = tmp_path / "shards" / "train-00000"
    manifests_dir.mkdir()
    shard_dir.mkdir(parents=True)

    rows = []
    for idx in range(2):
        wav = _sine_wave(1.5).numpy().astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, wav, 16_000, format="FLAC")
        raw = buf.getvalue()
        member = f"spk0/utt_{idx}.flac"
        out_file = shard_dir / member
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(raw)
        rows.append(
            {
                "id": f"utt_{idx}",
                "text_normalized": "unpacked kaggle shard test",
                "materialized_audio": {
                    "shard": "train-00000.tar",
                    "member": member,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                },
            }
        )
    (manifests_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    ds = GSRSpeechShardDataset(
        tmp_path,
        "train",
        training=True,
        shuffle_buffer=1,
        gsr_config=DEFAULT_GSR_CONFIG,
        forced_regime="extreme",
    )
    items = list(ds)
    assert len(items) == 2
    assert all(item["regime"] == "extreme" for item in items)


def test_clean_inpainting_grid_zero_noise_and_medium_regime() -> None:
    grid_path = Path(__file__).resolve().parents[1] / "configs" / "inpainting" / "degradation_grid.json"
    cfg = GSRDegradationConfig.from_dict(json.loads(grid_path.read_text(encoding="utf-8")))
    assert cfg.regime_names == ("mild", "medium", "extreme")
    clean = _sine_wave(3.0)

    ratios: dict[str, float] = {}
    for regime in cfg.regime_names:
        res = apply_gsr_degradation(clean, "utt-clean-01", epoch=0, forced_regime=regime, config=cfg)
        assert res.regime == regime
        assert res.analysis_metadata["noise"] is None
        # Observed samples must be bit-for-bit identical to clean audio
        assert torch.equal(res.waveform[res.time_observed], clean[res.time_observed])
        # Missing samples must be exact zero
        assert bool((res.waveform[~res.time_observed] == 0.0).all())
        ratios[regime] = float((~res.time_observed).float().mean().item())

    assert ratios["mild"] < ratios["medium"] < ratios["extreme"]


def test_gsr_ram_cache_and_prefixed_shard_name(tmp_path: Path) -> None:
    import hashlib

    manifests_dir = tmp_path / "manifests"
    shard_dir = tmp_path / "shards" / "train-00000"
    manifests_dir.mkdir()
    shard_dir.mkdir(parents=True)

    rows = []
    for idx in range(3):
        wav = _sine_wave(1.0).numpy().astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, wav, 16_000, format="FLAC")
        raw = buf.getvalue()
        member = f"spk0/utt_{idx}.flac"
        out_file = shard_dir / member
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(raw)
        rows.append(
            {
                "id": f"utt_{idx}",
                "text_normalized": f"cached speech clip {idx}",
                "materialized_audio": {
                    "shard": "shards/train-00000.tar",
                    "member": member,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                },
            }
        )
    (manifests_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    ds = GSRSpeechShardDataset(
        tmp_path,
        "train",
        training=True,
        gsr_config=DEFAULT_GSR_CONFIG,
        forced_regime="extreme",
        verify_audio_hash=False,
        cache_in_memory=True,
    )
    assert "train-00000" in ds._records_by_shard_stem
    assert ds._cached_items is not None and len(ds._cached_items) == 3

    # Verify epoch-dependent shuffling and iteration directly from RAM without disk access
    for f in shard_dir.rglob("*.flac"):
        f.unlink()
    ds.set_epoch(0)
    ep0 = list(ds)
    ds.set_epoch(1)
    ep1 = list(ds)
    assert len(ep0) == 3 and len(ep1) == 3
    assert {x["id"] for x in ep0} == {"utt_0", "utt_1", "utt_2"}
