from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from speech_restore.data.degradation import (
    BANDWIDTH_CUTOFF_HZ,
    DEFAULT_PROTOCOL,
    SEVERITIES,
    DegradationProtocol,
    choose_severity,
    degrade,
)
from speech_restore.data.diagnostics import summarize_missing_regions, write_waveform_mask_svg
from speech_restore.data.shards import (
    SpeechShardDataset,
    collate_clean_speech_batch,
    collate_speech_batch,
)


def test_clean_collate_pads_waveforms_and_validity() -> None:
    batch = collate_clean_speech_batch(
        [
            {"id": "a", "text": "A", "clean": torch.ones(5)},
            {"id": "b", "text": "B", "clean": torch.ones(3)},
        ]
    )
    assert batch["clean_waveform"].shape == (2, 5)
    assert batch["lengths"].tolist() == [5, 3]
    assert batch["valid_samples"].sum(dim=1).tolist() == [5, 3]


def test_hidden_severity_is_deterministic_and_valid() -> None:
    first = choose_severity("example", epoch=0)
    second = choose_severity("example", epoch=0)
    assert first == second
    assert first in SEVERITIES


def test_default_degradation_is_gilbert_elliott_only() -> None:
    clean = torch.linspace(-0.2, 0.2, DEFAULT_PROTOCOL.sample_rate)
    result = degrade(clean, "example", epoch=0, forced_severity="medium")

    assert result.analysis_metadata["mode"] == "gilbert_elliott_only"
    assert "bandwidth_reduction" not in result.analysis_metadata
    assert result.frequency_observed.all()
    assert torch.equal(result.waveform[result.time_observed], clean[result.time_observed])
    assert torch.count_nonzero(result.waveform[~result.time_observed]) == 0
    assert result.tf_observed.shape == result.spectrogram_ri.shape[:2]


def test_historical_bandwidth_mode_remains_available() -> None:
    clean = torch.linspace(-0.2, 0.2, DEFAULT_PROTOCOL.sample_rate)
    expected_observed_bins = {"mild": 205, "medium": 129, "severe": 103}
    historical = DegradationProtocol(bandwidth_reduction=True)

    for severity, expected_bins in expected_observed_bins.items():
        result = degrade(
            clean, "example", epoch=0, forced_severity=severity, protocol=historical
        )
        assert int(result.frequency_observed.sum()) == expected_bins
        assert (
            result.analysis_metadata["bandwidth_reduction"]["cutoff_hz"]
            == (BANDWIDTH_CUTOFF_HZ[severity])
        )
        assert result.tf_observed.shape == result.spectrogram_ri.shape[:2]


def test_degradation_is_deterministic_and_epoch_conditioned() -> None:
    clean = torch.ones(DEFAULT_PROTOCOL.sample_rate * 4)
    first = degrade(clean, "stable-id", epoch=0, forced_severity="severe")
    repeated = degrade(clean, "stable-id", epoch=0, forced_severity="severe")
    next_epoch = degrade(clean, "stable-id", epoch=1, forced_severity="severe")

    assert torch.equal(first.waveform, repeated.waveform)
    assert torch.equal(first.time_observed, repeated.time_observed)
    assert first.analysis_metadata == repeated.analysis_metadata
    assert not torch.equal(first.time_observed, next_epoch.time_observed)


def test_default_protocol_never_returns_an_empty_corruption() -> None:
    clean = torch.ones(DEFAULT_PROTOCOL.sample_rate)
    for index in range(200):
        result = degrade(clean, f"short-{index}", epoch=0, forced_severity="mild")
        assert (~result.time_observed).any()
        metadata = result.analysis_metadata["gilbert_elliott"]
        assert metadata["lost_packets"] >= 1
        assert metadata["sampling_attempts"] >= 1


def test_nonzero_conditioning_can_be_disabled_for_historical_reproduction() -> None:
    protocol = DegradationProtocol(ensure_at_least_one_lost_packet=False)
    clean = torch.ones(protocol.sample_rate)
    found_empty = False
    for index in range(200):
        result = degrade(
            clean,
            f"historical-{index}",
            epoch=0,
            forced_severity="mild",
            protocol=protocol,
        )
        if result.time_observed.all():
            found_empty = True
            break
    assert found_empty


def test_realized_missing_fraction_matches_mask_and_metadata() -> None:
    clean = torch.ones(DEFAULT_PROTOCOL.sample_rate * 4)
    result = degrade(clean, "missing-fraction", epoch=0, forced_severity="severe")
    missing_fraction = float((~result.time_observed).float().mean())
    packet_loss = result.analysis_metadata["gilbert_elliott"]["realized_loss_rate"]

    assert abs(missing_fraction - packet_loss) < 1e-7
    assert missing_fraction > 0.0


def test_missing_region_summary_measures_contiguous_bursts() -> None:
    observed = torch.tensor(
        [True, False, False, True, False, False, False, True], dtype=torch.bool
    )
    protocol = DegradationProtocol(sample_rate=1_000)
    summary = summarize_missing_regions(observed, protocol)

    assert summary.missing_samples == 5
    assert summary.missing_fraction == 5 / 8
    assert summary.burst_count == 2
    assert summary.burst_lengths_samples == [2, 3]
    assert summary.burst_lengths_ms == [2.0, 3.0]
    assert summary.mean_burst_ms == 2.5
    assert summary.maximum_burst_ms == 3.0


def test_missing_region_summary_handles_no_loss() -> None:
    summary = summarize_missing_regions(torch.ones(100, dtype=torch.bool))
    assert summary.missing_samples == 0
    assert summary.burst_count == 0
    assert summary.mean_burst_ms == 0.0


def test_waveform_mask_svg_marks_missing_regions(tmp_path: Path) -> None:
    clean = torch.linspace(-0.1, 0.1, 100)
    observed = torch.ones(100, dtype=torch.bool)
    observed[20:40] = False
    degraded = clean.clone()
    degraded[~observed] = 0
    output = tmp_path / "diagnostic.svg"

    write_waveform_mask_svg(output, clean, {"test": (degraded, observed)})
    svg = output.read_text(encoding="utf-8")
    assert "Gilbert–Elliott temporal loss diagnostic" in svg
    assert 'class="missing"' in svg
    assert 'class="wave"' in svg


def test_collate_keeps_severity_outside_model_inputs() -> None:
    items = []
    for index, length in enumerate((8_000, 12_000)):
        clean = torch.linspace(-0.1, 0.1, length)
        result = degrade(clean, str(index), epoch=0, forced_severity="medium")
        items.append(
            {
                "id": str(index),
                "text": "hello",
                "clean": clean,
                "corrupted": result.waveform,
                "corrupted_spectrogram": result.spectrogram_ri,
                "time_observed": result.time_observed,
                "frequency_observed": result.frequency_observed,
                "frame_observed": result.frame_observed,
                "tf_observed": result.tf_observed,
                "analysis_metadata": result.analysis_metadata,
            }
        )

    batch = collate_speech_batch(items)
    assert "severity" not in batch["model_inputs"]
    assert batch["model_inputs"]["degraded_waveform"].shape == (2, 12_000)
    assert batch["targets"]["clean_waveform"].shape == (2, 12_000)
    assert not batch["model_inputs"]["valid_samples"][0, 10_000]
    assert not batch["model_inputs"]["time_observed"][0, 10_000]
    assert batch["analysis_metadata"]["degradation"][0]["severity"] == "medium"


def test_dataset_streams_a_tiny_tar_without_extraction(tmp_path: Path) -> None:
    root = tmp_path / "phase2"
    shard_dir = root / "shards"
    manifest_dir = root / "manifests"
    shard_dir.mkdir(parents=True)
    manifest_dir.mkdir()

    waveform = np.sin(np.linspace(0, 20, 3_200, dtype=np.float32)) * 0.1
    buffer = io.BytesIO()
    sf.write(buffer, waveform, DEFAULT_PROTOCOL.sample_rate, format="FLAC", subtype="PCM_16")
    payload = buffer.getvalue()
    member_name = "train/1/1/example.flac"

    shard_path = shard_dir / "train-00000.tar"
    with tarfile.open(shard_path, "w") as archive:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))

    record = {
        "id": "example",
        "text_normalized": "hello",
        "materialized_audio": {
            "member": member_name,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    (manifest_dir / "train.jsonl").write_text(json.dumps(record) + "\n")

    dataset = SpeechShardDataset(root, "train", training=False)
    item = next(iter(dataset))
    assert item["id"] == "example"
    assert item["clean"].shape == (3_200,)
    assert item["corrupted_spectrogram"].shape[-1] == 2
