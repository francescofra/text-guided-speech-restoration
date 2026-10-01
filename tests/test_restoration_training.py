import json
from pathlib import Path

import torch

from speech_restore.data import deterministic_subset_ids
from speech_restore.losses import WaveformRestorationLoss
from speech_restore.models import WaveformInpaintingNetwork
from speech_restore.training import (
    evaluate_paired_restoration,
    evaluate_restoration,
    paired_bootstrap_missing_l1,
    train_restoration_epoch,
)


def test_deterministic_subset_is_order_independent(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    records = [{"id": f"id-{index}"} for index in range(10)]
    path = manifests / "train.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    first = deterministic_subset_ids(tmp_path, "train", 4, seed=17)
    path.write_text("\n".join(json.dumps(record) for record in reversed(records)) + "\n")
    second = deterministic_subset_ids(tmp_path, "train", 4, seed=17)
    assert first == second
    assert len(first) == len(set(first)) == 4


def tiny_batch() -> dict[str, object]:
    torch.manual_seed(21)
    clean = torch.randn(2, 3_200).tanh()
    lengths = torch.tensor([3_200, 2_800])
    valid = torch.arange(3_200)[None, :] < lengths[:, None]
    observed = valid.clone()
    observed[0, 800:1_440] = False
    observed[1, 1_200:1_840] = False
    degraded = clean.masked_fill(~observed, 0).masked_fill(~valid, 0)
    return {
        "model_inputs": {
            "degraded_waveform": degraded,
            "time_observed": observed,
            "valid_samples": valid,
            "lengths": lengths,
            "text": ["one", "two"],
        },
        "targets": {"clean_waveform": clean},
        "analysis_metadata": {
            "id": ["one", "two"],
            "degradation": [{"severity": "mild"}, {"severity": "severe"}],
        },
    }


def tiny_model() -> WaveformInpaintingNetwork:
    return WaveformInpaintingNetwork(
        base_channels=2,
        latent_dim=4,
        strides=(2, 4, 5, 8),
        context_dilations=(1,),
    )


def test_evaluation_reports_copy_baseline_and_severities() -> None:
    criterion = WaveformRestorationLoss(fft_sizes=(256,))
    metrics = evaluate_restoration(None, [tiny_batch()], criterion, torch.device("cpu"))
    assert metrics["overall"]["examples"] == 2
    assert metrics["overall"]["missing_l1"] > 0
    assert metrics["overall"]["observed_max_error"] == 0
    assert set(metrics["by_severity"]) == {"mild", "severe"}


def test_training_epoch_updates_waveform_restorer() -> None:
    model = tiny_model()
    criterion = WaveformRestorationLoss(fft_sizes=(256,))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    before = model.backbone.input.weight.detach().clone()
    metrics = train_restoration_epoch(
        model,
        [tiny_batch()],
        criterion,
        optimizer,
        scaler,
        torch.device("cpu"),
        gradient_clip_norm=5.0,
        use_amp=False,
    )
    assert metrics["total_loss"] > 0
    assert not torch.equal(before, model.backbone.input.weight)


def test_paired_evaluation_and_bootstrap_are_deterministic() -> None:
    batch = tiny_batch()
    model = tiny_model()
    records = evaluate_paired_restoration(model, [batch], torch.device("cpu"))
    assert [record["id"] for record in records] == ["one", "two"]
    assert {record["severity"] for record in records} == {"mild", "severe"}
    assert all(float(record["copy_missing_l1"]) > 0 for record in records)
    first = paired_bootstrap_missing_l1(records, seed=31, samples=100)
    second = paired_bootstrap_missing_l1(records, seed=31, samples=100)
    assert first == second
    assert first["examples"] == 2
    assert len(first["relative_improvement_ci95"]) == 2


def test_bootstrap_detects_consistent_improvement() -> None:
    records = [
        {
            "copy_missing_l1": 0.10,
            "model_missing_l1": 0.08,
        }
        for _ in range(12)
    ]
    result = paired_bootstrap_missing_l1(records, seed=7, samples=100)
    assert abs(float(result["relative_improvement"]) - 0.20) < 1e-12
    assert float(result["relative_improvement_ci95"][0]) > 0
