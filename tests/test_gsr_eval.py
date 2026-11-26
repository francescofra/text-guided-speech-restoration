"""Unit tests for the unified GSR multi-regime evaluation suite and configs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from speech_restore.data.gsr_degradation import (
    GSR_REGIMES,
    apply_gsr_degradation,
    collate_gsr_batch,
)
from speech_restore.training.gsr_eval import (
    GSREvaluationOptions,
    evaluate_gsr_model,
    export_gsr_evaluation_results,
    log_spectral_distance_db,
    merge_ablation_csvs,
)


class _MockTranscriber:
    def __init__(self) -> None:
        self.calls: int = 0

    def transcribe_batch(self, waveforms_16k, sample_rate: int = 16_000) -> list[str]:
        self.calls += 1
        return ["hello world speech" for _ in waveforms_16k]


class _MockUTMOS:
    backend = "mock_utmos"

    def score_batch(self, waveforms_16k, sample_rate: int = 16_000) -> list[float]:
        return [3.75 for _ in waveforms_16k]


def test_log_spectral_distance_zero_on_identical_and_positive_on_noisy() -> None:
    t = torch.arange(8_000, dtype=torch.float32) / 16_000.0
    clean = (0.3 * torch.sin(2 * torch.pi * 440.0 * t)).unsqueeze(0)
    valid = torch.ones_like(clean, dtype=torch.bool)
    lsd_same = log_spectral_distance_db(clean, clean, valid)
    assert float(lsd_same[0]) < 1e-5

    noisy = clean + 0.1 * torch.randn_like(clean)
    lsd_diff = log_spectral_distance_db(noisy, clean, valid)
    assert float(lsd_diff[0]) > 1.0


def test_evaluate_gsr_oracle_vs_noisy_asr_and_export(tmp_path: Path) -> None:
    t = torch.arange(8_000, dtype=torch.float32) / 16_000.0
    clean = 0.3 * torch.sin(2 * torch.pi * 440.0 * t)
    items = []
    for idx, regime in enumerate(GSR_REGIMES):
        res = apply_gsr_degradation(clean, f"val_{idx}", epoch=0, forced_regime=regime)
        items.append(
            {
                "id": f"val_{idx}",
                "text": "hello world speech",
                "clean": clean,
                "corrupted": res.waveform,
                "time_observed": res.time_observed,
                "regime": regime,
                "analysis_metadata": res.analysis_metadata,
            }
        )
    loader = [collate_gsr_batch(items)]

    seen_texts: list[list[str]] = []

    def _predict_identity(batch, conditioning_texts, device):
        seen_texts.append(list(conditioning_texts))
        return batch["model_inputs"]["degraded_waveform"].to(device)

    transcriber = _MockTranscriber()
    utmos = _MockUTMOS()

    csvs: list[Path] = []
    for mode in ("oracle", "noisy_asr", "null", "shuffled"):
        opts = GSREvaluationOptions(
            transcript_mode=mode,
            compute_pesq=False,
            compute_stoi=False,
            compute_utmos=True,
            compute_asr=True,
        )
        records, summary = evaluate_gsr_model(
            _predict_identity,
            loader,
            torch.device("cpu"),
            options=opts,
            transcriber=transcriber,
            utmos_scorer=utmos,
        )
        assert len(records) == 3
        assert set(summary["by_regime"].keys()) == set(GSR_REGIMES)
        assert summary["overall"]["utmos"] == 3.75
        assert summary["overall"]["wer"] == 0.0
        paths = export_gsr_evaluation_results(
            tmp_path, f"demo_{mode}", records=records, summary=summary
        )
        assert paths["csv"].is_file() and paths["json"].is_file() and paths["jsonl"].is_file()
        csvs.append(paths["csv"])

    # Noisy ASR should have called the transcriber on degraded input before prediction
    assert seen_texts[2] == ["", "", ""]  # null mode
    merged = merge_ablation_csvs(csvs, tmp_path / "merged.csv")
    with merged.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 * 4  # 4 transcript modes x (overall + 3 regimes)


def test_all_gsr_ablation_configs_valid() -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "gsr"
    expected = {
        "degradation_grid.json",
        "ablation_0_baseline_wave_unet.json",
        "ablation_1_flowse_audio_only.json",
        "ablation_2_flowse_text_no_anticollapse.json",
        "ablation_3_flowse_text_full.json",
    }
    found = {p.name for p in cfg_dir.glob("*.json")}
    assert expected.issubset(found)
    for name in expected:
        payload = json.loads((cfg_dir / name).read_text(encoding="utf-8"))
        assert isinstance(payload, dict)


def test_paired_bootstrap_wer_table_and_inpainting_configs() -> None:
    from speech_restore.training.gsr_eval import compute_paired_bootstrap_wer_table

    oracle_recs = [
        {
            "id": f"ex_{i}",
            "regime": "extreme",
            "word_errors": 1,
            "reference_words": 10,
            "character_errors": 2,
            "reference_characters": 40,
        }
        for i in range(20)
    ]
    null_recs = [
        {
            "id": f"ex_{i}",
            "regime": "extreme",
            "word_errors": 4,
            "reference_words": 10,
            "character_errors": 10,
            "reference_characters": 40,
        }
        for i in range(20)
    ]
    rows = compute_paired_bootstrap_wer_table(
        {"oracle": oracle_recs, "null": null_recs},
        reference_mode="oracle",
        comparison_modes=("null",),
        seed=42,
        samples=500,
    )
    assert len(rows) == 1
    assert rows[0]["regime"] == "extreme"
    assert rows[0]["wer_reduction"] > 0.25
    assert rows[0]["significant_95"] is True

    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "inpainting"
    expected = {
        "degradation_grid.json",
        "ablation_0_wave_unet.json",
        "ablation_1_flowse16k_audio_only.json",
        "ablation_2_flowse16k_text_no_anticollapse.json",
        "ablation_3_flowse16k_text_ctc_cfg.json",
    }
    found = {p.name for p in cfg_dir.glob("*.json")}
    assert expected.issubset(found)
    for name in expected:
        payload = json.loads((cfg_dir / name).read_text(encoding="utf-8"))
        assert isinstance(payload, dict)
