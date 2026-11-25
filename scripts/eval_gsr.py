"""Unified CLI evaluation entrypoint across 3 GSR regimes and transcript modes.

Evaluates either:
- the preserved ``WaveUNetInpaintingNetwork`` baseline (``ablation_0``), or
- any trained ``MiniFlowSE`` checkpoint (``ablation_1..3``),

across ``mild``, ``severe``, and ``extreme`` regimes, computing WER/CER
(Whisper-base/small), UTMOS, LSD (dB), PESQ, STOI, and SI-SDR, and exporting
per-example JSONL, summary JSON, and report-ready CSV tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from speech_restore.data.gsr_degradation import (
    DEFAULT_GSR_CONFIG,
    GSR_REGIMES,
    GSRDegradationConfig,
    GSRRegime,
    GSRSpeechShardDataset,
    collate_gsr_batch,
)
from speech_restore.data.shards import deterministic_subset_ids
from speech_restore.models.mini_flowse import (
    MiniFlowSE,
    MiniFlowSEConfig,
    load_frozen_vocos,
    load_frozen_wavlm,
)
from speech_restore.models.waveform_restoration import WaveUNetInpaintingNetwork
from speech_restore.text.g2p import EnglishPhonemizer
from speech_restore.training.gsr_eval import (
    GSREvaluationOptions,
    UTMOSScorer,
    WhisperTranscriber,
    evaluate_gsr_model,
    export_gsr_evaluation_results,
    merge_ablation_csvs,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified multi-regime GSR evaluation suite.")
    parser.add_argument("--config", type=Path, required=True, help="Path to ablation JSON config.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing manifests/ and shards/.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint (.pt).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for CSV/JSON outputs.")
    parser.add_argument("--split", type=str, default="validation", choices=("validation", "test"))
    parser.add_argument("--num-examples", type=int, default=None, help="Optional subset size override.")
    parser.add_argument("--whisper-model", type=str, default=None, help="e.g. openai/whisper-base or openai/whisper-small.")
    parser.add_argument("--cfg-scale", type=float, default=None, help="Optional CFG scale override.")
    parser.add_argument("--nfe-steps", type=int, default=None, help="Optional ODE step count override.")
    parser.add_argument("--skip-asr", action="store_true", help="Skip Whisper WER evaluation.")
    parser.add_argument("--skip-utmos", action="store_true", help="Skip UTMOS evaluation.")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _build_predict_fn(
    cfg: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
    *,
    cfg_scale_override: float | None = None,
    nfe_steps_override: int | None = None,
):
    arch = cfg["architecture"]
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if arch == "wave_unet_baseline":
        mcfg = cfg["model"]
        model = WaveUNetInpaintingNetwork(
            base_channels=int(mcfg["base_channels"]),
            levels=int(mcfg["levels"]),
            block_dilations=tuple(mcfg["block_dilations"]),
            context_dilations=tuple(mcfg["context_dilations"]),
        ).to(device)
        state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict(state)
        model.eval()

        @torch.no_grad()
        def _predict_wave_unet(batch: dict[str, Any], _texts: list[str], dev: torch.device) -> torch.Tensor:
            inp = batch["model_inputs"]
            return model(
                inp["degraded_waveform"].to(dev),
                inp["time_observed"].to(dev),
                inp["valid_samples"].to(dev),
                inp["lengths"].to(dev),
            ).restored_waveform

        return _predict_wave_unet

    if arch == "mini_flowse":
        model_cfg = MiniFlowSEConfig.from_dict(ckpt.get("model_config", cfg["model"]))
        ssl_encoder = (
            load_frozen_wavlm(
                model_cfg.wavlm_model_id,
                device=device,
                dtype=torch.float16 if device.type == "cuda" else torch.float32,
            )
            if model_cfg.use_wavlm
            else None
        )
        vocos = load_frozen_vocos(model_cfg.vocos_model_id, device=device)
        model = MiniFlowSE(model_cfg, ssl_encoder=ssl_encoder, vocos_model=vocos).to(device)
        model.load_trainable_state_dict(ckpt["trainable_state_dict"])
        model.eval()

        phonemizer = (
            EnglishPhonemizer(backend=str(cfg.get("phonemizer_backend", "auto")))
            if model_cfg.use_text
            else None
        )
        eval_cfg = cfg.get("eval", {})
        nfe_steps = int(nfe_steps_override or eval_cfg.get("nfe_steps", 8))
        cfg_scale = float(
            cfg_scale_override if cfg_scale_override is not None else eval_cfg.get("cfg_scale", 1.5)
        )
        sway_coef = float(eval_cfg.get("sway_coef", -1.0))
        solver = str(eval_cfg.get("solver", "midpoint"))
        seed = int(cfg["data"].get("seed", 20_260_829))

        @torch.no_grad()
        def _predict_flowse(batch: dict[str, Any], texts: list[str], dev: torch.device) -> torch.Tensor:
            inp = batch["model_inputs"]
            p_ids, p_pad = (None, None)
            effective_cfg = cfg_scale
            if model_cfg.use_text and phonemizer is not None:
                p_ids, p_pad = phonemizer.encode_batch(texts)
                p_ids = p_ids.to(dev)
                p_pad = p_pad.to(dev)
                if all(not t.strip() for t in texts):
                    effective_cfg = 0.0
            return model.restore_waveform(
                inp["degraded_waveform"].to(dev),
                inp["time_observed"].to(dev),
                inp["valid_samples"].to(dev),
                phoneme_ids=p_ids,
                phoneme_padding=p_pad,
                nfe_steps=nfe_steps,
                cfg_scale=effective_cfg,
                sway_coef=sway_coef,
                solver=solver,
                seed=seed,
            ).restored_waveform

        return _predict_flowse

    raise ValueError(f"Unsupported architecture in config: {arch!r}")


def main() -> None:
    args = parse_args()
    cfg = _load_json(args.config)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    grid_cfg_path = cfg.get("degradation_grid_config")
    if grid_cfg_path:
        resolved = Path(grid_cfg_path)
        if not resolved.is_file():
            resolved = REPO_ROOT / grid_cfg_path
        gsr_config = GSRDegradationConfig.from_dict(_load_json(resolved))
    else:
        gsr_config = DEFAULT_GSR_CONFIG

    data_cfg = cfg["data"]
    eval_cfg = cfg.get("eval", {})
    seed = int(data_cfg.get("seed", gsr_config.seed))
    num_examples = int(args.num_examples or data_cfg.get("validation_examples", 600))
    batch_size = int(data_cfg.get("eval_batch_size", data_cfg.get("batch_size", 8)))
    num_workers = int(data_cfg.get("num_workers", 2))
    subset_ids = (
        deterministic_subset_ids(args.data_root, args.split, num_examples, seed=seed)
        if num_examples > 0
        else None
    )

    predict_fn = _build_predict_fn(
        cfg,
        args.checkpoint,
        device,
        cfg_scale_override=args.cfg_scale,
        nfe_steps_override=args.nfe_steps,
    )

    transcript_modes = list(eval_cfg.get("transcript_modes", ["oracle"]))
    need_transcriber = (not args.skip_asr and bool(eval_cfg.get("compute_asr", True))) or (
        "noisy_asr" in transcript_modes
    )
    whisper_model = str(args.whisper_model or eval_cfg.get("whisper_model", "openai/whisper-base"))
    transcriber = WhisperTranscriber(whisper_model, device=device) if need_transcriber else None
    utmos_scorer = (
        UTMOSScorer(device=device)
        if (not args.skip_utmos and bool(eval_cfg.get("compute_utmos", True)))
        else None
    )

    regimes: list[GSRRegime] = [
        r for r in eval_cfg.get("regimes", list(GSR_REGIMES)) if r in GSR_REGIMES
    ]
    exported_csvs: list[Path] = []
    run_base = str(cfg["run_name"])

    for mode in transcript_modes:
        all_mode_records: list[dict[str, Any]] = []
        by_regime_summary: dict[str, Any] = {}
        for regime in regimes:
            ds = GSRSpeechShardDataset(
                args.data_root,
                args.split,
                training=False,
                shuffle_buffer=1,
                gsr_config=gsr_config,
                forced_regime=regime,
                include_ids=subset_ids,
            )
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                num_workers=num_workers,
                collate_fn=collate_gsr_batch,
            )
            opts = GSREvaluationOptions(
                sample_rate=gsr_config.sample_rate,
                transcript_mode=mode,
                compute_pesq=bool(eval_cfg.get("compute_pesq", True)),
                compute_stoi=bool(eval_cfg.get("compute_stoi", True)),
                compute_utmos=utmos_scorer is not None,
                compute_asr=(not args.skip_asr and transcriber is not None),
            )
            recs, summ = evaluate_gsr_model(
                predict_fn,
                loader,
                device,
                options=opts,
                transcriber=transcriber,
                utmos_scorer=utmos_scorer,
            )
            all_mode_records.extend(recs)
            by_regime_summary[regime] = summ["overall"]
            print(
                f"[{run_base} | mode={mode} | regime={regime}] "
                f"WER={summ['overall']['wer']:.4f} UTMOS={summ['overall']['utmos']:.3f} "
                f"LSD={summ['overall']['lsd_db']:.3f}dB PESQ={summ['overall']['pesq']:.3f} "
                f"STOI={summ['overall']['stoi']:.3f}"
            )

        # Combine regime summaries into one unified export per transcript mode
        from speech_restore.training.gsr_eval import _nanmean
        from speech_restore.training.text_metrics import aggregate_error_rates

        overall_stats: dict[str, Any] = {
            "examples": len(all_mode_records),
            "lsd_db": _nanmean([float(r["lsd_db"]) for r in all_mode_records]),
            "degraded_lsd_db": _nanmean([float(r["degraded_lsd_db"]) for r in all_mode_records]),
            "si_sdr_db": _nanmean([float(r["si_sdr_db"]) for r in all_mode_records]),
            "degraded_si_sdr_db": _nanmean([float(r["degraded_si_sdr_db"]) for r in all_mode_records]),
            "pesq": _nanmean([float(r["pesq"]) for r in all_mode_records]),
            "stoi": _nanmean([float(r["stoi"]) for r in all_mode_records]),
            "utmos": _nanmean([float(r["utmos"]) for r in all_mode_records]),
        }
        if all("word_errors" in r for r in all_mode_records):
            asr_agg = aggregate_error_rates(all_mode_records)
            overall_stats["wer"] = float(asr_agg["wer"])
            overall_stats["cer"] = float(asr_agg["cer"])
        else:
            overall_stats["wer"] = float("nan")
            overall_stats["cer"] = float("nan")

        combined_summary = {
            "transcript_mode": mode,
            "overall": overall_stats,
            "by_regime": by_regime_summary,
        }
        run_tag = f"{run_base}_{mode}"
        paths = export_gsr_evaluation_results(
            args.output_dir,
            run_tag,
            records=all_mode_records,
            summary=combined_summary,
            extra_metadata={
                "config": str(args.config),
                "checkpoint": str(args.checkpoint),
                "split": args.split,
                "whisper_model": whisper_model if transcriber else None,
                "utmos_backend": utmos_scorer.backend if utmos_scorer else None,
            },
        )
        exported_csvs.append(paths["csv"])

    if exported_csvs:
        merged = merge_ablation_csvs(exported_csvs, args.output_dir / f"{run_base}_all_modes.csv")
        print(f"Exported unified CSV: {merged}")


if __name__ == "__main__":
    main()
