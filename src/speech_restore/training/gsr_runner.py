"""High-level config-driven training and evaluation runners for GSR ablations.

Keeping the orchestration logic inside ``speech_restore.training`` allows both
CLI scripts (``scripts/train_gsr.py``, ``scripts/eval_gsr.py``) and Kaggle
notebooks (which mount ``projectdl-code`` containing only ``speech_restore/``
and ``configs/``) to run identical, reproducible pipelines without external
script dependencies.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from speech_restore.data.gsr_degradation import (
    DEFAULT_GSR_CONFIG,
    GSRDegradationConfig,
    GSRRegime,
    GSRSpeechShardDataset,
    collate_gsr_batch,
)
from speech_restore.data.shards import deterministic_subset_ids
from speech_restore.models.mini_flowse import (
    MiniFlowSE,
    MiniFlowSEConfig,
    load_frozen_hifigan_16k,
    load_frozen_vocos,
    load_frozen_wavlm,
)
from speech_restore.models.waveform_restoration import WaveUNetInpaintingNetwork
from speech_restore.text.g2p import EnglishPhonemizer

from .gsr_eval import (
    GSREvaluationOptions,
    UTMOSScorer,
    WhisperTranscriber,
    _nanmean,
    evaluate_gsr_model,
    export_gsr_evaluation_results,
    merge_ablation_csvs,
)
from .gsr_trainer import GSRTrainConfig, fit_mini_flowse
from .text_metrics import aggregate_error_rates


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve_grid_config(cfg: dict[str, Any], config_path: Path, code_root: Path | None) -> GSRDegradationConfig:
    grid_cfg_rel = cfg.get("degradation_grid_config")
    if not grid_cfg_rel:
        return DEFAULT_GSR_CONFIG
    candidates = [Path(grid_cfg_rel)]
    if code_root is not None:
        candidates.append(Path(code_root) / grid_cfg_rel)
    # Also resolve relative to config_path's grandparent (configs/gsr/<file>.json -> root)
    if len(config_path.parents) >= 3:
        candidates.append(config_path.parents[2] / grid_cfg_rel)
    candidates.append(config_path.parent / Path(grid_cfg_rel).name)
    for cand in candidates:
        if cand.is_file():
            return GSRDegradationConfig.from_dict(_load_json(cand))
    raise FileNotFoundError(
        f"Could not locate degradation_grid_config={grid_cfg_rel!r}; checked {[str(c) for c in candidates]}"
    )


def _resolve_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def run_gsr_training_from_config(
    config_path: Path | str,
    data_root: Path | str,
    output_dir: Path | str,
    *,
    code_root: Path | str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    train_examples: int | None = None,
    val_examples: int | None = None,
    disable_wavlm: bool = False,
    resume_path: Path | str | None = None,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    """Train a Mini-FlowSE ablation end-to-end from a JSON configuration file."""
    config_path = Path(config_path)
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    resolved_code_root = Path(code_root) if code_root is not None else None

    cfg = _load_json(config_path)
    if cfg.get("architecture") != "mini_flowse":
        raise ValueError(
            f"run_gsr_training_from_config expects architecture='mini_flowse', got {cfg.get('architecture')!r}"
        )

    dev = _resolve_device(device)
    data_cfg = dict(cfg["data"])
    seed = int(data_cfg.get("seed", 20_260_829))
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    gsr_config = _resolve_grid_config(cfg, config_path, resolved_code_root)

    n_train = int(train_examples if train_examples is not None else data_cfg.get("train_examples", 4096))
    n_val = int(val_examples if val_examples is not None else data_cfg.get("validation_examples", 600))
    bsz = int(batch_size if batch_size is not None else data_cfg.get("batch_size", 12))
    eval_bsz = int(data_cfg.get("eval_batch_size", bsz))
    num_workers = int(data_cfg.get("num_workers", 2))

    train_ids = deterministic_subset_ids(data_root, "train", n_train, seed=seed) if n_train > 0 else None
    val_ids = deterministic_subset_ids(data_root, "validation", n_val, seed=seed) if n_val > 0 else None

    use_train_cache = bool(data_cfg.get("cache_in_memory", 0 < n_train <= 16_384))
    use_val_cache = bool(data_cfg.get("cache_in_memory", 0 < n_val <= 4_096))
    import time as _time

    _t0 = _time.time()
    train_ds = GSRSpeechShardDataset(
        data_root,
        "train",
        training=True,
        shuffle_buffer=int(data_cfg.get("shuffle_buffer", 512)),
        gsr_config=gsr_config,
        verify_audio_hash=False,
        include_ids=train_ids,
        cache_in_memory=use_train_cache,
    )
    val_ds = GSRSpeechShardDataset(
        data_root,
        "validation",
        training=False,
        shuffle_buffer=1,
        gsr_config=gsr_config,
        verify_audio_hash=False,
        include_ids=val_ids,
        cache_in_memory=use_val_cache,
    )
    if use_train_cache:
        cached_n = len(train_ds._cached_items or [])
        print(
            f"[{cfg['run_name']}] Preloaded {cached_n} train + "
            f"{len(val_ds._cached_items or [])} val clips into RAM in {_time.time() - _t0:.1f}s",
            flush=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=bsz,
        num_workers=0 if use_train_cache else num_workers,
        collate_fn=collate_gsr_batch,
        pin_memory=(dev.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_bsz,
        num_workers=0 if use_val_cache else num_workers,
        collate_fn=collate_gsr_batch,
        pin_memory=(dev.type == "cuda"),
    )

    model_cfg_dict = dict(cfg["model"])
    if disable_wavlm:
        model_cfg_dict["use_wavlm"] = False
    model_cfg = MiniFlowSEConfig.from_dict(model_cfg_dict)

    ssl_encoder = None
    if model_cfg.use_wavlm:
        ssl_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        ssl_encoder = load_frozen_wavlm(model_cfg.wavlm_model_id, device=dev, dtype=ssl_dtype)

    model = MiniFlowSE(model_cfg, ssl_encoder=ssl_encoder, vocos_model=None).to(dev)
    phonemizer = (
        EnglishPhonemizer(backend=str(cfg.get("phonemizer_backend", "auto")))
        if model_cfg.use_text
        else None
    )

    train_cfg_dict = dict(cfg["train"])
    if epochs is not None:
        train_cfg_dict["epochs"] = int(epochs)
    train_cfg = GSRTrainConfig.from_dict(train_cfg_dict)

    est_batches = max(1, (n_train if n_train > 0 else 44_472) // bsz)
    print(
        f"[{cfg['run_name']}] device={dev} trainable_params={model.trainable_parameter_count():,} "
        f"vocoder={model_cfg.vocoder_type} use_text={model_cfg.use_text} "
        f"use_wavlm={model_cfg.use_wavlm} ctc_w={model_cfg.ctc_loss_weight} "
        f"phonemizer={phonemizer.backend if phonemizer else 'none'} "
        f"train_examples={n_train} epochs={train_cfg.epochs}"
    )

    try:
        summary = fit_mini_flowse(
            model,
            train_loader,
            val_loader,
            output_dir=output_dir,
            device=dev,
            train_config=train_cfg,
            phonemizer=phonemizer,
            train_dataset_for_epoch=train_ds,
            estimated_steps_per_epoch=est_batches,
            resume_path=Path(resume_path) if resume_path is not None else None,
        )
    finally:
        del model, ssl_encoder, train_ds, val_ds
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return summary


def _build_eval_predict_fn(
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

        return _predict_wave_unet, model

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
        if model_cfg.vocoder_type == "hifigan_16k":
            vocoder: Any = load_frozen_hifigan_16k(model_cfg.hifigan_model_id, device=device)
        else:
            vocoder = load_frozen_vocos(model_cfg.vocos_model_id, device=device)
        model = MiniFlowSE(model_cfg, ssl_encoder=ssl_encoder, vocos_model=vocoder).to(device)
        model.load_trainable_state_dict(ckpt["trainable_state_dict"])
        model.eval()

        phonemizer = (
            EnglishPhonemizer(backend=str(cfg.get("phonemizer_backend", "auto")))
            if model_cfg.use_text
            else None
        )
        if phonemizer is not None:
            ckpt_backend = ckpt.get("extra_metadata", {}).get("phonemizer_backend")
            if ckpt_backend is not None and phonemizer.backend != str(ckpt_backend):
                raise ValueError(
                    f"Phonemizer backend mismatch: checkpoint trained with {ckpt_backend!r}, "
                    f"but evaluation resolved {phonemizer.backend!r}"
                )
        eval_cfg = cfg.get("eval", {})
        nfe_steps = int(nfe_steps_override if nfe_steps_override is not None else eval_cfg.get("nfe_steps", 8))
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

        return _predict_flowse, model

    raise ValueError(f"Unsupported architecture in config: {arch!r}")


def run_gsr_evaluation_from_config(
    config_path: Path | str,
    data_root: Path | str,
    checkpoint_path: Path | str,
    output_dir: Path | str,
    *,
    code_root: Path | str | None = None,
    split: str = "validation",
    num_examples: int | None = None,
    whisper_model: str | None = None,
    cfg_scale: float | None = None,
    nfe_steps: int | None = None,
    skip_asr: bool = False,
    skip_utmos: bool = False,
    device: torch.device | str = "auto",
    transcriber: Any | None = None,
    utmos_scorer: Any | None = None,
) -> Path | None:
    """Evaluate a baseline or Mini-FlowSE checkpoint across all configured regimes and modes."""
    config_path = Path(config_path)
    data_root = Path(data_root)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    resolved_code_root = Path(code_root) if code_root is not None else None

    cfg = _load_json(config_path)
    dev = _resolve_device(device)
    gsr_config = _resolve_grid_config(cfg, config_path, resolved_code_root)

    data_cfg = cfg["data"]
    eval_cfg = cfg.get("eval", {})
    seed = int(data_cfg.get("seed", gsr_config.seed))
    n_eval = int(num_examples if num_examples is not None else data_cfg.get("validation_examples", 600))
    bsz = int(data_cfg.get("eval_batch_size", data_cfg.get("batch_size", 8)))
    num_workers = int(data_cfg.get("num_workers", 2))
    subset_ids = deterministic_subset_ids(data_root, split, n_eval, seed=seed) if n_eval > 0 else None

    transcript_modes = list(eval_cfg.get("transcript_modes", ["oracle"]))
    need_transcriber = (not skip_asr and bool(eval_cfg.get("compute_asr", True))) or (
        "noisy_asr" in transcript_modes
    )
    resolved_whisper = str(whisper_model or eval_cfg.get("whisper_model", "openai/whisper-base"))
    owns_transcriber = transcriber is None and need_transcriber
    if owns_transcriber:
        transcriber = WhisperTranscriber(resolved_whisper, device=dev)

    need_utmos = not skip_utmos and bool(eval_cfg.get("compute_utmos", True))
    owns_utmos = utmos_scorer is None and need_utmos
    if owns_utmos:
        utmos_scorer = UTMOSScorer(device=dev)

    predict_fn, loaded_model = _build_eval_predict_fn(
        cfg,
        checkpoint_path,
        dev,
        cfg_scale_override=cfg_scale,
        nfe_steps_override=nfe_steps,
    )

    available_regimes = list(gsr_config.regime_names)
    regimes: list[GSRRegime] = [
        r for r in eval_cfg.get("regimes", available_regimes) if r in available_regimes
    ]
    exported_csvs: list[Path] = []
    run_base = str(cfg["run_name"])

    use_eval_cache = bool(data_cfg.get("cache_in_memory", 0 < n_eval <= 4_096))
    shared_eval_ds = GSRSpeechShardDataset(
        data_root,
        split,
        training=False,
        shuffle_buffer=1,
        gsr_config=gsr_config,
        forced_regime=regimes[0] if regimes else None,
        verify_audio_hash=False,
        include_ids=subset_ids,
        cache_in_memory=use_eval_cache,
    )

    try:
        for mode in transcript_modes:
            all_mode_records: list[dict[str, Any]] = []
            by_regime_summary: dict[str, Any] = {}
            for regime in regimes:
                shared_eval_ds.forced_regime = regime
                loader = DataLoader(
                    shared_eval_ds,
                    batch_size=bsz,
                    num_workers=0 if use_eval_cache else num_workers,
                    collate_fn=collate_gsr_batch,
                )
                opts = GSREvaluationOptions(
                    sample_rate=gsr_config.sample_rate,
                    transcript_mode=mode,
                    compute_pesq=bool(eval_cfg.get("compute_pesq", True)),
                    compute_stoi=bool(eval_cfg.get("compute_stoi", True)),
                    compute_utmos=utmos_scorer is not None,
                    compute_asr=(not skip_asr and transcriber is not None),
                )
                recs, summ = evaluate_gsr_model(
                    predict_fn,
                    loader,
                    dev,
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

            pesq_vals = [float(r["pesq"]) for r in all_mode_records]
            stoi_vals = [float(r["stoi"]) for r in all_mode_records]
            utmos_vals = [float(r["utmos"]) for r in all_mode_records]
            overall_stats: dict[str, Any] = {
                "examples": len(all_mode_records),
                "lsd_db": _nanmean([float(r["lsd_db"]) for r in all_mode_records]),
                "degraded_lsd_db": _nanmean([float(r["degraded_lsd_db"]) for r in all_mode_records]),
                "si_sdr_db": _nanmean([float(r["si_sdr_db"]) for r in all_mode_records]),
                "degraded_si_sdr_db": _nanmean([float(r["degraded_si_sdr_db"]) for r in all_mode_records]),
                "pesq": _nanmean(pesq_vals),
                "pesq_valid_count": sum(1 for v in pesq_vals if math.isfinite(v)),
                "stoi": _nanmean(stoi_vals),
                "stoi_valid_count": sum(1 for v in stoi_vals if math.isfinite(v)),
                "utmos": _nanmean(utmos_vals),
                "utmos_valid_count": sum(1 for v in utmos_vals if math.isfinite(v)),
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
            paths = export_gsr_evaluation_results(
                output_dir,
                f"{run_base}_{mode}",
                records=all_mode_records,
                summary=combined_summary,
                extra_metadata={
                    "config": str(config_path),
                    "checkpoint": str(checkpoint_path),
                    "split": split,
                    "whisper_model": (
                        getattr(transcriber, "model_id", resolved_whisper) if transcriber else None
                    ),
                    "whisper_decoding_kwargs": (
                        getattr(transcriber, "decoding_kwargs", None) if transcriber else None
                    ),
                    "utmos_backend": utmos_scorer.backend if utmos_scorer else None,
                },
            )
            exported_csvs.append(paths["csv"])
    finally:
        del loaded_model
        if owns_transcriber:
            del transcriber
        if owns_utmos:
            del utmos_scorer
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if not exported_csvs:
        return None
    merged = merge_ablation_csvs(exported_csvs, output_dir / f"{run_base}_all_modes.csv")
    print(f"Exported unified CSV: {merged}")
    return merged
