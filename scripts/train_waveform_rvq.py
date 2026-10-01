"""Train the full ProjectDL residual waveform quantizer from a validated backbone."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow direct execution from an expanded Kaggle code dataset without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_restore.data.shards import CleanSpeechShardDataset, collate_clean_speech_batch
from speech_restore.training import (
    WaveformRVQTrainer,
    build_waveform_rvq,
    find_resume_checkpoint,
    load_backbone,
    save_checkpoint,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-search-root", type=Path, action="append", default=[])
    return parser.parse_args()


def count_manifest(root: Path, split: str) -> int:
    return sum(bool(line) for line in (root / "manifests" / f"{split}.jsonl").read_text().splitlines())


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())
    seed = int(config.get("seed", 20260829))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Full RVQ training requires a CUDA GPU")
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, criterion = build_waveform_rvq(config, device)
    load_backbone(model, args.backbone_checkpoint)
    backbone_payload = torch.load(args.backbone_checkpoint, map_location="cpu", weights_only=False)
    backbone_epoch = int(backbone_payload["best_epoch"])
    backbone_history = backbone_payload["history"]
    backbone_metrics = next(row for row in backbone_history if int(row["epoch"]) == backbone_epoch)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        betas=(0.8, 0.99),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    trainer = WaveformRVQTrainer(
        model,
        criterion,
        optimizer,
        scheduler,
        scaler,
        device=device,
        output_dir=args.output_dir,
        config=config,
        use_amp=True,
    )
    train_data = CleanSpeechShardDataset(
        args.data_root,
        "train",
        training=True,
        shuffle_buffer=int(config["shuffle_buffer"]),
    )
    validation_data = CleanSpeechShardDataset(
        args.data_root, "validation", training=False, shuffle_buffer=1
    )
    options = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
        "collate_fn": collate_clean_speech_batch,
        "pin_memory": True,
    }
    validation_loader = DataLoader(validation_data, **options)
    train_count = count_manifest(args.data_root, "train")
    batches = math.ceil(train_count / int(config["batch_size"]))
    maximum_epochs = (
        int(config["projection_epochs"])
        + int(config["transition_epochs"])
        + int(config["hard_epochs"])
    )
    start_epoch = 0
    best_epoch = -1
    best_validation = float("inf")
    best_model_state = None
    stale = 0
    initialized = False
    history = []
    latest = find_resume_checkpoint(
        args.output_dir, args.resume_search_root, "waveform_rvq_full_latest.pt"
    )
    if latest:
        payload = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        scaler.load_state_dict(payload["scaler_state"])
        start_epoch = int(payload["epoch"]) + 1
        best_epoch = int(payload["best_epoch"])
        best_validation = float(payload["best_validation"])
        best_model_state = payload["best_model_state"]
        stale = int(payload["epochs_without_improvement"])
        initialized = bool(payload["codebooks_initialized"])
        history = list(payload["history"])
        trainer.rng.setstate(payload["prefix_rng_state"])
        print(f"Resuming {latest} at epoch {start_epoch + 1}")
    else:
        print(f"Starting from backbone {args.backbone_checkpoint}")

    for epoch in range(start_epoch, maximum_epochs):
        if epoch == int(config["projection_epochs"]) and not initialized:
            initialization_data = CleanSpeechShardDataset(
                args.data_root, "train", training=False, shuffle_buffer=1
            )
            initialization_batch = next(
                iter(DataLoader(initialization_data, batch_size=64, collate_fn=collate_clean_speech_batch))
            )
            trainer.initialize_codebooks(initialization_batch)
            initialized = True
            print("Residual codebooks initialized from full-backbone latent residuals.")
        train_data.set_epoch(epoch)
        train_loader = DataLoader(train_data, **options)
        train_metrics = trainer.train_epoch(train_loader, epoch, batches)
        validation = trainer.evaluate(validation_loader, model.num_codebooks)
        scheduler.step(validation["reconstruction"])
        improved = validation["reconstruction"] < best_validation
        if improved:
            best_epoch = epoch
            best_validation = validation["reconstruction"]
            best_model_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation.items() if isinstance(value, float)},
        }
        history.append(row)
        state = {
            "model_version": "projectdl_waveform_rvq_full_v1",
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation": best_validation,
            "best_model_state": best_model_state,
            "epochs_without_improvement": stale,
            "codebooks_initialized": initialized,
            "history": history,
            "prefix_rng_state": trainer.rng.getstate(),
            "config": config,
            "validation": validation,
        }
        save_checkpoint(args.output_dir / "waveform_rvq_full_latest.pt", state)
        if improved:
            save_checkpoint(args.output_dir / "waveform_rvq_full_best.pt", state)
            print("New best RVQ checkpoint.")
        print(f"Validation q4 SI-SDR {validation['si_sdr_db']:.2f} dB; patience {stale}")
        hard_start = int(config["projection_epochs"]) + int(config["transition_epochs"])
        if epoch >= hard_start and stale >= int(config["early_stopping_patience"]):
            print("Early stopping.")
            break

    if best_model_state is None:
        raise RuntimeError("No validated RVQ model is available")
    model.load_state_dict(best_model_state)
    rate_distortion = {
        str(q): trainer.evaluate(validation_loader, q)
        for q in range(1, model.num_codebooks + 1)
    }
    primary = rate_distortion[str(model.num_codebooks)]
    backbone_si_sdr = float(backbone_metrics["validation_si_sdr_db"])
    gap = backbone_si_sdr - float(primary["si_sdr_db"])
    gates = config["gates"]
    failures = []
    if primary["si_sdr_db"] < float(gates["minimum_validation_si_sdr_db"]):
        failures.append("2,000 bit/s validation SI-SDR below threshold")
    if gap > float(gates["maximum_gap_from_continuous_db"]):
        failures.append("SI-SDR gap from continuous backbone above threshold")
    if min(primary["perplexity_per_codebook"]) < float(gates["minimum_per_codebook_perplexity"]):
        failures.append("a codebook has insufficient perplexity")
    if min(primary["active_codes_per_codebook"]) < int(gates["minimum_per_codebook_active_codes"]):
        failures.append("a codebook has too few active codes")
    if max(primary["maximum_code_fraction_per_codebook"]) > float(gates["maximum_code_fraction"]):
        failures.append("a code owns too many assignments")
    summary = {
        "best_epoch": best_epoch + 1,
        "best_validation_reconstruction": best_validation,
        "continuous_backbone_si_sdr_db": backbone_si_sdr,
        "primary_si_sdr_gap_db": gap,
        "passed": not failures,
        "failures": failures,
        "rate_distortion": rate_distortion,
    }
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if failures:
        raise RuntimeError("Full waveform RVQ gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
