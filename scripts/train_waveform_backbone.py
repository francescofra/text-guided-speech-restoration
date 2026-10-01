"""Train or evaluate the ProjectDL phase-aware waveform backbone."""

from __future__ import annotations

import argparse
import json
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
    WaveformBackboneTrainer,
    build_waveform_backbone,
    find_resume_checkpoint,
    load_checkpoint,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-search-root", type=Path, action="append", default=[])
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def manifest_size(root: Path, split: str) -> int:
    path = root / "manifests" / f"{split}.jsonl"
    return sum(bool(line) for line in path.read_text().splitlines())


def main() -> None:
    args = arguments()
    config = json.loads(args.config.read_text())
    seed = int(config.get("seed", 20260829))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(args.device)
    use_amp = device.type == "cuda"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_data = CleanSpeechShardDataset(
        args.data_root,
        "train",
        training=True,
        shuffle_buffer=int(config["shuffle_buffer"]),
    )
    validation_data = CleanSpeechShardDataset(
        args.data_root, "validation", training=False, shuffle_buffer=1
    )
    loader_options = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
        "collate_fn": collate_clean_speech_batch,
        "pin_memory": device.type == "cuda",
    }

    def train_loader(epoch: int):
        train_data.set_epoch(epoch)
        return DataLoader(train_data, **loader_options)

    validation_loader = DataLoader(validation_data, **loader_options)
    model, criterion = build_waveform_backbone(config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        betas=(0.8, 0.99),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    resume_path = find_resume_checkpoint(
        args.output_dir,
        args.resume_search_root,
        "waveform_backbone_full_latest.pt",
    )
    state = None
    if resume_path:
        state = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )
        print(f"Resuming {resume_path} at epoch {state.start_epoch + 1}")
    else:
        print("Starting from random initialization")
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = WaveformBackboneTrainer(
        model,
        criterion,
        optimizer,
        scheduler,
        scaler,
        device=device,
        output_dir=args.output_dir,
        configuration=config,
        use_amp=use_amp,
    )
    result = trainer.fit(
        train_loader,
        validation_loader,
        train_examples=manifest_size(args.data_root, "train"),
        validation_examples=manifest_size(args.data_root, "validation"),
        maximum_epochs=int(config["maximum_epochs"]),
        patience=int(config["early_stopping_patience"]),
        state=state,
    )
    (args.output_dir / "history.json").write_text(json.dumps(result.history, indent=2))
    print(f"Finished. Best epoch: {result.best_epoch + 1}; loss: {result.best_validation:.6f}")


if __name__ == "__main__":
    main()
