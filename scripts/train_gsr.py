"""CLI training entrypoint for Mini-FlowSE GSR ablations (local & Kaggle)."""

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
    GSRDegradationConfig,
    GSRSpeechShardDataset,
    collate_gsr_batch,
)
from speech_restore.data.shards import deterministic_subset_ids
from speech_restore.models.mini_flowse import (
    MiniFlowSE,
    MiniFlowSEConfig,
    load_frozen_wavlm,
)
from speech_restore.text.g2p import EnglishPhonemizer
from speech_restore.training.gsr_trainer import GSRTrainConfig, fit_mini_flowse


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Mini-FlowSE on the 3-regime GSR grid.")
    parser.add_argument("--config", type=Path, required=True, help="Path to ablation JSON config.")
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing manifests/ and shards/ (Kaggle Phase-02 output).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints/logs.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for batch size.")
    parser.add_argument("--train-examples", type=int, default=None, help="Optional override for train subset size.")
    parser.add_argument("--val-examples", type=int, default=None, help="Optional override for validation subset size.")
    parser.add_argument("--no-wavlm", action="store_true", help="Disable frozen WavLM encoder.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _load_json(args.config)
    if cfg.get("architecture") != "mini_flowse":
        raise ValueError(
            f"scripts/train_gsr.py trains mini_flowse configs, got architecture={cfg.get('architecture')!r}"
        )

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    torch.manual_seed(int(cfg["data"].get("seed", 20_260_829)))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg["data"].get("seed", 20_260_829)))

    grid_cfg_path = cfg.get("degradation_grid_config")
    if grid_cfg_path:
        resolved = Path(grid_cfg_path)
        if not resolved.is_file():
            resolved = REPO_ROOT / grid_cfg_path
        gsr_config = GSRDegradationConfig.from_dict(_load_json(resolved))
    else:
        gsr_config = DEFAULT_GSR_CONFIG

    data_cfg = dict(cfg["data"])
    seed = int(data_cfg.get("seed", gsr_config.seed))
    train_examples = int(args.train_examples or data_cfg.get("train_examples", 4096))
    val_examples = int(args.val_examples or data_cfg.get("validation_examples", 600))
    batch_size = int(args.batch_size or data_cfg.get("batch_size", 12))
    eval_batch_size = int(data_cfg.get("eval_batch_size", batch_size))
    num_workers = int(data_cfg.get("num_workers", 2))

    train_ids = (
        deterministic_subset_ids(args.data_root, "train", train_examples, seed=seed)
        if train_examples > 0
        else None
    )
    val_ids = (
        deterministic_subset_ids(args.data_root, "validation", val_examples, seed=seed)
        if val_examples > 0
        else None
    )

    train_ds = GSRSpeechShardDataset(
        args.data_root,
        "train",
        training=True,
        shuffle_buffer=int(data_cfg.get("shuffle_buffer", 512)),
        gsr_config=gsr_config,
        include_ids=train_ids,
    )
    val_ds = GSRSpeechShardDataset(
        args.data_root,
        "validation",
        training=False,
        shuffle_buffer=1,
        gsr_config=gsr_config,
        include_ids=val_ids,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_gsr_batch,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        num_workers=num_workers,
        collate_fn=collate_gsr_batch,
        pin_memory=(device.type == "cuda"),
    )

    model_cfg_dict = dict(cfg["model"])
    if args.no_wavlm:
        model_cfg_dict["use_wavlm"] = False
    model_cfg = MiniFlowSEConfig.from_dict(model_cfg_dict)

    ssl_encoder = None
    if model_cfg.use_wavlm:
        ssl_dtype = torch.float16 if device.type == "cuda" else torch.float32
        ssl_encoder = load_frozen_wavlm(model_cfg.wavlm_model_id, device=device, dtype=ssl_dtype)

    # Vocos is intentionally NOT loaded during training to save ~0.5 GiB VRAM & init time
    model = MiniFlowSE(model_cfg, ssl_encoder=ssl_encoder, vocos_model=None).to(device)
    phonemizer = (
        EnglishPhonemizer(backend=str(cfg.get("phonemizer_backend", "auto")))
        if model_cfg.use_text
        else None
    )

    train_cfg_dict = dict(cfg["train"])
    if args.epochs is not None:
        train_cfg_dict["epochs"] = int(args.epochs)
    train_cfg = GSRTrainConfig.from_dict(train_cfg_dict)

    est_batches = max(1, (train_examples if train_examples > 0 else 44_472) // batch_size)
    print(
        f"[{cfg['run_name']}] device={device} trainable_params={model.trainable_parameter_count():,} "
        f"use_text={model_cfg.use_text} use_wavlm={model_cfg.use_wavlm} "
        f"phonemizer={phonemizer.backend if phonemizer else 'none'}"
    )
    summary = fit_mini_flowse(
        model,
        train_loader,
        val_loader,
        output_dir=args.output_dir,
        device=device,
        train_config=train_cfg,
        phonemizer=phonemizer,
        train_dataset_for_epoch=train_ds,
        estimated_steps_per_epoch=est_batches,
        resume_path=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
