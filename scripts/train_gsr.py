"""CLI training entrypoint for Mini-FlowSE GSR ablations (local & Kaggle)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from speech_restore.training.gsr_runner import run_gsr_training_from_config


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
    summary = run_gsr_training_from_config(
        args.config,
        args.data_root,
        args.output_dir,
        code_root=REPO_ROOT,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_examples=args.train_examples,
        val_examples=args.val_examples,
        disable_wavlm=args.no_wavlm,
        resume_path=args.resume,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
