"""Unified CLI evaluation entrypoint across 3 GSR regimes and transcript modes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from speech_restore.training.gsr_runner import run_gsr_evaluation_from_config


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


def main() -> None:
    args = parse_args()
    run_gsr_evaluation_from_config(
        args.config,
        args.data_root,
        args.checkpoint,
        args.output_dir,
        code_root=REPO_ROOT,
        split=args.split,
        num_examples=args.num_examples,
        whisper_model=args.whisper_model,
        cfg_scale=args.cfg_scale,
        nfe_steps=args.nfe_steps,
        skip_asr=args.skip_asr,
        skip_utmos=args.skip_utmos,
        device=args.device,
    )


if __name__ == "__main__":
    main()
