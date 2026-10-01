"""Generate dataset-free audio examples and diagnostics for Gilbert–Elliott loss."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speech_restore.data import (
    DEFAULT_PROTOCOL,
    SEVERITIES,
    degrade,
    summarize_missing_regions,
    write_waveform_mask_svg,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/degradation_diagnostic"),
    )
    parser.add_argument("--duration-seconds", type=float, default=4.0)
    parser.add_argument("--example-id", default="synthetic-diagnostic")
    parser.add_argument("--epoch", type=int, default=0)
    return parser.parse_args()


def synthetic_fixture(duration_seconds: float) -> torch.Tensor:
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    sample_count = round(DEFAULT_PROTOCOL.sample_rate * duration_seconds)
    time = torch.arange(sample_count, dtype=torch.float32) / DEFAULT_PROTOCOL.sample_rate
    envelope = 0.55 + 0.45 * torch.sin(2 * torch.pi * 2.3 * time).square()
    carrier = (
        torch.sin(2 * torch.pi * 140 * time)
        + 0.45 * torch.sin(2 * torch.pi * 280 * time)
        + 0.2 * torch.sin(2 * torch.pi * 560 * time)
    )
    return (0.12 * envelope * carrier).clamp(-0.95, 0.95)


def main() -> None:
    args = arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean = synthetic_fixture(args.duration_seconds)
    sf.write(args.output_dir / "clean.wav", clean.numpy(), DEFAULT_PROTOCOL.sample_rate)

    report: dict[str, object] = {
        "source": "synthetic fixture; no dataset audio",
        "sample_rate": DEFAULT_PROTOCOL.sample_rate,
        "duration_seconds": args.duration_seconds,
        "packet_duration_ms": DEFAULT_PROTOCOL.packet_duration_ms,
        "example_id": args.example_id,
        "epoch": args.epoch,
        "severities": {},
    }
    degraded_for_figure: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for severity in SEVERITIES:
        result = degrade(
            clean,
            args.example_id,
            args.epoch,
            forced_severity=severity,
        )
        summary = summarize_missing_regions(result.time_observed)
        sf.write(
            args.output_dir / f"degraded_{severity}.wav",
            result.waveform.numpy(),
            DEFAULT_PROTOCOL.sample_rate,
        )
        degraded_for_figure[severity] = (result.waveform, result.time_observed)
        report["severities"][severity] = {
            **summary.to_dict(),
            "generator": result.analysis_metadata["gilbert_elliott"],
            "observed_samples_unchanged": bool(
                torch.equal(result.waveform[result.time_observed], clean[result.time_observed])
            ),
        }

    write_waveform_mask_svg(
        args.output_dir / "waveform_and_masks.svg",
        clean,
        degraded_for_figure,
    )

    report_path = args.output_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote diagnostic audio, mask figure and summary to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
