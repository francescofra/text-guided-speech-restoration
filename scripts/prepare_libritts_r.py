#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import soundfile as sf
from datasets import Audio, load_dataset

from speech_restore.data.manifest import (
    ManifestRow,
    assert_disjoint_speakers,
    iter_jsonl,
    manifest_sha256,
    select_to_duration,
    summary,
    validate_duration,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the LibriTTS-R MVP manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/data/libritts_r_mvp.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/libritts_r_mvp"))
    parser.add_argument(
        "--logical-splits",
        default="train,validation,test",
        help="Comma-separated project splits to build; completed splits are written immediately.",
    )
    parser.add_argument(
        "--max-source-examples",
        type=int,
        default=None,
        help="Debug limit applied independently to each source split.",
    )
    return parser.parse_args()


def audio_info(audio: dict[str, Any]) -> tuple[float, int]:
    """Read duration without decoding the full waveform into a NumPy array."""
    if audio.get("bytes") is not None:
        with sf.SoundFile(io.BytesIO(audio["bytes"])) as handle:
            return len(handle) / handle.samplerate, handle.samplerate
    path = audio.get("path")
    if not path:
        raise ValueError("Audio entry has neither bytes nor path")
    info = sf.info(path)
    return info.frames / info.samplerate, info.samplerate


def collect_split(
    config: dict[str, Any], logical_split: str, split_config: dict[str, Any], max_examples: int | None
) -> list[ManifestRow]:
    candidates: list[ManifestRow] = []
    for source_split in split_config["source_splits"]:
        print(f"[{logical_split}] scanning {source_split}", file=sys.stderr, flush=True)
        stream = load_dataset(
            config["dataset_id"],
            config["hf_config"],
            split=source_split,
            streaming=True,
            revision=config["revision"],
        ).cast_column("audio", Audio(decode=False))

        accepted_from_source = 0
        for index, example in enumerate(stream):
            if max_examples is not None and index >= max_examples:
                break
            if index and index % 1000 == 0:
                print(
                    f"[{logical_split}] {source_split}: scanned={index}, "
                    f"accepted={accepted_from_source}",
                    file=sys.stderr,
                    flush=True,
                )
            duration_s, sample_rate = audio_info(example["audio"])
            if not validate_duration(duration_s, config["min_duration_s"], config["max_duration_s"]):
                continue
            accepted_from_source += 1
            candidates.append(
                ManifestRow(
                    id=str(example["id"]),
                    split=logical_split,
                    source_split=source_split,
                    speaker_id=str(example["speaker_id"]),
                    chapter_id=str(example["chapter_id"]),
                    duration_s=round(duration_s, 6),
                    sample_rate=int(sample_rate),
                    text_normalized=str(example["text_normalized"]).strip(),
                    text_original=str(example["text_original"]).strip(),
                    audio_ref={
                        "dataset_id": config["dataset_id"],
                        "revision": config["revision"],
                        "source_split": source_split,
                        "id": str(example["id"]),
                    },
                )
            )

    selected = select_to_duration(
        candidates,
        target_seconds=float(split_config["target_hours"]) * 3600,
        seed=int(config["seed"]),
    )
    selected_seconds = sum(row.duration_s for row in selected)
    target_seconds = float(split_config["target_hours"]) * 3600
    if max_examples is None and selected_seconds < target_seconds:
        raise ValueError(
            f"{logical_split} cannot reach {target_seconds / 3600:.2f} h after filtering; "
            f"only {selected_seconds / 3600:.2f} h are available"
        )
    return selected


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    requested = [item.strip() for item in args.logical_splits.split(",") if item.strip()]
    unknown = set(requested) - set(config["splits"])
    if unknown:
        raise ValueError(f"Unknown logical splits: {', '.join(sorted(unknown))}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in requested:
        rows = collect_split(config, split, config["splits"][split], args.max_source_examples)
        output = args.output_dir / f"{split}.jsonl"
        write_jsonl(output, rows)
        print(f"[{split}] wrote {output}", file=sys.stderr, flush=True)

    manifests: dict[str, list[ManifestRow]] = {}
    report: dict[str, Any] = {"config": config, "splits": {}}
    for split in config["splits"]:
        output = args.output_dir / f"{split}.jsonl"
        if not output.exists():
            continue
        rows = [ManifestRow(**row) for row in iter_jsonl(output)]
        manifests[split] = rows
        report["splits"][split] = {**summary(rows), "sha256": manifest_sha256(output)}
    if len(manifests) == len(config["splits"]):
        assert_disjoint_speakers(manifests)
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["splits"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
