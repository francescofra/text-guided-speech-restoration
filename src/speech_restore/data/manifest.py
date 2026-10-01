from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ManifestRow:
    id: str
    split: str
    source_split: str
    speaker_id: str
    chapter_id: str
    duration_s: float
    sample_rate: int
    text_normalized: str
    text_original: str
    audio_ref: dict[str, Any]


def stable_rank(value: str, seed: int) -> str:
    """Return a deterministic pseudo-random rank independent of Python hash state."""
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def validate_duration(duration_s: float, minimum: float, maximum: float) -> bool:
    return minimum <= duration_s <= maximum


def select_to_duration(
    rows: Iterable[ManifestRow], target_seconds: float, seed: int
) -> list[ManifestRow]:
    """Select examples fairly across speakers until the requested duration is reached.

    Rows are shuffled deterministically inside each speaker, then consumed round-robin.
    This prevents high-resource speakers from dominating the MVP subset.
    """
    by_speaker: dict[str, list[ManifestRow]] = {}
    for row in rows:
        by_speaker.setdefault(row.speaker_id, []).append(row)

    speaker_ids = sorted(by_speaker, key=lambda x: stable_rank(x, seed))
    for speaker_id in speaker_ids:
        by_speaker[speaker_id].sort(key=lambda x: stable_rank(x.id, seed))

    selected: list[ManifestRow] = []
    total = 0.0
    cursor = {speaker_id: 0 for speaker_id in speaker_ids}
    while total < target_seconds:
        progressed = False
        for speaker_id in speaker_ids:
            index = cursor[speaker_id]
            candidates = by_speaker[speaker_id]
            if index >= len(candidates):
                continue
            row = candidates[index]
            cursor[speaker_id] += 1
            selected.append(row)
            total += row.duration_s
            progressed = True
            if total >= target_seconds:
                break
        if not progressed:
            break
    return selected


def assert_disjoint_speakers(manifests: dict[str, list[ManifestRow]]) -> None:
    split_names = sorted(manifests)
    for i, left in enumerate(split_names):
        left_speakers = {row.speaker_id for row in manifests[left]}
        for right in split_names[i + 1 :]:
            overlap = left_speakers & {row.speaker_id for row in manifests[right]}
            if overlap:
                preview = ", ".join(sorted(overlap)[:10])
                raise ValueError(f"Speaker leakage between {left} and {right}: {preview}")


def write_jsonl(path: Path, rows: Iterable[ManifestRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False, sort_keys=True) + "\n")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summary(rows: list[ManifestRow]) -> dict[str, Any]:
    duration_s = sum(row.duration_s for row in rows)
    return {
        "examples": len(rows),
        "hours": duration_s / 3600,
        "speakers": len({row.speaker_id for row in rows}),
        "chapters": len({row.chapter_id for row in rows}),
        "min_duration_s": min((row.duration_s for row in rows), default=None),
        "max_duration_s": max((row.duration_s for row in rows), default=None),
    }
