from pathlib import Path

import pytest

from speech_restore.data.manifest import (
    ManifestRow,
    assert_disjoint_speakers,
    manifest_sha256,
    select_to_duration,
    validate_duration,
    write_jsonl,
)


def row(identifier: str, speaker: str, duration: float = 1.0, split: str = "train") -> ManifestRow:
    return ManifestRow(
        id=identifier,
        split=split,
        source_split=split,
        speaker_id=speaker,
        chapter_id="chapter",
        duration_s=duration,
        sample_rate=24000,
        text_normalized="hello",
        text_original="Hello",
        audio_ref={"id": identifier},
    )


def test_duration_filter_is_inclusive() -> None:
    assert validate_duration(1.0, 1.0, 4.0)
    assert validate_duration(4.0, 1.0, 4.0)
    assert not validate_duration(0.999, 1.0, 4.0)


def test_selection_is_deterministic_and_balanced() -> None:
    rows = [row(f"a{i}", "a") for i in range(5)] + [row(f"b{i}", "b") for i in range(5)]
    first = select_to_duration(rows, target_seconds=4.0, seed=7)
    second = select_to_duration(reversed(rows), target_seconds=4.0, seed=7)
    assert [item.id for item in first] == [item.id for item in second]
    assert {item.speaker_id for item in first} == {"a", "b"}


def test_speaker_leakage_is_rejected() -> None:
    with pytest.raises(ValueError, match="Speaker leakage"):
        assert_disjoint_speakers({"train": [row("a", "42")], "test": [row("b", "42", split="test")]})


def test_manifest_hash_is_reproducible(tmp_path: Path) -> None:
    output = tmp_path / "manifest.jsonl"
    write_jsonl(output, [row("x", "1")])
    assert manifest_sha256(output) == manifest_sha256(output)

