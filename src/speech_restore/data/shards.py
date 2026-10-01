from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from .degradation import DEFAULT_PROTOCOL, DegradationProtocol, degrade


def deterministic_subset_ids(
    root: Path, split: str, count: int, *, seed: int = DEFAULT_PROTOCOL.seed
) -> tuple[str, ...]:
    """Select a stable, order-independent manifest subset by hashing IDs."""
    if count <= 0:
        raise ValueError("count must be positive")
    manifest = Path(root) / "manifests" / f"{split}.jsonl"
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    if count > len(records):
        raise ValueError(f"Requested {count} examples from a {len(records)}-example split")

    def rank(record: dict[str, Any]) -> bytes:
        return hashlib.sha256(f"{seed}:pilot-subset:{record['id']}".encode()).digest()

    selected = sorted(records, key=lambda record: (rank(record), str(record["id"])))[:count]
    return tuple(str(record["id"]) for record in selected)


class SpeechShardDataset(IterableDataset):
    """Stream deterministic clean targets and on-the-fly corruptions from TAR shards."""

    def __init__(
        self,
        root: Path,
        split: str,
        *,
        training: bool,
        shuffle_buffer: int = 512,
        protocol: DegradationProtocol = DEFAULT_PROTOCOL,
        verify_audio_hash: bool = True,
        include_ids: Iterable[str] | None = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.training = training
        self.shuffle_buffer = shuffle_buffer
        self.protocol = protocol
        self.verify_audio_hash = verify_audio_hash
        self.epoch = 0

        manifest = self.root / "manifests" / f"{split}.jsonl"
        records = [json.loads(line) for line in manifest.read_text().splitlines() if line]
        if include_ids is not None:
            requested = {str(example_id) for example_id in include_ids}
            records = [row for row in records if str(row["id"]) in requested]
            found = {str(row["id"]) for row in records}
            missing = requested - found
            if missing:
                preview = sorted(missing)[:5]
                raise ValueError(f"Subset IDs absent from {split!r} manifest: {preview}")
            if not records:
                raise ValueError("include_ids selected no records")
        self.by_member = {row["materialized_audio"]["member"]: row for row in records}
        self.shards = sorted((self.root / "shards").glob(f"{split}-*.tar"))
        if not self.shards:
            raise FileNotFoundError(f"No shards found for split {split!r} under {self.root}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _decode(self, payload: bytes, record: dict[str, Any]) -> torch.Tensor:
        expected = record["materialized_audio"]["sha256"]
        if self.verify_audio_hash and hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Audio checksum mismatch: {record['id']}")
        audio, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
        if sample_rate != self.protocol.sample_rate or audio.shape[1] != 1:
            raise ValueError(
                f"Unexpected format for {record['id']}: {sample_rate} Hz, {audio.shape[1]} channels"
            )
        return torch.from_numpy(audio[:, 0].copy())

    def _items(self, shards: Iterable[Path]) -> Iterator[dict[str, Any]]:
        for shard_path in shards:
            with tarfile.open(shard_path, "r") as archive:
                for member in archive:
                    if not member.isfile() or member.name not in self.by_member:
                        continue
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise ValueError(f"Could not extract {member.name} from {shard_path}")
                    record = self.by_member[member.name]
                    clean = self._decode(extracted.read(), record)
                    result = degrade(clean, str(record["id"]), self.epoch, protocol=self.protocol)
                    yield {
                        "id": str(record["id"]),
                        "text": record["text_normalized"],
                        "clean": clean,
                        "corrupted": result.waveform,
                        "corrupted_spectrogram": result.spectrogram_ri,
                        "time_observed": result.time_observed,
                        "frequency_observed": result.frequency_observed,
                        "frame_observed": result.frame_observed,
                        "tf_observed": result.tf_observed,
                        "analysis_metadata": result.analysis_metadata,
                    }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        worker = get_worker_info()
        shards = list(self.shards)
        rng = random.Random(self.protocol.seed + self.epoch)
        if self.training:
            rng.shuffle(shards)
        if worker is not None:
            shards = shards[worker.id :: worker.num_workers]

        stream = self._items(shards)
        if not self.training or self.shuffle_buffer <= 1:
            yield from stream
            return

        buffer: list[dict[str, Any]] = []
        for item in stream:
            if len(buffer) < self.shuffle_buffer:
                buffer.append(item)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = item
        rng.shuffle(buffer)
        yield from buffer


class CleanSpeechShardDataset(SpeechShardDataset):
    """Stream clean targets without computing restoration degradations.

    This remains useful for the historical codec experiments as well as future
    initialization of the restoration backbone.
    """

    def _items(self, shards: Iterable[Path]) -> Iterator[dict[str, Any]]:
        for shard_path in shards:
            with tarfile.open(shard_path, "r") as archive:
                for member in archive:
                    if not member.isfile() or member.name not in self.by_member:
                        continue
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise ValueError(f"Could not extract {member.name} from {shard_path}")
                    record = self.by_member[member.name]
                    yield {
                        "id": str(record["id"]),
                        "text": record["text_normalized"],
                        "clean": self._decode(extracted.read(), record),
                    }


def collate_clean_speech_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([item["clean"].numel() for item in items], dtype=torch.long)
    maximum = int(lengths.max())
    waveform = torch.stack(
        [F.pad(item["clean"], (0, maximum - item["clean"].numel())) for item in items]
    )
    return {
        "id": [item["id"] for item in items],
        "text": [item["text"] for item in items],
        "clean_waveform": waveform,
        "lengths": lengths,
        "valid_samples": torch.arange(maximum)[None, :] < lengths[:, None],
    }


def collate_speech_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([item["clean"].numel() for item in items], dtype=torch.long)
    max_samples = int(lengths.max())
    max_frames = max(item["corrupted_spectrogram"].shape[1] for item in items)

    def pad_waveforms(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack([F.pad(value, (0, max_samples - value.numel())) for value in values])

    def pad_sample_masks(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(
            [F.pad(value, (0, max_samples - value.numel()), value=False) for value in values]
        ).bool()

    def pad_spectrograms(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(
            [F.pad(value, (0, 0, 0, max_frames - value.shape[1])) for value in values]
        )

    def pad_tf_masks(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(
            [F.pad(value, (0, max_frames - value.shape[1]), value=False) for value in values]
        ).bool()

    valid_samples = torch.arange(max_samples).unsqueeze(0) < lengths.unsqueeze(1)
    model_inputs = {
        "degraded_waveform": pad_waveforms([item["corrupted"] for item in items]),
        "degraded_spectrogram_ri": pad_spectrograms(
            [item["corrupted_spectrogram"] for item in items]
        ),
        "time_observed": pad_sample_masks([item["time_observed"] for item in items]),
        "frequency_observed": torch.stack([item["frequency_observed"] for item in items]),
        "tf_observed": pad_tf_masks([item["tf_observed"] for item in items]),
        "valid_samples": valid_samples,
        "text": [item["text"] for item in items],
        "lengths": lengths,
    }
    return {
        "model_inputs": model_inputs,
        "targets": {"clean_waveform": pad_waveforms([item["clean"] for item in items])},
        "analysis_metadata": {
            "id": [item["id"] for item in items],
            "degradation": [item["analysis_metadata"] for item in items],
        },
    }
