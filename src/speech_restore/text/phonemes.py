"""Stable tensorization for text phonemized outside the model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<null>", "<wb>")


@dataclass(frozen=True)
class PhonemeVocabulary:
    """Immutable mapping for whitespace-separated phoneme sequences."""

    tokens: tuple[str, ...]
    version: str = "projectdl-espeak-ascii-phonemes-v2"

    def __post_init__(self) -> None:
        if self.tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError(f"Vocabulary must begin with {SPECIAL_TOKENS}")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique")

    @classmethod
    def build(cls, sequences: Iterable[str]) -> PhonemeVocabulary:
        observed = {
            token
            for sequence in sequences
            for token in sequence.strip().split()
            if token and token not in SPECIAL_TOKENS
        }
        return cls(SPECIAL_TOKENS + tuple(sorted(observed)))

    @property
    def pad_id(self) -> int:
        return 0

    def encode(self, sequence: str, *, maximum_tokens: int = 192) -> list[int]:
        mapping = {token: index for index, token in enumerate(self.tokens)}
        ids = [mapping["<bos>"]]
        ids.extend(mapping.get(phone, mapping["<unk>"]) for phone in sequence.strip().split())
        ids.append(mapping["<eos>"])
        if len(ids) > maximum_tokens:
            raise ValueError(
                f"Phoneme sequence has {len(ids)} tokens, exceeding maximum {maximum_tokens}"
            )
        return ids

    def null_sequence(self) -> list[int]:
        mapping = {token: index for index, token in enumerate(self.tokens)}
        return [mapping["<bos>"], mapping["<null>"], mapping["<eos>"]]

    def to_dict(self) -> dict[str, object]:
        return {"version": self.version, "tokens": list(self.tokens)}

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> PhonemeVocabulary:
        return cls(tuple(str(token) for token in value["tokens"]), str(value["version"]))


def collate_phoneme_sequences(
    sequences: Iterable[list[int]], *, pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad integer sequences and return ``(ids, padding_mask)``."""
    values = list(sequences)
    if not values or any(not sequence for sequence in values):
        raise ValueError("Phoneme sequences must be non-empty")
    maximum = max(len(sequence) for sequence in values)
    ids = torch.full((len(values), maximum), pad_id, dtype=torch.long)
    for index, sequence in enumerate(values):
        ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return ids, ids.eq(pad_id)
