"""Dependency-free linguistic metrics for frozen-ASR evaluation."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np


def normalize_asr_text(value: str) -> str:
    """Lowercase and retain only alphanumeric English tokens."""
    return " ".join(re.sub(r"[^a-z0-9']+", " ", value.lower()).split())


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def error_counts(reference: str, hypothesis: str) -> dict[str, int]:
    reference = normalize_asr_text(reference)
    hypothesis = normalize_asr_text(hypothesis)
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    reference_characters = list(reference.replace(" ", ""))
    hypothesis_characters = list(hypothesis.replace(" ", ""))
    return {
        "word_errors": edit_distance(reference_words, hypothesis_words),
        "reference_words": max(len(reference_words), 1),
        "character_errors": edit_distance(reference_characters, hypothesis_characters),
        "reference_characters": max(len(reference_characters), 1),
    }


def aggregate_error_rates(records: Sequence[dict[str, object]]) -> dict[str, float | int]:
    if not records:
        raise ValueError("Cannot aggregate empty ASR records")
    word_errors = sum(int(record["word_errors"]) for record in records)
    reference_words = sum(int(record["reference_words"]) for record in records)
    character_errors = sum(int(record["character_errors"]) for record in records)
    reference_characters = sum(int(record["reference_characters"]) for record in records)
    return {
        "examples": len(records),
        "wer": word_errors / reference_words,
        "cer": character_errors / reference_characters,
        "word_errors": word_errors,
        "reference_words": reference_words,
        "character_errors": character_errors,
        "reference_characters": reference_characters,
    }


def paired_bootstrap_error_reduction(
    correct: Sequence[dict[str, object]],
    comparison: Sequence[dict[str, object]],
    *,
    seed: int,
    samples: int = 5_000,
) -> dict[str, object]:
    """Bootstrap paired corpus WER/CER reduction: comparison minus correct."""
    if samples <= 0:
        raise ValueError("samples must be positive")
    if len(correct) != len(comparison) or not correct:
        raise ValueError("Paired ASR records must have equal non-zero length")
    correct_by_id = {str(record["id"]): record for record in correct}
    comparison_by_id = {str(record["id"]): record for record in comparison}
    if len(correct_by_id) != len(correct) or len(comparison_by_id) != len(comparison):
        raise ValueError("Duplicate IDs found in paired ASR records")
    if correct_by_id.keys() != comparison_by_id.keys():
        raise ValueError("Paired ASR record IDs do not match")
    identifiers = sorted(correct_by_id)
    for key in identifiers:
        if int(correct_by_id[key]["reference_words"]) != int(comparison_by_id[key]["reference_words"]):
            raise ValueError(f"Mismatched reference_words for ID {key!r}")
        if int(correct_by_id[key]["reference_characters"]) != int(
            comparison_by_id[key]["reference_characters"]
        ):
            raise ValueError(f"Mismatched reference_characters for ID {key!r}")
    arrays = {}
    for prefix, records in (("correct", correct_by_id), ("comparison", comparison_by_id)):
        arrays[f"{prefix}_word_errors"] = np.asarray(
            [int(records[key]["word_errors"]) for key in identifiers], dtype=np.float64
        )
        arrays[f"{prefix}_character_errors"] = np.asarray(
            [int(records[key]["character_errors"]) for key in identifiers], dtype=np.float64
        )
    word_totals = np.asarray(
        [int(correct_by_id[key]["reference_words"]) for key in identifiers], dtype=np.float64
    )
    character_totals = np.asarray(
        [int(correct_by_id[key]["reference_characters"]) for key in identifiers],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(identifiers), size=(samples, len(identifiers)))

    def reductions(unit: str, denominators: np.ndarray) -> tuple[float, list[float]]:
        correct_errors = arrays[f"correct_{unit}_errors"]
        comparison_errors = arrays[f"comparison_{unit}_errors"]
        point = comparison_errors.sum() / denominators.sum() - correct_errors.sum() / denominators.sum()
        denominator_draws = denominators[indices].sum(axis=1)
        draws = (
            comparison_errors[indices].sum(axis=1) / denominator_draws
            - correct_errors[indices].sum(axis=1) / denominator_draws
        )
        return float(point), [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]

    wer_reduction, wer_ci = reductions("word", word_totals)
    cer_reduction, cer_ci = reductions("character", character_totals)
    return {
        "examples": len(identifiers),
        "bootstrap_samples": samples,
        "wer_absolute_reduction": wer_reduction,
        "wer_absolute_reduction_ci95": wer_ci,
        "cer_absolute_reduction": cer_reduction,
        "cer_absolute_reduction_ci95": cer_ci,
    }
