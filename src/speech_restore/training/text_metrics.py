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


def _validate_count(
    value: object,
    *,
    field: str,
    positive: bool,
    record_id: str | None = None,
) -> int:
    suffix = f" for ID {record_id!r}" if record_id is not None else ""
    if isinstance(value, bool):
        raise TypeError(f"Boolean value is not valid for {field}{suffix}")
    if isinstance(value, (int, np.integer)):
        count = int(value)
    elif isinstance(value, (float, np.floating)):
        fval = float(value)
        if not np.isfinite(fval):
            raise ValueError(f"Non-finite {field}{suffix}")
        if not fval.is_integer():
            raise ValueError(f"Fractional {field} ({value!r}) is not allowed{suffix}")
        count = int(fval)
    else:
        raise TypeError(f"Non-numeric {field} ({value!r}){suffix}")
    if positive and count <= 0:
        raise ValueError(f"Non-positive {field}{suffix}")
    if not positive and count < 0:
        raise ValueError(f"Negative {field}{suffix}")
    return count


def _validate_asr_record(
    record: dict[str, object],
    *,
    record_id: str | None = None,
) -> tuple[int, int, int, int]:
    word_errors = _validate_count(
        record["word_errors"], field="word_errors", positive=False, record_id=record_id
    )
    reference_words = _validate_count(
        record["reference_words"], field="reference_words", positive=True, record_id=record_id
    )
    character_errors = _validate_count(
        record["character_errors"], field="character_errors", positive=False, record_id=record_id
    )
    reference_characters = _validate_count(
        record["reference_characters"],
        field="reference_characters",
        positive=True,
        record_id=record_id,
    )
    return word_errors, reference_words, character_errors, reference_characters


def aggregate_error_rates(records: Sequence[dict[str, object]]) -> dict[str, float | int]:
    if not records:
        raise ValueError("Cannot aggregate empty ASR records")
    seen_keys: set[tuple[str, str | None]] = set()
    word_errors = 0
    reference_words = 0
    character_errors = 0
    reference_characters = 0
    for record in records:
        rec_id = str(record["id"]) if "id" in record and record["id"] is not None else None
        rec_scope: str | None = None
        if "regime" in record and record["regime"] is not None:
            rec_scope = str(record["regime"])
        elif "severity" in record and record["severity"] is not None:
            rec_scope = str(record["severity"])
        if rec_id is not None:
            key = (rec_id, rec_scope)
            if key in seen_keys:
                scope_msg = f" in regime {rec_scope!r}" if rec_scope is not None else ""
                raise ValueError(f"Duplicate ID {rec_id!r}{scope_msg} found in ASR records")
            seen_keys.add(key)
        we, rw, ce, rc = _validate_asr_record(record, record_id=rec_id)
        word_errors += we
        reference_words += rw
        character_errors += ce
        reference_characters += rc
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
    if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or samples <= 0:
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
    correct_we: list[int] = []
    correct_ce: list[int] = []
    comparison_we: list[int] = []
    comparison_ce: list[int] = []
    word_totals_list: list[int] = []
    character_totals_list: list[int] = []
    for key in identifiers:
        c_we, c_rw, c_ce, c_rc = _validate_asr_record(correct_by_id[key], record_id=key)
        m_we, m_rw, m_ce, m_rc = _validate_asr_record(comparison_by_id[key], record_id=key)
        if c_rw != m_rw:
            raise ValueError(f"Mismatched reference_words for ID {key!r}")
        if c_rc != m_rc:
            raise ValueError(f"Mismatched reference_characters for ID {key!r}")
        correct_we.append(c_we)
        correct_ce.append(c_ce)
        comparison_we.append(m_we)
        comparison_ce.append(m_ce)
        word_totals_list.append(c_rw)
        character_totals_list.append(c_rc)
    arrays = {
        "correct_word_errors": np.asarray(correct_we, dtype=np.float64),
        "correct_character_errors": np.asarray(correct_ce, dtype=np.float64),
        "comparison_word_errors": np.asarray(comparison_we, dtype=np.float64),
        "comparison_character_errors": np.asarray(comparison_ce, dtype=np.float64),
    }
    word_totals = np.asarray(word_totals_list, dtype=np.float64)
    character_totals = np.asarray(character_totals_list, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(identifiers), size=(samples, len(identifiers)))

    def reductions(unit: str, denominators: np.ndarray) -> tuple[float, list[float]]:
        correct_errors = arrays[f"correct_{unit}_errors"]
        comparison_errors = arrays[f"comparison_{unit}_errors"]
        total_denom = float(denominators.sum())
        if total_denom <= 0.0:
            raise ValueError(f"Total reference {unit} denominator must be positive")
        point = comparison_errors.sum() / total_denom - correct_errors.sum() / total_denom
        denominator_draws = denominators[indices].sum(axis=1)
        if np.any(denominator_draws <= 0.0):
            raise ValueError(f"Bootstrap draw has non-positive {unit} denominator")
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
