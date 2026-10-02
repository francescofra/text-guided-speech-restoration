import pytest

from speech_restore.training import (
    aggregate_error_rates,
    error_counts,
    normalize_asr_text,
    paired_bootstrap_error_reduction,
)


def test_normalization_and_error_rates() -> None:
    assert normalize_asr_text("Hello, WORLD!") == "hello world"
    record = error_counts("the red fox", "the fox")
    assert record["word_errors"] == 1
    assert aggregate_error_rates([record])["wer"] == pytest.approx(1 / 3)


def test_paired_bootstrap_is_positive_when_correct_has_fewer_errors() -> None:
    correct = []
    comparison = []
    for index in range(12):
        shared = {"id": str(index), "reference_words": 4, "reference_characters": 12}
        correct.append({**shared, "word_errors": 0, "character_errors": 0})
        comparison.append({**shared, "word_errors": 1, "character_errors": 2})
    result = paired_bootstrap_error_reduction(correct, comparison, seed=7, samples=100)
    assert result["wer_absolute_reduction"] == pytest.approx(0.25)
    assert result["wer_absolute_reduction_ci95"][0] > 0
    assert result["cer_absolute_reduction_ci95"][0] > 0


def test_paired_bootstrap_rejects_mismatched_ids() -> None:
    first = [{"id": "a", "word_errors": 0, "character_errors": 0, "reference_words": 1, "reference_characters": 1}]
    second = [{"id": "b", "word_errors": 0, "character_errors": 0, "reference_words": 1, "reference_characters": 1}]
    with pytest.raises(ValueError):
        paired_bootstrap_error_reduction(first, second, seed=1)
