import subprocess

import pytest

from speech_restore.text import parse_espeak_ascii, phonemize_english


def test_parse_espeak_ascii_uses_explicit_phone_boundaries() -> None:
    assert parse_espeak_ascii(" h_@_l_'@U ") == ("h", "@", "l", "'@U")
    with pytest.raises(ValueError):
        parse_espeak_ascii("  ")


def test_phonemize_english_caches_words_and_inserts_boundaries(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        pronunciations = {"hello": "h_@_l_'@U\n", "world": "w_'3:_l_d\n"}
        return subprocess.CompletedProcess(command, 0, pronunciations[command[-1]], "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cache = {}
    sequence = phonemize_english("Hello, world hello!", engine="espeak-ng", word_cache=cache)
    assert sequence == "h @ l '@U <wb> w '3: l d <wb> h @ l '@U"
    assert len(calls) == 2
    assert all("--sep=_" in command for command, _ in calls)
    assert all("-x" in command and "--ipa=3" not in command for command, _ in calls)
