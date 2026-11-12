"""Deterministic English text-to-phoneme conversion using the eSpeak CLI."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_WORD_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def parse_espeak_ascii(value: str) -> tuple[str, ...]:
    """Parse output produced by ``espeak-ng -x --sep=_`` into phone tokens."""
    tokens = tuple(token for token in re.split(r"[_\s]+", value.strip()) if token)
    if not tokens:
        raise ValueError(f"eSpeak returned no phonemes for {value!r}")
    return tokens


def phonemize_english(
    text: str,
    *,
    engine: str | Path,
    word_cache: dict[str, tuple[str, ...]] | None = None,
    voice: str = "en-us",
) -> str:
    """Return whitespace-separated eSpeak phoneme mnemonics with word boundaries.

    Words are submitted independently so that whitespace from eSpeak cannot be
    confused with phoneme separation. ``-x`` avoids IPA combining/joiner characters,
    while ``--sep=_`` makes phone boundaries explicit.
    """
    words = _WORD_PATTERN.findall(text.lower())
    if not words:
        raise ValueError(f"Text contains no phonemizable words: {text!r}")
    cache = word_cache if word_cache is not None else {}
    output: list[str] = []
    for index, word in enumerate(words):
        if word not in cache:
            completed = subprocess.run(
                [str(engine), "-q", "-x", "--sep=_", "-v", voice, "-z", word],
                check=True,
                capture_output=True,
                text=True,
            )
            cache[word] = parse_espeak_ascii(completed.stdout)
        if index:
            output.append("<wb>")
        output.extend(cache[word])
    return " ".join(output)
