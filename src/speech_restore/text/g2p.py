"""Lightweight English grapheme-to-phoneme (G2P) module compatible with Kaggle.

Provides a fixed canonical ARPAbet phoneme vocabulary (compatible with
``PhonemeVocabulary``) and supports:

1. ``g2p_en`` (pure Python, zero system packages required on Kaggle);
2. ``espeak-ng`` CLI via ``speech_restore.text.espeak``;
3. a deterministic rule-based English grapheme-to-ARPAbet fallback so unit tests
   and offline runs never crash if optional G2P packages are absent.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Sequence

import torch

from .espeak import phonemize_english
from .phonemes import SPECIAL_TOKENS, PhonemeVocabulary, collate_phoneme_sequences

# Standard CMUdict / ARPAbet inventory (stress-stripped for compact conditioning)
ARPABET_PHONES: tuple[str, ...] = (
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
)

ARPABET_VOCABULARY = PhonemeVocabulary(
    tokens=SPECIAL_TOKENS + ARPABET_PHONES,
    version="projectdl-arpabet-nostress-v1",
)

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_STRESS_RE = re.compile(r"[0-2]$")

# Compact fallback digraph/letter mapping used only if neither g2p_en nor espeak is installed
_FALLBACK_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("tion", "SH AH N"),
    ("sion", "ZH AH N"),
    ("ch", "CH"),
    ("sh", "SH"),
    ("th", "TH"),
    ("ph", "F"),
    ("wh", "W"),
    ("ng", "NG"),
    ("ck", "K"),
    ("qu", "K W"),
    ("ee", "IY"),
    ("ea", "IY"),
    ("oo", "UW"),
    ("ou", "AW"),
    ("ow", "OW"),
    ("ai", "EY"),
    ("ay", "EY"),
    ("oi", "OY"),
    ("oy", "OY"),
    ("er", "ER"),
    ("ir", "ER"),
    ("ur", "ER"),
    ("ar", "AA R"),
    ("or", "AO R"),
)
_FALLBACK_LETTERS: dict[str, str] = {
    "a": "AE",
    "b": "B",
    "c": "K",
    "d": "D",
    "e": "EH",
    "f": "F",
    "g": "G",
    "h": "HH",
    "i": "IH",
    "j": "JH",
    "k": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "o": "AA",
    "p": "P",
    "q": "K",
    "r": "R",
    "s": "S",
    "t": "T",
    "u": "AH",
    "v": "V",
    "w": "W",
    "x": "K S",
    "y": "Y",
    "z": "Z",
}


def _fallback_word_to_arpabet(word: str) -> list[str]:
    clean = word.replace("'", "")
    phones: list[str] = []
    i = 0
    while i < len(clean):
        matched = False
        for digraph, replacement in _FALLBACK_DIGRAPHS:
            if clean.startswith(digraph, i):
                phones.extend(replacement.split())
                i += len(digraph)
                matched = True
                break
        if not matched:
            ch = clean[i]
            if ch in _FALLBACK_LETTERS:
                phones.extend(_FALLBACK_LETTERS[ch].split())
            i += 1
    return phones or ["AH"]


class EnglishPhonemizer:
    """Cached, deterministic English G2P converter with Kaggle-friendly fallbacks."""

    def __init__(
        self,
        backend: str = "auto",
        *,
        maximum_tokens: int = 256,
        espeak_binary: str | None = None,
    ) -> None:
        self.maximum_tokens = int(maximum_tokens)
        self._g2p = None
        self._espeak_binary = espeak_binary or shutil.which("espeak-ng") or shutil.which("espeak")
        self._word_cache: dict[str, list[str]] = {}
        self._espeak_word_cache: dict[str, tuple[str, ...]] = {}
        self.vocabulary = ARPABET_VOCABULARY

        requested = backend.lower().strip()
        if requested in ("auto", "g2p_en"):
            try:
                from g2p_en import G2p  # type: ignore[import-not-found]

                self._g2p = G2p()
                self.backend = "g2p_en"
                return
            except Exception:
                if requested == "g2p_en":
                    raise
        if requested == "espeak":
            if self._espeak_binary is None:
                raise RuntimeError("espeak backend requested, but espeak-ng/espeak was not found")
            self.backend = "espeak"
            return
        if requested not in ("auto", "fallback"):
            raise ValueError(f"Unsupported phonemizer backend: {backend!r}")
        self.backend = "fallback"

    @property
    def backend_version(self) -> str:
        """Return a version tag distinguishing both vocabulary and active G2P backend."""
        return f"{self.vocabulary.version}:{self.backend}"

    def text_to_phoneme_string(self, text: str) -> str:
        """Convert normalized English text into whitespace-separated phoneme tokens."""
        cleaned = text.strip()
        if not cleaned:
            return ""
        if self.backend == "g2p_en" and self._g2p is not None:
            raw_tokens = self._g2p(cleaned)
            phones: list[str] = []
            for raw_token in raw_tokens:
                raw_str = str(raw_token)
                if raw_str and raw_str.isspace():
                    if phones and phones[-1] != "<wb>":
                        phones.append("<wb>")
                    continue
                token = raw_str.strip()
                if not token:
                    continue
                stripped = _STRESS_RE.sub("", token.upper())
                if stripped in ARPABET_PHONES:
                    phones.append(stripped)
            while phones and phones[-1] == "<wb>":
                phones.pop()
            return " ".join(phones)

        if self.backend == "espeak" and self._espeak_binary is not None:
            return phonemize_english(
                cleaned,
                engine=self._espeak_binary,
                word_cache=self._espeak_word_cache,
            )

        words = _WORD_RE.findall(cleaned.lower())
        if not words:
            return ""
        output: list[str] = []
        for idx, word in enumerate(words):
            if word not in self._word_cache:
                self._word_cache[word] = _fallback_word_to_arpabet(word)
            if idx > 0:
                output.append("<wb>")
            output.extend(self._word_cache[word])
        return " ".join(output)

    def encode_text(self, text: str, *, vocabulary: PhonemeVocabulary | None = None) -> list[int]:
        """Encode a transcript into token IDs (empty string maps to ``<null>``)."""
        vocab = vocabulary or self.vocabulary
        phoneme_str = self.text_to_phoneme_string(text)
        if not phoneme_str:
            return vocab.null_sequence()
        # Truncate safely only if ultra-long noisy ASR hallucination occurs at test time
        tokens = phoneme_str.split()
        max_body = max(1, self.maximum_tokens - 2)
        if len(tokens) > max_body:
            phoneme_str = " ".join(tokens[:max_body])
        return vocab.encode(phoneme_str, maximum_tokens=self.maximum_tokens)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        vocabulary: PhonemeVocabulary | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a batch of strings to ``(phoneme_ids [B, P], phoneme_padding [B, P])``."""
        vocab = vocabulary or self.vocabulary
        encoded = [self.encode_text(text, vocabulary=vocab) for text in texts]
        return collate_phoneme_sequences(encoded, pad_id=vocab.pad_id)
