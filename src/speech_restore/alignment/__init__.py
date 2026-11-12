"""Forced-alignment utilities used by oracle text-conditioning experiments."""

from .ctc import CTCAlignmentSpan, forced_align_ctc

__all__ = ["CTCAlignmentSpan", "forced_align_ctc"]
