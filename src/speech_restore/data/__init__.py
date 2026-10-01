"""Dataset preparation utilities."""

from .degradation import (
    BANDWIDTH_CUTOFF_HZ,
    DEFAULT_PROTOCOL,
    GE_PRESETS,
    SEVERITIES,
    DegradationProtocol,
    DegradationResult,
    Severity,
    apply_gilbert_elliott,
    choose_severity,
    degrade,
)
from .diagnostics import MissingRegionSummary, summarize_missing_regions, write_waveform_mask_svg
from .shards import (
    CleanSpeechShardDataset,
    SpeechShardDataset,
    collate_clean_speech_batch,
    collate_speech_batch,
    deterministic_subset_ids,
)

__all__ = [
    "BANDWIDTH_CUTOFF_HZ",
    "DEFAULT_PROTOCOL",
    "GE_PRESETS",
    "SEVERITIES",
    "CleanSpeechShardDataset",
    "DegradationProtocol",
    "DegradationResult",
    "MissingRegionSummary",
    "Severity",
    "SpeechShardDataset",
    "apply_gilbert_elliott",
    "choose_severity",
    "collate_clean_speech_batch",
    "collate_speech_batch",
    "degrade",
    "deterministic_subset_ids",
    "summarize_missing_regions",
    "write_waveform_mask_svg",
]
