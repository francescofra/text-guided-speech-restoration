"""Small, dataset-free diagnostics for temporal packet loss."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path

import torch

from .degradation import DEFAULT_PROTOCOL, DegradationProtocol


@dataclass(frozen=True)
class MissingRegionSummary:
    total_samples: int
    missing_samples: int
    missing_fraction: float
    burst_count: int
    burst_lengths_samples: list[int]
    burst_lengths_ms: list[float]
    mean_burst_ms: float
    maximum_burst_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize_missing_regions(
    time_observed: torch.Tensor,
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> MissingRegionSummary:
    """Measure contiguous missing regions directly from a sample-level mask."""
    if time_observed.ndim != 1 or time_observed.dtype != torch.bool:
        raise ValueError("time_observed must be a one-dimensional boolean tensor")
    if time_observed.numel() == 0:
        raise ValueError("time_observed cannot be empty")

    missing = (~time_observed).to(dtype=torch.int8)
    padded = torch.nn.functional.pad(missing, (1, 1))
    transitions = padded[1:] - padded[:-1]
    starts = torch.nonzero(transitions == 1, as_tuple=False).flatten()
    ends = torch.nonzero(transitions == -1, as_tuple=False).flatten()
    lengths = (ends - starts).tolist()
    lengths_ms = [length * 1000.0 / protocol.sample_rate for length in lengths]
    missing_samples = int(missing.sum())

    return MissingRegionSummary(
        total_samples=time_observed.numel(),
        missing_samples=missing_samples,
        missing_fraction=missing_samples / time_observed.numel(),
        burst_count=len(lengths),
        burst_lengths_samples=lengths,
        burst_lengths_ms=lengths_ms,
        mean_burst_ms=sum(lengths_ms) / len(lengths_ms) if lengths_ms else 0.0,
        maximum_burst_ms=max(lengths_ms, default=0.0),
    )


def write_waveform_mask_svg(
    path: Path,
    clean: torch.Tensor,
    degraded_by_label: dict[str, tuple[torch.Tensor, torch.Tensor]],
    protocol: DegradationProtocol = DEFAULT_PROTOCOL,
) -> None:
    """Write a dependency-free overview of waveforms and temporal loss masks."""
    if clean.ndim != 1 or clean.numel() == 0:
        raise ValueError("clean must be a non-empty one-dimensional waveform")
    width, row_height, left, right = 1200, 170, 85, 25
    plot_width = width - left - right
    height = 55 + row_height * (1 + len(degraded_by_label))
    amplitude = max(float(clean.abs().max()), 1e-6)

    def waveform_path(values: torch.Tensor, center: float) -> str:
        point_count = min(plot_width, values.numel())
        indices = torch.linspace(0, values.numel() - 1, point_count).long()
        sampled = values[indices]
        coordinates = []
        for index, value in enumerate(sampled.tolist()):
            x = left + index * plot_width / max(point_count - 1, 1)
            y = center - (value / amplitude) * 52
            coordinates.append(f"{x:.1f},{y:.1f}")
        return " ".join(coordinates)

    rows = [("clean", clean, torch.ones_like(clean, dtype=torch.bool))]
    rows.extend((label, waveform, mask) for label, (waveform, mask) in degraded_by_label.items())
    elements = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            '<style>text{font-family:system-ui,sans-serif;fill:#20242a}.label{font-weight:600}'
            '.axis{stroke:#bbc1c9;stroke-width:1}'
            '.wave{fill:none;stroke:#155eef;stroke-width:1.2}'
            '.missing{fill:#ef4444;fill-opacity:.22}</style>'
        ),
        '<text x="20" y="28" font-size="18" font-weight="700">Gilbert–Elliott temporal loss diagnostic</text>',
        '<text x="20" y="47" font-size="12">Red regions are missing; blue is the resulting waveform.</text>',
    ]
    for row_index, (label, waveform, observed) in enumerate(rows):
        if waveform.shape != clean.shape or observed.shape != clean.shape:
            raise ValueError(f"Shape mismatch in row {label!r}")
        top = 60 + row_index * row_height
        center = top + 75
        elements.append(f'<text class="label" x="18" y="{center + 5}" font-size="13">{escape(label)}</text>')
        elements.append(f'<line class="axis" x1="{left}" y1="{center}" x2="{left + plot_width}" y2="{center}"/>')
        missing = (~observed).to(dtype=torch.int8)
        transitions = torch.nn.functional.pad(missing, (1, 1))
        transitions = transitions[1:] - transitions[:-1]
        starts = torch.nonzero(transitions == 1, as_tuple=False).flatten().tolist()
        ends = torch.nonzero(transitions == -1, as_tuple=False).flatten().tolist()
        for start, end in zip(starts, ends, strict=True):
            x = left + start / clean.numel() * plot_width
            region_width = max((end - start) / clean.numel() * plot_width, 1.0)
            elements.append(
                f'<rect class="missing" x="{x:.1f}" y="{top + 12}" '
                f'width="{region_width:.1f}" height="126"/>'
            )
        elements.append(f'<polyline class="wave" points="{waveform_path(waveform, center)}"/>')
        duration = clean.numel() / protocol.sample_rate
        elements.append(f'<text x="{left}" y="{top + 155}" font-size="11">0 s</text>')
        elements.append(
            f'<text x="{left + plot_width - 32}" y="{top + 155}" font-size="11">{duration:.1f} s</text>'
        )
    elements.append("</svg>")
    Path(path).write_text("\n".join(elements) + "\n", encoding="utf-8")
