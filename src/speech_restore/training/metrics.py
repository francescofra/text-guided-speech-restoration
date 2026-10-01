from __future__ import annotations

import torch


def masked_si_sdr(
    estimate: torch.Tensor,
    target: torch.Tensor,
    valid_samples: torch.Tensor,
    *,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Mean scale-invariant SDR over a padded batch."""
    if estimate.shape != target.shape or valid_samples.shape != target.shape:
        raise ValueError("Estimate, target and valid-sample mask must have identical shapes")
    scores = []
    for prediction, reference, mask in zip(estimate, target, valid_samples, strict=True):
        prediction = prediction[mask] - prediction[mask].mean()
        reference = reference[mask] - reference[mask].mean()
        projection = (
            (prediction * reference).sum()
            / reference.square().sum().clamp_min(epsilon)
            * reference
        )
        ratio = projection.square().sum() / (prediction - projection).square().sum().clamp_min(
            epsilon
        )
        scores.append(10 * torch.log10(ratio.clamp_min(epsilon)))
    return torch.stack(scores).mean()
