"""Viterbi forced alignment for CTC frame log-probabilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CTCAlignmentSpan:
    token_index: int
    token_id: int
    start_frame: int
    end_frame: int
    mean_log_probability: float


def forced_align_ctc(
    log_probabilities: torch.Tensor,
    token_ids: list[int],
    *,
    blank_id: int,
) -> list[CTCAlignmentSpan]:
    """Align a known token sequence to ``[frames, vocabulary]`` CTC emissions."""
    if log_probabilities.ndim != 2:
        raise ValueError("log_probabilities must have shape [frames,vocabulary]")
    if not token_ids:
        raise ValueError("token_ids cannot be empty")
    if log_probabilities.shape[0] < len(token_ids):
        raise ValueError("There are fewer CTC frames than target tokens")
    if blank_id < 0 or blank_id >= log_probabilities.shape[1]:
        raise ValueError("blank_id is outside the emission vocabulary")
    if any(token < 0 or token >= log_probabilities.shape[1] for token in token_ids):
        raise ValueError("A target token is outside the emission vocabulary")

    device = log_probabilities.device
    states = 2 * len(token_ids) + 1
    labels = torch.full((states,), blank_id, dtype=torch.long, device=device)
    labels[1::2] = torch.tensor(token_ids, dtype=torch.long, device=device)
    negative_infinity = torch.tensor(float("-inf"), device=device)
    previous = torch.full((states,), negative_infinity, device=device)
    previous[0] = log_probabilities[0, blank_id]
    previous[1] = log_probabilities[0, token_ids[0]]
    backpointers = torch.full(
        (log_probabilities.shape[0], states), -1, dtype=torch.int32, device=device
    )

    for frame in range(1, log_probabilities.shape[0]):
        current = torch.full_like(previous, negative_infinity)
        for state in range(states):
            candidates = [(previous[state], state)]
            if state >= 1:
                candidates.append((previous[state - 1], state - 1))
            if (
                state >= 2
                and state % 2 == 1
                and labels[state] != labels[state - 2]
            ):
                candidates.append((previous[state - 2], state - 2))
            scores = torch.stack([candidate[0] for candidate in candidates])
            best = int(scores.argmax())
            best_score, best_state = candidates[best]
            current[state] = best_score + log_probabilities[frame, labels[state]]
            backpointers[frame, state] = best_state
        previous = current

    final_candidates = [states - 1, states - 2]
    final_scores = torch.stack([previous[state] for state in final_candidates])
    state = final_candidates[int(final_scores.argmax())]
    path = [state]
    for frame in range(log_probabilities.shape[0] - 1, 0, -1):
        state = int(backpointers[frame, state])
        if state < 0:
            raise RuntimeError("CTC backtracking reached an invalid state")
        path.append(state)
    path.reverse()

    spans = []
    for token_index, token_id in enumerate(token_ids):
        token_state = 2 * token_index + 1
        frames = [frame for frame, value in enumerate(path) if value == token_state]
        if not frames:
            raise RuntimeError(f"CTC alignment omitted target token {token_index}")
        scores = log_probabilities[frames, token_id]
        spans.append(
            CTCAlignmentSpan(
                token_index=token_index,
                token_id=token_id,
                start_frame=frames[0],
                end_frame=frames[-1] + 1,
                mean_log_probability=float(scores.mean()),
            )
        )
    return spans
