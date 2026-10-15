import torch

from speech_restore.alignment import forced_align_ctc


def test_ctc_alignment_recovers_known_monotonic_spans() -> None:
    probabilities = torch.full((7, 4), 0.01)
    labels = [0, 1, 1, 0, 2, 2, 0]
    for frame, label in enumerate(labels):
        probabilities[frame, label] = 0.97
    spans = forced_align_ctc(probabilities.log(), [1, 2], blank_id=0)
    assert [(span.start_frame, span.end_frame) for span in spans] == [(1, 3), (4, 6)]


def test_ctc_alignment_handles_repeated_tokens_with_blank() -> None:
    probabilities = torch.full((5, 3), 0.01)
    labels = [0, 1, 0, 1, 0]
    for frame, label in enumerate(labels):
        probabilities[frame, label] = 0.98
    spans = forced_align_ctc(probabilities.log(), [1, 1], blank_id=0)
    assert spans[0].end_frame <= spans[1].start_frame


def test_ctc_alignment_validates_inputs() -> None:
    emissions = torch.log_softmax(torch.randn(2, 4), dim=-1)
    try:
        forced_align_ctc(emissions, [1, 2, 3], blank_id=0)
    except ValueError as error:
        assert "fewer CTC frames" in str(error)
    else:
        raise AssertionError("Invalid alignment should fail")
