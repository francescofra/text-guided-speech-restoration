from pathlib import Path

import pytest
import torch

from speech_restore.training import find_resume_checkpoint, masked_si_sdr


def test_masked_si_sdr_prefers_identical_signal() -> None:
    target = torch.tensor([[0.0, 1.0, -1.0, 0.5]])
    mask = torch.ones_like(target, dtype=torch.bool)
    identical = masked_si_sdr(target, target, mask)
    corrupted = masked_si_sdr(torch.tensor([[0.5, -1.0, 1.0, 0.0]]), target, mask)
    assert identical > corrupted


def test_resume_checkpoint_prefers_output_directory(tmp_path: Path) -> None:
    output = tmp_path / "output"
    search = tmp_path / "input"
    output.mkdir()
    search.mkdir()
    local = output / "latest.pt"
    attached = search / "latest.pt"
    local.touch()
    attached.touch()
    assert find_resume_checkpoint(output, [search], "latest.pt") == local


def test_resume_checkpoint_rejects_ambiguity(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "latest.pt").touch()
    with pytest.raises(RuntimeError, match="Ambiguous"):
        find_resume_checkpoint(output, [tmp_path], "latest.pt")
