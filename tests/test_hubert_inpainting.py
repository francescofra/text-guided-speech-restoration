from types import SimpleNamespace

import torch
from torch import nn

from speech_restore.models import HubertInpaintingNetwork


class TinyHubert(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.encoder = nn.Conv1d(1, hidden_size, kernel_size=320, stride=320)
        self.mask_embedding = nn.Parameter(torch.randn(hidden_size))

    @staticmethod
    def _get_feat_extract_output_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return torch.div(lengths, 320, rounding_mode="floor")

    def forward(
        self,
        waveform: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        mask_time_indices: torch.Tensor,
        return_dict: bool,
    ) -> SimpleNamespace:
        del attention_mask, return_dict
        hidden = self.encoder(waveform[:, None]).transpose(1, 2)
        hidden = torch.where(mask_time_indices[..., None], self.mask_embedding, hidden)
        return SimpleNamespace(last_hidden_state=hidden)


def build_model() -> HubertInpaintingNetwork:
    return HubertInpaintingNetwork(
        TinyHubert(),
        hidden_dim=16,
        context_layers=1,
        attention_heads=2,
        feedforward_dim=32,
        vocoder_channels=32,
    )


def test_hubert_inpainting_preserves_observed_samples_and_padding() -> None:
    model = build_model()
    clean = torch.randn(2, 3_200).tanh()
    lengths = torch.tensor([3_200, 2_880])
    valid = torch.arange(clean.shape[1])[None] < lengths[:, None]
    observed = valid.clone()
    observed[:, 960:1_600] = False
    degraded = clean.masked_fill(~observed, 0)

    output = model(degraded, observed, valid, lengths)

    assert output.restored_waveform.shape == clean.shape
    assert torch.equal(output.restored_waveform[observed & valid], degraded[observed & valid])
    assert torch.count_nonzero(output.restored_waveform[~valid]) == 0
    assert output.feature_lengths.tolist() == [10, 9]


def test_hubert_is_frozen_while_decoder_receives_missing_region_gradients() -> None:
    model = build_model()
    waveform = torch.randn(1, 3_200).tanh()
    valid = torch.ones_like(waveform, dtype=torch.bool)
    observed = valid.clone()
    observed[:, 960:1_920] = False
    degraded = waveform.masked_fill(~observed, 0)

    output = model(degraded, observed, valid)
    loss = (output.restored_waveform - waveform).abs()[~observed].mean()
    loss.backward()

    assert all(parameter.grad is None for parameter in model.hubert.parameters())
    assert model.acoustic_projection.weight.grad is not None
    assert model.vocoder.output[1].weight.grad is not None


def test_compact_state_excludes_hubert_and_restores_trainable_weights() -> None:
    model = build_model()
    state = {
        name: value.detach().clone() for name, value in model.trainable_state_dict().items()
    }
    assert state and not any(name.startswith("hubert.") for name in state)
    expected = model.acoustic_projection.weight.detach().clone()
    with torch.no_grad():
        model.acoustic_projection.weight.zero_()
    model.load_trainable_state_dict(state)
    assert torch.equal(model.acoustic_projection.weight, expected)
