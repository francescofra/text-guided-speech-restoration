import torch

from speech_restore.losses import WaveformCodecLoss
from speech_restore.models import Snake1d, WaveformAutoencoder


def test_snake_preserves_shape_and_gradients() -> None:
    inputs = torch.randn(2, 4, 32, requires_grad=True)
    output = Snake1d(4)(inputs)
    assert output.shape == inputs.shape
    output.mean().backward()
    assert inputs.grad is not None


def test_waveform_autoencoder_forward_and_loss() -> None:
    model = WaveformAutoencoder(base_channels=4, latent_dim=8, strides=(2, 4, 5, 8))
    waveform = torch.randn(2, 16000).tanh()
    lengths = torch.tensor([16000, 13721])
    valid = torch.arange(waveform.shape[1])[None, :] < lengths[:, None]
    output = model(waveform, lengths)
    assert output.waveform.shape == waveform.shape
    assert output.latent.shape[:2] == (2, 8)
    assert output.latent_lengths is not None
    loss = WaveformCodecLoss(fft_sizes=(256, 512), complex_weight=1.0)(
        output.waveform, waveform, valid, lengths
    )
    assert torch.isfinite(loss.total)
    assert torch.isfinite(loss.multiscale_complex_l1)
    loss.total.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
