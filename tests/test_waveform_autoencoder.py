import torch

from speech_restore.losses import WaveformCodecLoss
from speech_restore.models import (
    ResidualWaveformVQVAE,
    Snake1d,
    WaveformAutoencoder,
    WaveformVQVAE,
)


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


def test_normalized_factorized_waveform_vq_vae() -> None:
    model = WaveformVQVAE(
        base_channels=4,
        latent_dim=8,
        strides=(2, 4, 5, 8),
        codebook_size=16,
        code_dim=4,
    )
    waveform = torch.randn(2, 3200).tanh()
    lengths = torch.tensor([3200, 2711])
    with torch.no_grad():
        latent, latent_lengths = model.autoencoder.encode(waveform, lengths)
        model.quantizer.initialize_from_data(latent, latent_lengths)
    output = model(waveform, lengths)
    assert output.waveform.shape == waveform.shape
    assert output.code_indices.shape == (2, output.encoded.shape[-1])
    assert 1 <= int(output.active_codes) <= 16
    assert torch.isfinite(output.perplexity)
    objective = output.waveform.abs().mean() + output.codebook_loss
    objective = objective + model.commitment_weight * output.commitment_loss
    objective.backward()
    assert model.quantizer.project_in.weight.grad is not None
    assert model.quantizer.codebook.weight.grad is not None


def test_factorized_vq_supports_soft_to_hard_transition() -> None:
    model = WaveformVQVAE(
        base_channels=4,
        latent_dim=8,
        strides=(2, 4, 5, 8),
        codebook_size=16,
        code_dim=4,
    )
    waveform = torch.randn(1, 3200).tanh()
    lengths = torch.tensor([3000])
    with torch.no_grad():
        latent, latent_lengths = model.autoencoder.encode(waveform, lengths)
        model.quantizer.initialize_from_data(latent, latent_lengths)
        continuous = model(waveform, lengths, quantization_mix=0.0).waveform
        halfway = model(waveform, lengths, quantization_mix=0.5).waveform
        discrete = model(waveform, lengths, quantization_mix=1.0).waveform
    assert continuous.shape == halfway.shape == discrete.shape == waveform.shape
    assert not torch.equal(continuous, discrete)
    with torch.no_grad():
        try:
            model(waveform, lengths, quantization_mix=1.1)
        except ValueError as error:
            assert "quantization_mix" in str(error)
        else:
            raise AssertionError("Invalid quantization mix should be rejected")


def test_residual_waveform_vq_supports_variable_bitrate() -> None:
    model = ResidualWaveformVQVAE(
        base_channels=4,
        latent_dim=8,
        strides=(2, 4, 5, 8),
        num_quantizers=3,
        codebook_size=16,
        code_dim=4,
    )
    waveform = torch.randn(2, 3200).tanh()
    lengths = torch.tensor([3200, 2800])
    with torch.no_grad():
        latent, latent_lengths = model.autoencoder.encode(waveform, lengths)
        model.initialize_codebooks(latent, latent_lengths)
    one = model(waveform, lengths, num_quantizers=1)
    three = model(waveform, lengths, num_quantizers=3)
    assert one.code_indices.shape[1] == 1
    assert three.code_indices.shape[1] == 3
    assert three.perplexities.shape == three.active_codes.shape == (3,)
    objective = three.waveform.abs().mean() + three.codebook_loss
    objective = objective + model.commitment_weight * three.commitment_loss
    objective.backward()
    assert all(quantizer.codebook.weight.grad is not None for quantizer in model.quantizers)
