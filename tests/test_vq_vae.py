import torch

from speech_restore.losses import VQVAELoss
from speech_restore.models import (
    EMAEuclideanVectorQuantizer,
    EMASpeechVQVAE,
    EuclideanVectorQuantizer,
    StandardSpeechVQVAE,
)


def test_euclidean_quantizer_shapes_and_gradients() -> None:
    quantizer = EuclideanVectorQuantizer(16, 8)
    encoded = torch.randn(2, 5, 8, requires_grad=True)
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    quantized, indices, codebook, commitment, _, perplexity, active = quantizer(encoded, valid)
    assert quantized.shape == encoded.shape
    assert indices.shape == valid.shape
    assert 1 <= int(active) <= 16
    assert 1.0 <= float(perplexity) <= 16.0
    (quantized.mean() + codebook + commitment).backward()
    assert encoded.grad is not None
    assert quantizer.embedding.weight.grad is not None


def test_standard_vq_vae_forward_and_loss() -> None:
    model = StandardSpeechVQVAE(base_channels=4, latent_dim=8, codebook_size=16)
    spectrogram = torch.randn(2, 257, 17, 2)
    lengths = torch.tensor([2048, 1792])
    output = model(spectrogram, lengths)
    assert output.reconstructed_spectrogram_ri.shape == spectrogram.shape
    assert output.code_indices.shape == output.latent_valid.shape
    clean = torch.randn(2, 2048)
    valid = torch.arange(2048)[None, :] < lengths[:, None]
    loss = VQVAELoss()(output, clean, valid, lengths)
    assert torch.isfinite(loss.total)
    loss.total.backward()


def test_ema_quantizer_updates_without_embedding_gradients() -> None:
    quantizer = EMAEuclideanVectorQuantizer(16, 8, dead_code_check_interval=2)
    encoded = torch.randn(2, 12, 8, requires_grad=True)
    before = quantizer.embedding.weight.detach().clone()
    quantized, _, _, commitment, _, _, _ = quantizer(encoded)
    (quantized.mean() + 0.25 * commitment).backward()
    assert encoded.grad is not None
    assert quantizer.embedding.weight.grad is None
    assert not torch.equal(before, quantizer.embedding.weight)


def test_ema_vq_vae_forward() -> None:
    model = EMASpeechVQVAE(base_channels=4, latent_dim=8, codebook_size=16)
    spectrogram = torch.randn(2, 257, 17, 2)
    output = model(spectrogram, torch.tensor([2048, 1792]))
    assert output.reconstructed_spectrogram_ri.shape == spectrogram.shape
    assert torch.isfinite(output.commitment_loss)
