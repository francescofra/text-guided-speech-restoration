import torch

from speech_restore.losses import ContinuousVAELoss, stft_ri
from speech_restore.models import ContinuousSpeechVAE


def test_continuous_vae_shapes_sampling_and_gradient() -> None:
    torch.manual_seed(19)
    model = ContinuousSpeechVAE(base_channels=8, latent_dim=12)
    clean_ri = torch.randn(2, 257, 17, 2) * 0.01
    lengths = torch.tensor([2048, 1800])

    deterministic = model(clean_ri, lengths, sample=False)
    sampled = model(clean_ri, lengths, sample=True)

    assert deterministic.reconstructed_spectrogram_ri.shape == clean_ri.shape
    assert deterministic.mu.shape == deterministic.logvar.shape
    assert deterministic.mu.shape[-1] == 12
    assert deterministic.latent_valid is not None
    assert torch.equal(deterministic.latent, deterministic.mu)
    assert not torch.equal(sampled.latent, sampled.mu)
    assert torch.allclose(
        deterministic.logvar,
        torch.full_like(deterministic.logvar, -4.0),
        atol=1e-5,
    )

    sampled.reconstructed_spectrogram_ri.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_vae_loss_is_finite_and_exact_reconstruction_has_zero_reconstruction_loss() -> None:
    torch.manual_seed(23)
    lengths = torch.tensor([4096, 3072])
    clean = torch.zeros(2, int(lengths.max()))
    clean[0, : lengths[0]] = torch.randn(int(lengths[0])) * 0.1
    clean[1, : lengths[1]] = torch.randn(int(lengths[1])) * 0.1
    target = stft_ri(clean, lengths)
    valid_samples = torch.arange(clean.shape[1])[None, :] < lengths[:, None]
    mu = torch.zeros(2, 9, 8)
    logvar = torch.zeros_like(mu)
    latent_valid = torch.ones(2, 9, dtype=torch.bool)

    losses = ContinuousVAELoss()(
        target,
        clean,
        mu,
        logvar,
        latent_valid,
        valid_samples,
        lengths,
        beta=1e-3,
    )
    assert torch.isfinite(losses.total)
    assert losses.reconstruction.item() < 1e-5
    assert losses.kl.item() == 0.0
