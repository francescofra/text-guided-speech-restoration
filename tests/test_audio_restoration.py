import torch

from speech_restore.losses import RestorationLoss, istft_from_ri, stft_ri
from speech_restore.models import AudioOnlyRestorer


def test_variable_length_stft_istft_round_trip() -> None:
    torch.manual_seed(7)
    lengths = torch.tensor([4096, 3000])
    waveforms = torch.zeros(2, int(lengths.max()))
    waveforms[0, : lengths[0]] = torch.randn(int(lengths[0])) * 0.1
    waveforms[1, : lengths[1]] = torch.randn(int(lengths[1])) * 0.1

    spectrum = stft_ri(waveforms, lengths)
    reconstructed = istft_from_ri(spectrum, lengths)

    assert spectrum.shape == (2, 257, 33, 2)
    assert reconstructed.shape == waveforms.shape
    for index, length in enumerate(lengths.tolist()):
        assert torch.allclose(reconstructed[index, :length], waveforms[index, :length], atol=1e-5)


def test_model_shapes_and_gradient_flow() -> None:
    torch.manual_seed(11)
    model = AudioOnlyRestorer(
        base_channels=8,
        latent_dim=16,
        temporal_layers=1,
        temporal_heads=4,
        temporal_ffn_dim=32,
        temporal_dropout=0.0,
    )
    degraded = torch.randn(2, 257, 17, 2) * 0.01
    observed = torch.ones(2, 257, 17, dtype=torch.bool)
    observed[:, 100:, 5:9] = False

    lengths = torch.tensor([2048, 1800])
    output = model(degraded, observed, lengths)
    assert output.restored_spectrogram_ri.shape == degraded.shape
    assert output.residual_spectrogram_ri.shape == degraded.shape
    assert output.latent.shape[0] == degraded.shape[0]
    assert output.latent.shape[-1] == 16
    assert torch.equal(output.restored_spectrogram_ri[observed], degraded[observed])
    assert torch.count_nonzero(output.residual_spectrogram_ri[observed]) == 0

    # Zero-initialized residual makes the untrained model an exact copy baseline.
    assert torch.equal(output.restored_spectrogram_ri, degraded)

    output.restored_spectrogram_ri.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_restoration_loss_is_near_zero_for_exact_target() -> None:
    torch.manual_seed(13)
    lengths = torch.tensor([4096, 3072])
    clean = torch.zeros(2, int(lengths.max()))
    clean[0, : lengths[0]] = torch.randn(int(lengths[0])) * 0.1
    clean[1, : lengths[1]] = torch.randn(int(lengths[1])) * 0.1
    target = stft_ri(clean, lengths)
    observed = torch.ones(target.shape[:3], dtype=torch.bool)
    observed[:, 120:, 4:8] = False
    valid_samples = torch.arange(clean.shape[1])[None, :] < lengths[:, None]

    losses = RestorationLoss()(target, clean, observed, valid_samples, lengths)
    assert losses.total.item() < 1e-5
