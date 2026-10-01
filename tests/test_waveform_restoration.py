import torch

from speech_restore.losses import WaveformRestorationLoss
from speech_restore.models import WaveformInpaintingNetwork, WaveUNetInpaintingNetwork


def build_model() -> WaveformInpaintingNetwork:
    return WaveformInpaintingNetwork(
        base_channels=4, latent_dim=8, strides=(2, 4, 5, 8), context_dilations=(1, 3)
    )


def test_waveform_inpainting_preserves_observed_samples_and_padding() -> None:
    model = build_model()
    clean = torch.randn(2, 4_000).tanh()
    lengths = torch.tensor([4_000, 3_100])
    valid = torch.arange(clean.shape[1])[None, :] < lengths[:, None]
    observed = valid.clone()
    observed[:, 1_000:1_640] = False
    degraded = clean.clone()
    degraded[~observed] = 0
    output = model(degraded, observed, valid, lengths)
    assert output.restored_waveform.shape == clean.shape
    assert torch.equal(output.restored_waveform[observed & valid], degraded[observed & valid])
    assert torch.count_nonzero(output.restored_waveform[~valid]) == 0


def test_waveform_inpainting_receives_gradients_from_missing_regions() -> None:
    model = build_model()
    clean = torch.randn(1, 4_000).tanh()
    lengths = torch.tensor([4_000])
    valid = torch.ones_like(clean, dtype=torch.bool)
    observed = valid.clone()
    observed[:, 1_000:2_000] = False
    degraded = clean.clone()
    degraded[~observed] = 0
    output = model(degraded, observed, valid, lengths)
    loss = WaveformRestorationLoss(fft_sizes=(256, 512))(
        output.restored_waveform, clean, observed, valid, lengths
    )
    assert torch.isfinite(loss.total) and loss.missing_waveform_l1 > 0
    assert loss.observed_waveform_l1 == 0
    loss.total.backward()
    assert model.backbone.input.weight.grad is not None
    assert model.backbone.output[1].weight.grad is not None


def test_mask_changes_prediction_for_the_same_waveform() -> None:
    torch.manual_seed(7)
    model = build_model().eval()
    waveform = torch.randn(1, 3_200).tanh()
    valid = torch.ones_like(waveform, dtype=torch.bool)
    first_mask = valid.clone()
    second_mask = valid.clone()
    second_mask[:, 800:1_600] = False
    with torch.no_grad():
        first = model(waveform, first_mask, valid).predicted_waveform
        second = model(waveform, second_mask, valid).predicted_waveform
    assert not torch.equal(first, second)


def test_audio_changes_prediction_for_the_same_masks() -> None:
    torch.manual_seed(11)
    model = build_model().eval()
    first_audio = torch.randn(1, 3_200).tanh()
    second_audio = first_audio.roll(137, dims=-1)
    valid = torch.ones_like(first_audio, dtype=torch.bool)
    observed = valid.clone()
    observed[:, 800:1_600] = False
    first_audio = first_audio.masked_fill(~observed, 0)
    second_audio = second_audio.masked_fill(~observed, 0)
    with torch.no_grad():
        first = model(first_audio, observed, valid).predicted_waveform
        second = model(second_audio, observed, valid).predicted_waveform
    assert not torch.equal(first, second)


def test_wave_unet_preserves_observed_samples_and_has_low_temporal_compression() -> None:
    model = WaveUNetInpaintingNetwork(
        base_channels=2,
        levels=2,
        block_dilations=(1,),
        context_dilations=(1, 3),
    )
    clean = torch.randn(2, 3_203).tanh()
    lengths = torch.tensor([3_203, 2_901])
    valid = torch.arange(clean.shape[1])[None, :] < lengths[:, None]
    observed = valid.clone()
    observed[:, 800:1_440] = False
    degraded = clean.masked_fill(~observed, 0)
    output = model(degraded, observed, valid, lengths)
    assert model.hop_length == 4
    assert output.restored_waveform.shape == clean.shape
    assert torch.equal(output.restored_waveform[observed & valid], degraded[observed & valid])
    assert torch.count_nonzero(output.restored_waveform[~valid]) == 0
    assert output.latent_lengths is not None
    output.restored_waveform.square().mean().backward()
    assert model.input.weight.grad is not None
