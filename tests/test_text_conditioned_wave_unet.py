import pytest
import torch

from speech_restore.models import PhonemeConditionedWaveUNet, TemporallyAlignedPhonemeWaveUNet
from speech_restore.text import PhonemeVocabulary, collate_phoneme_sequences


def build_model() -> PhonemeConditionedWaveUNet:
    return PhonemeConditionedWaveUNet(
        vocabulary_size=12,
        base_channels=2,
        levels=2,
        block_dilations=(1,),
        context_dilations=(1,),
        text_dimension=12,
        text_layers=1,
        semantic_layers=1,
        attention_heads=3,
        feedforward_dimension=24,
        semantic_stride=4,
        dropout=0.0,
    )


def test_phoneme_vocabulary_is_stable_and_rejects_silent_truncation() -> None:
    vocabulary = PhonemeVocabulary.build(["HH AH L OW", "W ER L D"])
    assert vocabulary == PhonemeVocabulary.from_dict(vocabulary.to_dict())
    ids, padding = collate_phoneme_sequences(
        [vocabulary.encode("HH AH L OW"), vocabulary.null_sequence()]
    )
    assert ids.shape == padding.shape == (2, 6)
    assert padding[1, -1]
    with pytest.raises(ValueError):
        vocabulary.encode("HH AH L OW", maximum_tokens=3)


def test_conditioned_model_preserves_observed_samples_and_uses_text() -> None:
    torch.manual_seed(17)
    model = build_model().eval()
    waveform = torch.randn(2, 640).tanh()
    lengths = torch.tensor([640, 580])
    valid = torch.arange(640)[None, :] < lengths[:, None]
    observed = valid.clone()
    observed[:, 160:400] = False
    degraded = waveform.masked_fill(~observed, 0)
    first_ids = torch.tensor([[1, 6, 7, 3], [1, 8, 9, 3]])
    second_ids = torch.tensor([[1, 10, 11, 3], [1, 6, 7, 3]])
    padding = torch.zeros_like(first_ids, dtype=torch.bool)
    with torch.no_grad():
        first = model(degraded, observed, valid, first_ids, padding, lengths)
        second = model(degraded, observed, valid, second_ids, padding, lengths)
    assert torch.equal(first.restored_waveform[observed], degraded[observed])
    assert torch.count_nonzero(first.restored_waveform[~valid]) == 0
    assert not torch.equal(first.predicted_waveform, second.predicted_waveform)


def test_text_path_receives_missing_region_gradients() -> None:
    model = build_model()
    clean = torch.randn(1, 640).tanh()
    valid = torch.ones_like(clean, dtype=torch.bool)
    observed = valid.clone()
    observed[:, 160:400] = False
    degraded = clean.masked_fill(~observed, 0)
    ids = torch.tensor([[1, 6, 7, 3]])
    padding = torch.zeros_like(ids, dtype=torch.bool)
    output = model(degraded, observed, valid, ids, padding, torch.tensor([640]))
    output.restored_waveform[~observed].abs().mean().backward()
    assert model.phoneme_embedding.weight.grad is not None
    assert model.semantic_blocks[0].cross_attention.in_proj_weight.grad is not None
    assert model.gate_logit.grad is not None


def test_temporally_aligned_model_preserves_audio_and_uses_local_phones() -> None:
    torch.manual_seed(23)
    model = TemporallyAlignedPhonemeWaveUNet(
        vocabulary_size=12,
        pad_id=0,
        base_channels=2,
        levels=2,
        block_dilations=(1,),
        context_dilations=(1,),
        phoneme_dimension=8,
        conditioning_layers=2,
        dropout=0.0,
    )
    clean = torch.randn(2, 640).tanh()
    lengths = torch.tensor([640, 590])
    valid = torch.arange(640)[None, :] < lengths[:, None]
    observed = valid.clone()
    observed[:, 160:400] = False
    degraded = clean.masked_fill(~observed, 0)
    first_ids = torch.full_like(degraded, 6, dtype=torch.long)
    second_ids = first_ids.clone()
    second_ids[:, 160:400] = 9
    first = model(degraded, observed, valid, first_ids, lengths)
    second = model(degraded, observed, valid, second_ids, lengths)
    assert torch.equal(first.restored_waveform[observed], degraded[observed])
    assert torch.count_nonzero(first.restored_waveform[~valid]) == 0
    assert not torch.equal(first.predicted_waveform, second.predicted_waveform)
    second.restored_waveform[~observed & valid].abs().mean().backward()
    assert model.phoneme_embedding.weight.grad is not None
    assert model.film.weight.grad is not None
    assert model.gate_logit.grad is not None
