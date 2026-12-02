# System Contract and Model Architectures

## Objective

Offline **text-guided speech inpainting** at 16 kHz:

```text
degraded waveform + observed-sample mask + transcript -> restored waveform
```

The final benchmark compares three model families under an identical batch contract, speaker-disjoint splits, and 7 evaluation metrics: **Audio-Only Baseline (`Wave-U-Net 05b`)**, **Method A (`Mini-FlowSE 16 kHz`, 14M trainable backbone from scratch + frozen WavLM/HiFi-GAN)**, and **Method B (`F5-TTS Hybrid`, 337M frozen pretrained reference + trained `Wave-U-Net 05b`)**.

---

## Batch Contract and Anti-Leakage Guarantee

- `clean_waveform [B, T]` — used **exclusively** as training target and for post-inference metric computation (never passed to predictors during inference);
- `degraded_waveform [B, T]` — 16 kHz waveform with erased temporal gaps zeroed out;
- `time_observed [B, T]` — boolean mask (`True` on observed samples, `False` inside gaps);
- `valid_samples [B, T]` — boolean mask (`True` on valid audio, `False` on padding);
- `text: list[str]` — conditioning transcript (`oracle`, `noisy_asr`, `null`, or `shuffled`);
- `lengths [B]`.

Analysis metadata (`id`, `regime`, degradation parameters) never enter the model. For `Method B`, `verify_anti_leakage_signature` checks at runtime that the generator receives only `(degraded_24k, edit_mask, texts)`.

### Bit-Exact Observed-Region Recomposition

In both Method A (`compose_observed_waveform=True`) and Method B (`F5TTSInpaintingWrapper`), observed samples are preserved **bit-exactly** (`observed_max_error == 0.0`) via `in_gap_boundary_align_and_blend`, which applies RMS/boundary alignment strictly inside gaps with a short anti-click edge crossfade.

---

## 1. Audio-Only Baseline — `Wave-U-Net 05b`

- **Module:** [`src/speech_restore/models/waveform_restoration.py`](src/speech_restore/models/waveform_restoration.py) (`WaveUNetInpaintingNetwork`).
- **Architecture:** 1-D temporal U-Net with four 2× downsampling stages (16× total compression), encoder–decoder skip connections, and a non-causal dilated bottleneck.
- **Input:** 3 channels `[degraded_waveform, time_observed, valid_samples]` (no text).
- **Role:** Strong waveform baseline and short-gap/edge stabilizer inside Method B Hybrid.

---

## 2. Method A — `Mini-FlowSE 16 kHz` (14M Trainable Backbone from Scratch)

- **Module:** [`src/speech_restore/models/mini_flowse.py`](src/speech_restore/models/mini_flowse.py) (`MiniFlowSE`, `HiFiGAN16kMelExtractor`, `HiFiGAN16kVocoderWrapper`).
- **Configs:** `configs/inpainting/ablation_{1,2,3}_*.json` (8.61M audio-only; 14.00M text-naive; 14.01M full).
- **Native 16 kHz Representation and Vocoder:**
  - 80-bin Slaney Log-Mel at 16 kHz (`hop=256`, `win=1024`, `n_fft=1024`, `mel_mean=-4.86`, `mel_std=2.27`), avoiding 16→24→16 kHz resampling.
  - Frozen `speechbrain/tts-hifigan-libritts-16kHz` vocoder with symmetric cropping of its `5`-frame `inference_padding` (1,280 samples = 80 ms), raising the copy-synthesis ceiling to `UTMOS 4.023 / PESQ 3.030 / STOI 0.895`.
- **Generative Formulation:** `x1`-residual Optimal-Transport Conditional Flow Matching (OT-CFM) trained with a masked hybrid `L1 + 0.5 * MSE` objective on a 6-layer Transformer backbone (`hidden_dim=320`, 8 heads, `ff_dim=896`), integrated at inference with a `10`-step `midpoint` ODE solver.
- **Multimodal Conditioning:**
  - Contextual acoustic features from frozen `microsoft/wavlm-base-plus` (projected to 128-d; averaged uniformly across 13 layers in the frozen Kaggle runs, with learnable `ssl_layer_weights` gradient flow fixed post-freeze in `src/`).
  - Phonetic encoder (`EnglishPhonemizer` + 2-layer Transformer) fused via Cross-Attention.
- **4 Anti-Collapse Mechanisms (`ablation_3` vs. `ablation_2`):**
  1. **Temporal masking during training** (`p=0.70`, `100–250 ms` spans zeroed on the waveform entering WavLM in frozen runs, and also prior to Mel extraction post-freeze in `src/`);
  2. **4× missing-frame loss weighting** (`masked_loss_weight=4.0`);
  3. **Auxiliary CTC Phoneme Alignment Loss** (`ctc_loss_weight=0.25`, converging from `2.381` to `0.062`);
  4. **20% text dropout + Classifier-Free Guidance (`CFG = 1.5`)** selected via validation sweep.

---

## 3. Method B — `F5-TTS Hybrid` (337M Pretrained Reference)

- **Module:** [`src/speech_restore/models/pretrained_restoration.py`](src/speech_restore/models/pretrained_restoration.py) (`F5TTSInpaintingWrapper`).
- **Backbone:** `SWivid/F5-TTS` (`F5TTS_v1_Base`, `337,096,804` frozen parameters, DiT + ConvNeXt text refinement + `Vocos 24 kHz`, `NFE=16`, `CFG=2.0`, `sway=-1.0`, `target_rms=0.1` normalization estimated strictly on observed samples).
- **Hybrid Blending:** Combines zero-shot `F5-TTS` (dominant in the interior of long semantic gaps, `max_pretrained_weight=0.85`) with our trained `Wave-U-Net 05b` (stabilizing micro-gaps and transition edges) via a fixed heuristic duration/cosine window, followed by bit-exact recomposition (`observed_max_error == 0.0`).

---

## 4. Evaluation Suite and Active Modules

- **Unified evaluation:** [`src/speech_restore/training/gsr_eval.py`](src/speech_restore/training/gsr_eval.py) + [`src/speech_restore/training/gsr_runner.py`](src/speech_restore/training/gsr_runner.py) + [`src/speech_restore/training/text_metrics.py`](src/speech_restore/training/text_metrics.py).
- **7 Metrics:** `WER`, `CER` (`openai/whisper-base`, wrapped in `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` in the frozen `test` pass), `UTMOS` (`utmos22_strong`), wideband `PESQ` (16 kHz), `STOI`, phase-invariant `LSD (dB)`, and `SI-SDR (dB)` + **Clip-Level Paired Percentile Bootstrap 95% CIs** (`5,000` resamples, within-model and cross-model).
- **Core active modules:** `data/{manifest,shards,degradation,gsr_degradation}.py`, `models/{waveform_restoration,mini_flowse,pretrained_restoration}.py`, `losses/{waveform_codec,waveform_restoration}.py`, `training/{metrics,text_metrics,gsr_eval,gsr_runner,checkpointing}.py`.
