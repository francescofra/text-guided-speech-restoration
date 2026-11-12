# Pretrained & Hybrid Speech Restoration Benchmark (`05d` & `06c`)

## 1. Scientific Rationale

Empirical results on the 2,048-train / 600-validation speaker-disjoint split (`seed=20260829`) revealed a fundamental trade-off between **from-scratch time-domain networks** and **large-scale pretrained generative speech models**:

1. **Wave-U-Net Audio-Only Baseline (`05b`)**:
   - Achieves **+12.25%** relative `missing_l1` improvement over `copy-input` (`CI95 [10.93%, 13.62%]`, win rate `83.5%`) and preserves phase continuity on short gaps (`mild` **+17.63%**).
   - However, because it has only 1.85M parameters trained from scratch on 2,048 clips, its predictions inside medium (`~100 ms`) and severe (`~160 ms`) bursts attenuate toward zero amplitude (`severe` **+6.55%**), leaving **Whisper Tiny WER at ~24.43% overall and ~39.34% on `severe`**.
2. **Custom Frozen-HuBERT Base (`05c`) & Global Cross-Attention (`06b`)**:
   - `05c` failed speaker-disjoint generalization (`-0.443%` `missing_l1` vs `copy-input`) because a 6.19M-parameter vocoder trained from scratch on 50 Hz features cannot reconstruct sample-level phase.
   - `06b` failed linguistic gates (`WER` `23.91%` correct vs `23.85%` null and `23.89%` shuffled) due to lack of pre-learned acoustic-phonetic synthesis priors and lack of explicit multi-gap alignment.
3. **Why Raw Zero-Shot Vocoders Alone Struggle on Sample-Wise L1**:
   - Pretrained neural vocoders (`HiFi-GAN` in `04d` HuBERT-Large, `Vocoder_DWO-L1` in `UniPASE`, `Vocos` in `F5-TTS`) generate realistic formants and phonetic content inside long bursts, improving phase-invariant spectral distance and ASR intelligibility (`WER`/`CER`).
   - However, neural vocoders synthesize phase stochastically and exhibit local RMS gain or DC offsets relative to the uncorrupted surrounding waveform, causing boundary clicks at burst edges and penalizing raw sample-level `missing_l1`.

---

## 2. In-Gap Boundary-Aligned & Hybrid Architecture (`pretrained_restoration.py`)

To achieve superior performance on **both** waveform fidelity (`missing_l1`, `SI-SDR`) **and** perceptual/linguistic quality (`missing_spectral_l1`, `missing_envelope_l1`, `Whisper WER/CER`) while maintaining **strict zero clean-audio leakage** and **`observed_max_error == 0.0`**, `src/speech_restore/models/pretrained_restoration.py` implements a five-stage **in-gap operator** (`in_gap_boundary_align_and_blend`) applied strictly on missing samples `~time_observed & valid_samples`:

0. **Observed-Collar Group-Delay Lag & Polarity Alignment**:
   Neural vocoders (`HiFi-GAN`, `Vocos`, `Vocoder_DWO-L1`) and resamplers introduce a small fractional/integer group delay ($\tau \in [-16, +16]$ samples $= \pm 1\text{ ms}$) and occasional carrier polarity inversion relative to the input waveform. For each burst $[s, e)$, the operator correlates the raw pretrained output against `degraded_waveform` **exclusively on the surrounding observed collars** $[s - W_{\text{collar}}, s) \cup [e, e + W_{\text{collar}}]$ (`time_observed == True`, zero clean leakage) to estimate and compensate the exact sample lag $\tau^*$ and carrier sign $p^* \in \{-1, +1\}$.
1. **Observed-Context Local DC & RMS Matching**:
   For each contiguous missing burst $[s, e)$, only the surrounding **observed** samples in $[s - W_{\text{ctx}}, e + W_{\text{ctx}}]$ ($W_{\text{ctx}} = 800$ samples $= 50\text{ ms}$) are inspected to match DC offset and local RMS energy (clamped in $[0.25, 3.5]$).
2. **Carrier Polarity Alignment**:
   Checks edge cosine correlation between the pretrained candidate and the phase-locked `Wave-U-Net (05b)` anchor; if the vocoder synthesized an inverted carrier ($r < -0.15$), polarity is inverted inside $[s, e)$.
3. **Raised-Cosine Endpoint Continuity Ramp**:
   Eliminates boundary step discontinuities at $s - 1$ and $e$ over $W_{\text{edge}} = 64$ samples ($4\text{ ms}$) strictly inside the gap.
4. **Duration- & Distance-Adaptive Hybrid Fusion**:
   Inside $[s, e)$ of length $L = e - s$:
   $$\hat{y}(t) = \bigl(1 - \alpha(t)\bigr)\,\hat{y}_{\text{Wave-U-Net}}(t) + \alpha(t)\,\hat{y}_{\text{PretrainedAligned}}(t)$$
   where $\alpha(t) = \alpha_{\text{len}}(L)\cdot w_{\text{interior}}(t)$ smoothly transitions from the phase-locked `Wave-U-Net` near burst boundaries and on 1-packet bursts ($20\text{ ms}$) to the pretrained model (`UniPASE` or `F5-TTS`) in the interior of multi-packet bursts ($60\text{--}160+\text{ ms}$).
5. **Bit-Exact Hard Composition**:
   $$\text{restored} = \operatorname{where}(\text{time\_observed} \land \text{valid\_samples},\; x_{\text{degraded}},\; \hat{y})$$
   guaranteeing `observed_max_error == 0.0`.

---

## 3. Pretrained Model Tracks & Controlled Comparison Protocol

| Stage / Notebook | Modality | Pretrained Backbone | Controlled Variants Evaluated on 600 Validation Clips (`05b`) |
|---|---|---|---|
| `04d` (`kaggle_04d_official_hubert_zero_shot.ipynb`) | Audio-Only | Official `jacquelm/speech-inpainting` (`HuBERT-Large` + `km500` + VCTK `HiFi-GAN`) | `copy_input`, `wave_unet_05b`, `official_zero_shot` (24-clip validation gate) |
| `05d` (`kaggle_05d_unipase_pretrained_pilot.ipynb`) | Audio-Only | `Xiaobin-Rong/unipase` (`DeWavLM-Omni` + `Adapter` + `Vocoder_DWO-L1`, 16 kHz PLC) | `copy_input`, `wave_unet_05b`, `unipase_aligned`, `unipase_hybrid_wave_unet` |
| `06c` (`kaggle_06c_f5tts_pretrained_text_guided_pilot.ipynb`) | Audio+Text | `SWivid/F5-TTS` (`F5TTS_v1_Base` DiT Flow-Matching + `Vocos`, 16 kHz $\leftrightarrow$ 24 kHz) | `copy_input`, `wave_unet_05b`, `f5_tts_correct`, `f5_hybrid_correct`, `f5_hybrid_null`, `f5_hybrid_shuffled` |

### Unified Evaluation Suite (`src/speech_restore/training/benchmark.py`)
Every model is evaluated on the exact same validation subset with:
- **Sample-level fidelity**: `missing_l1`, relative improvement vs `copy-input` and vs `wave_unet_05b` (5,000-sample paired bootstrap CI95), `SI-SDR`, `observed_max_error`.
- **Phase-invariant gap fidelity**: `missing_region_log_spectral_l1` (multi-resolution STFT log-magnitude L1 weighted strictly on missing frames) and `missing_region_envelope_l1` (10 ms amplitude envelope L1 inside gaps).
- **Linguistic intelligibility**: frozen `openai/whisper-tiny.en` (`WER` and `CER` overall and by severity `mild`, `medium`, `severe`, plus paired bootstrap CI95 on `medium+severe` for `correct` vs `null`, `shuffled`, and `wave_unet_05b`).
