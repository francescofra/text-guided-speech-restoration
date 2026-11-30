# Consolidated Data, Tables, Metrics, and References for the Final Report

> Single source of truth for the **Text-Guided Speech Restoration / Inpainting** final report (2-person Master's DLAI project). Contains exclusively verified figures from Kaggle runs `07 → 10`, metric definitions, literature comparisons, and methodological limitations.

---

## 1. Dataset Audit and Anti-Leakage Guarantee (`LibriTTS-R 16 kHz`)

Programmatically verified on official manifests (`manifests/{train,validation,test}.jsonl`) in `notebooks/kaggle_10_final_test_freeze.ipynb`:

| Split | LibriTTS-R Source | Clips | % Clips | Hours | % Hours | Unique Speakers | Mean Duration |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `train.clean.100+360` | `44,472` | `92.58%` | `30.0` | `92.59%` | `1,127` | `2.43 s` |
| `validation` | `dev.clean` | `1,765` | `3.67%` | `1.2` | `3.70%` | `40` | `2.45 s` |
| `test` | `test.clean` | `1,801` | `3.75%` | `1.2` | `3.70%` | `38` | `2.40 s` |
| **Total** | **3 disjoint splits** | **`48,038`** | **`100%`** | **`32.4`** | **`100%`** | **`1,205`** | **`2.43 s`** |

- **Speaker-Disjoint Verification:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (**zero speaker leakage**).
- **Active Experimental Subset (Method A + Method B):**
  - Training: **`8,192` clips** (`~5.5 hours`, `91.1%` of active clips), `seed = 20260829`.
  - Validation (ablations, CFG sweep, `Hybrid` vs. `Pure` selection): **`400` clips** (`4.4%`), evaluated across 3 regimes = **`1,200` observations/mode**.
  - Held-Out Test Freeze (opened **once** with frozen models): **`400` clips** (`4.4%`), evaluated across 3 regimes = **`1,200` observations/mode**.
- **3 Clean Temporal-Erasure Regimes (`configs/inpainting/degradation_grid.json`, nominal targets):**
  - `mild`: `5–8%` missing audio, `40–80 ms` bursts (partial syllables).
  - `medium`: `12–16%` missing audio, `80–160 ms` bursts (full syllables).
  - `extreme`: `22–32%` missing audio, `150–300 ms` bursts (full words / multi-burst).
- **4 Test-Time Text Conditioning Modes:**
  - `oracle`: exact ground-truth transcript (e.g., audiobook/dubbing script available).
  - `noisy_asr`: Whisper transcript predicted from the degraded waveform (realistic script-free scenario).
  - `null`: empty string `""` (audio-only fallback).
  - `shuffled`: transcript from another utterance in the batch (causal control against *modality collapse*).

---

## 2. Evaluation Metric Suite (`src/speech_restore/training/gsr_eval.py`)

| Metric | Intrusive? | Direction | Scale | What It Measures |
| :--- | :---: | :---: | :---: | :--- |
| **WER / CER** | Transcript | **↓** | `0.0 → 1.0+` | Word / character error rate via frozen ASR (`openai/whisper-base`, wrapped with `max_new_tokens=96, no_repeat_ngram_size=4` in the frozen `test` pass) |
| **UTMOS** | **No** | **↑** | `1.0 → 5.0` | Reference-free perceptual naturalness (`SpeechMOS utmos22_strong`, Spearman `> 0.9` with human MOS) |
| **PESQ** (WB 16 kHz) | Yes | **↑** | `-0.5 → 4.5` | ITU-T P.862.2 wideband perceptual quality relative to clean reference |
| **STOI** | Yes | **↑** | `0.0 → 1.0` | Acoustic intelligibility (short-time spectral envelope correlation) |
| **LSD (dB)** | Yes | **↓** | `0 → ∞ dB` | STFT Log-Spectral Distance (`n_fft=512, hop=128`), **phase-invariant** |
| **SI-SDR (dB)** | Yes | **↑** | `-∞ → +∞ dB` | Sample-level waveform fidelity (phase-sensitive; penalizes neural Mel vocoders) |
| **Paired Bootstrap CI95** | — | `CI_low > 0` | ΔWER / ΔCER | Clip-level paired percentile bootstrap (`5,000` resamples, nominal 95% CIs without multiplicity or speaker-cluster correction) |

**Key Insight:** No single metric suffices on its own (`UTMOS` rewards fluent speech even when words are hallucinated in `shuffled`/`null`; `SI-SDR` penalizes Mel-vocoder models that do not match exact ground-truth phase; `WER` does not measure timbral naturalness).

---

## 3. Vocoder Copy-Synthesis Diagnostics (32 Clean LibriTTS-R 16 kHz Clips)

Clean ground truth `UTMOS = 4.230`. FFT round-trip test `16→24→16 kHz`: `max_err = 3.3e-7`, `LSD = 0.0116 dB` (confirming the bottleneck was the 24 kHz vocoder, not resampling).

| Vocoder | Sample Rate | Resampling | UTMOS ↑ | PESQ ↑ | STOI ↑ | LSD (dB) ↓ | Diagnostic Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `charactr/vocos-mel-24khz` | 24 kHz (100 Mel) | 16→24→16 kHz | `2.524` | `2.327` | `0.936` | `7.500` | 18/100 dead Mel bands (8–12 kHz) → low perceptual ceiling |
| `speechbrain/tts-hifigan-libritts-16kHz` (pre-fix) | 16 kHz (80 Mel) | None | `4.024` | `2.890` | `0.177` | `19.424` | Uncropped SpeechBrain `inference_padding=5` (1,280 samples = 80 ms shift) |
| **`speechbrain/tts-hifigan-libritts-16kHz` (post-fix)** | **16 kHz (80 Mel)** | **None** | **`4.023`** | **`3.030`** | **`0.895`** | **`8.633`** | **+1.50 UTMOS over Vocos**, 0 ms lag, empirical stats `mean=-4.858, std=2.265` |

---

## 4. Preliminary Study — Noisy GSR Stress-Test (`kaggle_07`, 600 val clips)

Setup: 4,096 train clips × 20 epochs (`x1`-residual OT-CFM + `Vocos 24 kHz`, Peak VRAM `2.4–3.05 GiB`), composite degradation (noise + reverb + clipping + packet loss).

- **CFM formulation ablation:** Pure velocity-CFM (`WER = 0.938, UTMOS = 1.28`) → `x1`-Residual OT-CFM (`mild WER = 0.2813`, `-10..18 dB LSD`).
- **Solver ablation (32 `mild` clips):** `midpoint 10 steps` (`WER=0.2836, UTMOS=1.914, PESQ=1.619`) vs. `1-step direct` (`WER=0.2836, UTMOS=1.705, PESQ=1.595`).

| Model (Phase 07 GSR) | Mode | Mild WER / UTMOS / LSD / PESQ / STOI | Severe WER / UTMOS / LSD / PESQ / STOI | Extreme WER / UTMOS / LSD / PESQ / STOI |
| :--- | :--- | :---: | :---: | :---: |
| `ablation_0` (Wave-U-Net) | `null` | `0.2269 / 2.212 / 21.33 / 1.450 / 0.899` | `0.9917 / 1.459 / 33.14 / 1.062 / 0.719` | `2.3387 / 1.304 / 31.42 / 1.038 / 0.502` |
| `ablation_1` (Audio-only, 8.66M) | `null` | `0.2999 / 1.920 / 11.35 / 1.645 / 0.867` | `1.0753 / 1.453 / 14.79 / 1.236 / 0.728` | `1.4554 / 1.340 / 16.53 / 1.085 / 0.582` |
| `ablation_2` (Text naive, 14.04M) | `oracle` | `0.2857 / 1.898 / 11.15 / 1.642 / 0.869` | `0.8555 / 1.443 / 14.18 / 1.242 / 0.737` | `1.3570 / 1.323 / 16.12 / 1.083 / 0.576` |
| `ablation_3` (Full + Anti-Collapse + CFG) | `oracle` | `0.2813 / 1.946 / 11.30 / 1.658 / 0.866` | `0.9965 / 1.454 / 14.41 / 1.243 / 0.731` | `1.1828 / 1.343 / 16.06 / 1.088 / 0.588` |
| `ablation_3` (Full) | `null` | `0.3038 / 1.938 / 11.38 / 1.650 / 0.865` | `1.0707 / 1.444 / 14.82 / 1.233 / 0.726` | `1.4577 / 1.340 / 16.50 / 1.084 / 0.581` |

*Takeaway:* `ablation_3` breaks collapse even under heavy noise (`1.183` vs. `1.458`), but `Vocos 24 kHz` + composite noise caps `UTMOS < 1.95`, motivating the native 16 kHz clean-inpainting benchmark (**Method A & Method B**).

---

## 5. Validation Results (Model Selection & Ablations — `kaggle_08` & `kaggle_09`, 400 clips)

### 5.1 Method A Training Convergence (`8,192` clips × `12` epochs, `1h 42m` total on T4)

| Model | Trainable Params | Time (12 ep.) | Peak VRAM | Best `val_loss` | Loss Configuration |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `inpaint_ablation_1` (Audio-only) | `8,614,861` | `30.3 min` | `1.38 GiB` | `0.1351` | `masked_loss_weight = 4.0`, `ctc_w = 0.0` |
| `inpaint_ablation_2` (Text naive) | `13,995,533` | `33.8 min` | `1.48 GiB` | `0.0634` | `masked_loss_weight = 1.0`, `ctc_w = 0.0` |
| `inpaint_ablation_3` (Full + CTC + CFG) | `14,009,978` | `34.9 min` | `1.48 GiB` | `0.1666` | `masked_loss_weight = 4.0`, **`ctc: 2.381 → 0.062`** (`ctc_w = 0.25`) |

> **Methodological note:** Raw `val_loss` values across the 3 ablations are **not directly comparable** because they use different loss weightings (`masked_loss_weight = 1.0` vs. `4.0`, where `1.0` averages over ~85% trivially copied observed frames) and `ablation_3` adds `+0.25 * L_CTC`. Model comparison relies strictly on downstream metrics.

### 5.2 CFG Scale Sweep on `ablation_3` (`validation`, `extreme`, 150 clips, `oracle`)

| CFG Scale `w` | WER ↓ | UTMOS ↑ | LSD (dB) ↓ | PESQ ↑ | STOI ↑ | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.0` / `1.0` | `0.3506` | `2.578` | `5.662` | `1.309` | `0.778` | Pure conditional branch (`v_cond`) |
| `0.5` | `0.9960` | `2.522` | `5.825` | `1.299` | `0.769` | Under-guided + standard Whisper repetition-loop outlier |
| **`1.5` (frozen for `test`)** | `0.3126` | **`2.584`** | **`5.638`** | **`1.311`** | **`0.780`** | **Best on 4 of 5 metrics** |
| `2.0` | **`0.2900`** | `2.578` | `5.673` | `1.308` | `0.778` | Lowest WER (`-6.1%` vs. `w=1.0`) |

### 5.3 Method B `Pure` vs. `Hybrid` on `validation` (`kaggle_09`, 400 clips, `seed=20260829`)

| Method B Model (337M frozen) | Mode | Mild WER / UTMOS / LSD / PESQ / STOI | Medium WER / UTMOS / LSD / PESQ / STOI | Extreme WER / UTMOS / LSD / PESQ / STOI |
| :--- | :--- | :---: | :---: | :---: |
| `method_b_f5tts_pure` | `oracle` | **`0.0913`** / `3.413 / 1.434 / 2.469 / 0.966` | `0.0965 / 3.231 / 2.691 / 2.027 / 0.926` | `0.1005 / 3.065 / 5.010 / 1.542 / 0.856` |
| `method_b_f5tts_pure` | `noisy_asr` | `0.1057 / 3.413 / 1.446 / 2.453 / 0.965` | `0.1885 / 3.215 / 2.818 / 1.944 / 0.916` | `0.4737 / 2.993 / 6.033 / 1.371 / 0.790` |
| `method_b_f5tts_pure` | `null` | `0.1188 / 3.279 / 1.664 / 2.276 / 0.955` | `0.2798 / 3.023 / 3.355 / 1.732 / 0.887` | `0.5599 / 2.716 / 6.618 / 1.293 / 0.762` |
| `method_b_f5tts_pure` | `shuffled` | `0.1197 / 3.379 / 1.585 / 2.317 / 0.957` | `0.2838 / 3.165 / 3.344 / 1.720 / 0.884` | `0.5782 / 2.874 / 6.601 / 1.300 / 0.762` |
| **`method_b_f5tts_hybrid` (selected for `test`)** | **`oracle`** | `0.0962 /` **`3.561 / 1.425 / 2.814 / 0.969`** | **`0.0959 / 3.327 / 2.677 / 2.157 / 0.929`** | **`0.0999 / 3.127 / 4.939 / 1.594 / 0.858`** |
| `method_b_f5tts_hybrid` | `null` | `0.1240 / 3.471 / 1.559 / 2.598 / 0.964` | `0.2801 / 3.143 / 3.274 / 1.827 / 0.895` | `0.5589 / 2.823 / 6.460 / 1.328 / 0.769` |
| `method_b_f5tts_hybrid` | `shuffled` | `0.1219 / 3.533 / 1.541 / 2.647 / 0.964` | `0.2801 / 3.271 / 3.292 / 1.815 / 0.892` | `0.5794 / 2.964 / 6.457 / 1.335 / 0.768` |

*Validation selection rationale:* `Hybrid` (fixed heuristic duration/cosine blend of `F5-TTS + Wave-U-Net 05b` + bit-exact `observed_max_error = 0.0`) beats `Pure` across **all 5 metrics** on `medium` and `extreme`, and substantially improves mild `PESQ` (`+0.345`) and `UTMOS` (`+0.148`) for a minor `+0.49%` WER trade-off.

---

## 6. Final Held-Out `test.clean` Results (`kaggle_10`, 400 clips × 3 regimes)

Executed **once** with frozen models (`ablation_3` at `cfg_scale = 1.5`) and unified `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` (`1h 52m 19s` on T4, zero errors).

### 6.1 Definitive Master Table on `test.clean`

| Model | Mode | Mild WER / CER / UTMOS / LSD / PESQ / STOI / SI-SDR | Medium WER / CER / UTMOS / LSD / PESQ / STOI / SI-SDR | Extreme WER / CER / UTMOS / LSD / PESQ / STOI / SI-SDR |
| :--- | :--- | :---: | :---: | :---: |
| `ablation_0` (Wave-U-Net 05b) | `null` | `0.1707 / 0.0956 / 3.477 / 1.738 / 2.330 / 0.951 / 13.76` | `0.2976 / 0.1859 / 3.217 / 3.788 / 1.768 / 0.867 / 8.61` | `0.4970 / 0.3531 / 2.863 / 8.117 / 1.311 / 0.706 / 3.82` |
| `ablation_1` (Method A Audio-only, 8.6M) | `null` | `0.1196 / 0.0624 / 3.455 / 1.269 / 2.416 / 0.962 / 9.72` | `0.2408 / 0.1479 / 3.111 / 2.792 / 1.791 / 0.901 / 5.16` | `0.5333 / 0.3508 / 2.637 / 5.974 / 1.300 / 0.763 / 0.04` |
| `ablation_2` (Method A Text Naive, 14.0M) | `oracle` | `0.1193 / 0.0637 / 3.466 / 1.279 / 2.395 / 0.962 / 9.67` | `0.2466 / 0.1470 / 3.097 / 2.815 / 1.775 / 0.901 / 5.12` | `0.5378 / 0.3662 / 2.621 / 6.054 / 1.291 / 0.759 / 0.00` |
| `ablation_2` (Text Naive) | `null` | `0.1167 / 0.0609 / 3.462 / 1.278 / 2.392 / 0.962 / 9.65` | `0.2437 / 0.1451 / 3.104 / 2.816 / 1.775 / 0.900 / 5.15` | `0.5292 / 0.3590 / 2.635 / 6.075 / 1.287 / 0.758 / 0.01` |
| `ablation_2` (Text Naive) | `shuffled` | `0.1196 / 0.0630 / 3.462 / 1.279 / 2.393 / 0.962 / 9.67` | `0.2466 / 0.1477 / 3.098 / 2.824 / 1.772 / 0.900 / 5.11` | `0.5368 / 0.3694 / 2.631 / 6.069 / 1.291 / 0.758 / 0.00` |
| **`ablation_3` (Method A Full, 14.0M)** | **`oracle`** | **`0.1107 / 0.0581 / 3.356 / 1.267 / 2.337 / 0.958 / 9.56`** | **`0.1640 / 0.0904 / 3.027 / 2.670 / 1.790 / 0.902 / 4.97`** | **`0.3113 / 0.1888 / 2.629 / 5.560 / 1.315 / 0.780 / -0.06`** |
| `ablation_3` (Method A Full) | `noisy_asr` | `0.1231 / 0.0660 / 3.356 / 1.274 / 2.330 / 0.958 / 9.58` | `0.2105 / 0.1229 / 3.015 / 2.782 / 1.764 / 0.897 / 4.98` | `0.4555 / 0.3034 / 2.562 / 6.071 / 1.283 / 0.757 / -0.10` |
| `ablation_3` (Method A Full) | `null` | `0.1254 / 0.0676 / 3.370 / 1.298 / 2.345 / 0.959 / 9.62` | `0.2472 / 0.1517 / 3.000 / 2.871 / 1.734 / 0.895 / 5.07` | `0.5356 / 0.3557 / 2.522 / 6.108 / 1.279 / 0.756 / -0.04` |
| `ablation_3` (Method A Full) | `shuffled` | `0.1295 / 0.0669 / 3.315 / 1.326 / 2.269 / 0.956 / 9.50` | `0.2782 / 0.1720 / 2.943 / 3.046 / 1.666 / 0.886 / 5.04` | `0.5652 / 0.3879 / 2.489 / 6.447 / 1.253 / 0.739 / -0.05` |
| **`method_b_f5tts_hybrid` (337M + Wave-U-Net)** | **`oracle`** | **`0.1053 / 0.0530 / 3.544 / 1.392 / 2.801 / 0.968 / 13.19`** | **`0.1081 / 0.0566 / 3.331 / 2.676 / 2.155 / 0.932 / 7.16`** | **`0.1053 / 0.0520 / 3.127 / 4.976 / 1.564 / 0.854 / 1.84`** |
| `method_b_f5tts_hybrid` | `noisy_asr` | `0.1136 / 0.0575 / 3.542 / 1.397 / 2.775 / 0.968 / 13.18` | `0.1955 / 0.1128 / 3.311 / 2.847 / 2.068 / 0.921 / 7.21` | `0.4112 / 0.2708 / 3.064 / 5.948 / 1.404 / 0.795 / 1.99` |
| `method_b_f5tts_hybrid` | `null` | `0.1308 / 0.0714 / 3.454 / 1.529 / 2.574 / 0.962 / 13.01` | `0.2928 / 0.1762 / 3.138 / 3.262 / 1.825 / 0.898 / 7.16` | `0.5662 / 0.3816 / 2.823 / 6.354 / 1.322 / 0.769 / 1.84` |
| `method_b_f5tts_hybrid` | `shuffled` | `0.1362 / 0.0727 / 3.531 / 1.509 / 2.614 / 0.962 / 13.17` | `0.2944 / 0.1854 / 3.270 / 3.232 / 1.839 / 0.897 / 7.24` | `0.5850 / 0.3915 / 2.963 / 6.396 / 1.323 / 0.765 / 1.98` |

### 6.2 Paired Bootstrap 95% CIs on `test.clean` — Within-Model (`5,000` resamples, `comparison - oracle`)

**18/18 nominal 95% percentile bootstrap intervals for `oracle` vs. non-oracle modes exclude zero** (without multiplicity or speaker-cluster correction):

| Model | Comparison (`oracle` vs. ...) | Regime | ΔWER ↑ | 95% CI WER | Excludes 0 | ΔCER ↑ | 95% CI CER |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Method A Full | `null` | `mild` | `+1.47%` | `[+0.64%, +2.33%]` | **Yes** | `+0.95%` | `[+0.46%, +1.49%]` |
| Method A Full | `null` | `medium` | `+8.33%` | `[+6.85%, +9.78%]` | **Yes** | `+6.13%` | `[+5.17%, +7.15%]` |
| Method A Full | `null` | `extreme` | **`+22.42%`** | `[+20.03%, +24.87%]` | **Yes** | `+16.69%` | `[+15.04%, +18.38%]` |
| Method A Full | `shuffled` | `mild` | `+1.88%` | `[+1.01%, +2.84%]` | **Yes** | `+0.88%` | `[+0.45%, +1.34%]` |
| Method A Full | `shuffled` | `medium` | `+11.42%` | `[+9.48%, +13.34%]` | **Yes** | `+8.16%` | `[+6.92%, +9.39%]` |
| Method A Full | `shuffled` | `extreme` | **`+25.39%`** | `[+22.87%, +27.95%]` | **Yes** | `+19.90%` | `[+18.19%, +21.68%]` |
| Method A Full | `noisy_asr` | `mild` | `+1.24%` | `[+0.44%, +2.33%]` | **Yes** | `+0.80%` | `[+0.30%, +1.53%]` |
| Method A Full | `noisy_asr` | `medium` | `+4.66%` | `[+3.37%, +5.96%]` | **Yes** | `+3.26%` | `[+2.47%, +4.05%]` |
| Method A Full | `noisy_asr` | `extreme` | `+14.42%` | `[+12.18%, +16.81%]` | **Yes** | `+11.46%` | `[+9.91%, +13.03%]` |
| Method B Hybrid | `null` | `mild` | `+2.55%` | `[+1.77%, +3.38%]` | **Yes** | `+1.84%` | `[+1.33%, +2.39%]` |
| Method B Hybrid | `null` | `medium` | `+18.47%` | `[+16.52%, +20.54%]` | **Yes** | `+11.96%` | `[+10.83%, +13.16%]` |
| Method B Hybrid | `null` | `extreme` | **`+46.09%`** | `[+43.83%, +48.39%]` | **Yes** | `+32.96%` | `[+31.53%, +34.43%]` |
| Method B Hybrid | `shuffled` | `mild` | `+3.09%` | `[+2.18%, +4.09%]` | **Yes** | `+1.97%` | `[+1.42%, +2.57%]` |
| Method B Hybrid | `shuffled` | `medium` | `+18.63%` | `[+16.77%, +20.63%]` | **Yes** | `+12.88%` | `[+11.70%, +14.13%]` |
| Method B Hybrid | `shuffled` | `extreme` | **`+47.97%`** | `[+45.68%, +50.34%]` | **Yes** | `+33.95%` | `[+32.48%, +35.43%]` |
| Method B Hybrid | `noisy_asr` | `mild` | `+0.83%` | `[+0.29%, +1.40%]` | **Yes** | `+0.45%` | `[+0.11%, +0.79%]` |
| Method B Hybrid | `noisy_asr` | `medium` | `+8.74%` | `[+7.39%, +10.17%]` | **Yes** | `+5.62%` | `[+4.80%, +6.47%]` |
| Method B Hybrid | `noisy_asr` | `extreme` | `+30.59%` | `[+28.64%, +32.64%]` | **Yes** | `+21.88%` | `[+20.56%, +23.23%]` |

### 6.3 Paired Bootstrap 95% CIs on `test.clean` — Cross-Model (`5,000` resamples)

| Reference | Comparison | Regime | ΔWER ↑ | 95% CI WER | Excludes 0 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Method A Full (oracle)` | `Wave-U-Net (null)` | `mild / medium / extreme` | `+6.00% / +13.37% / +18.56%` | `[+4.74,+7.33] / [+11.49,+15.34] / [+16.14,+21.07]` | **Yes / Yes / Yes** |
| `Method A Full (oracle)` | `Method A Audio-only (null)` | `mild / medium / extreme` | `+0.89% / +7.69% / +22.20%` | `[+0.06,+1.78] / [+6.25,+9.16] / [+19.69,+24.72]` | **Yes / Yes / Yes** |
| `Method B Hybrid (oracle)` | `Method A Full (oracle)` | `mild` | `+0.54%` | `[-0.26%, +1.36%]` | **No (WER not resolved by CI; CER/UTMOS/PESQ/STOI favor B, LSD favors A)** |
| `Method B Hybrid (oracle)` | `Method A Full (oracle)` | `medium / extreme` | `+5.58% / +20.61%` | `[+4.20,+7.07] / [+18.60,+22.67]` | **Yes / Yes** |
| `Method B Hybrid (oracle)` | `Method A Audio-only (null)` | `mild / medium / extreme` | `+1.44% / +13.27% / +42.81%` | `[+0.61,+2.32] / [+11.67,+14.94] / [+40.40,+45.11]` | **Yes / Yes / Yes** |
| `Method B Hybrid (oracle)` | `Wave-U-Net (null)` | `mild / medium / extreme` | `+6.54% / +18.95% / +39.17%` | `[+5.38,+7.77] / [+17.09,+20.86] / [+37.16,+41.26]` | **Yes / Yes / Yes** |

---

## 7. Qualitative Listening Analysis (`final_test_listening_samples.zip`, `extreme`)

Observations from 4 held-out `test.clean` clips (`4992`, `237`, `1284`, realized `27.5%–41.3%` missing audio due to short-clip overshoot in the frozen masker):

1. **Over-smoothing vs. Fluent Hallucination in `null` mode:**
   - **`Method A (null)`** (14M backbone, 5.5 h, L1/MSE Mel objective) exhibits spectral *over-smoothing* on long/trailing gaps (perceived as muffling/residual noise), without fabricating fluent wrong words (`WER 0.5356`).
   - **`Method B Hybrid (null)`** (337M pretrained reference) produces **fluent linguistic hallucinations**: natural voice quality (`UTMOS 2.823`) with completely fabricated incorrect words (`WER 0.5662`, worse than `Method A Audio-only 0.5333`).
2. **Effect of textual guidance (`oracle`):**
   - In **`Method A Full (oracle)`**, missing words become recognizable relative to `null`/`Wave-U-Net` (`WER 0.536 → 0.311`), though mild spectral blurring remains on very long 30–41% gaps due to compact scale (`5.5 h`, `14M`).
   - In **`Method B Hybrid (oracle)`**, combining large-scale pretraining (`337M`, ~100k h), textual guidance, Wave-U-Net micro-gap/edge blending, and bit-exact recomposition yields nearly seamless transitions (`WER 0.1053`, `UTMOS 3.127`).

---

## 8. Related Work & Bibliographic References

1. **SpeechPainter** — Z. Borsos, M. Sharifi, M. Tagliasacchi, *"SpeechPainter: Text-conditioned Speech Inpainting"*, **Interspeech 2022** (`arXiv:2202.07273`). LibriTTS, Log-Mel + MelGAN, MOS/SxS; notes L1 over-smoothing and degradation under noise/reverb.
2. **A³T** — H. Bai et al., *"A³T: Alignment-Aware Acoustic and Text Pretraining for Speech Synthesis and Editing"*, **ICML 2022**. LibriTTS (400 clips, MFA-aligned spans): `STOI 0.695`, `PESQ 1.379`, `MCD 5.447`.
3. **FluentSpeech** — Z. Jiang et al., *"FluentSpeech: Stutter-Oriented Automatic Speech Editing with Context-Aware Diffusion Models"*, **Findings of ACL 2023**. LibriTTS (400 clips, MFA, HiFi-GAN): `STOI 0.791`, `PESQ 1.869`, `MCD 4.573`.
4. **FluentEditor / FluentEditor2** — R. Liu et al., **Interspeech 2024** / `arXiv:2410.03719`. LibriTTS (585 h, 2M A100 steps, 400 clips, MFA): `STOI 0.793`, `PESQ 1.875`, `MCD 4.537`.
5. **Voicebox** — M. Le et al., *"Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale"*, **NeurIPS 2023**. Non-autoregressive Flow Matching over 50k+ h + CFG + midpoint ODE; metrics: `WER`, `SIM-o/r`, `FSD`, `MOS`.
6. **F5-TTS** — Y. Chen et al., *"F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching"*, **ACL 2025** (`arXiv:2410.06885`). OT-CFM on DiT + ConvNeXt + Sway Sampling over 100k h (Emilia) + Vocos 24 kHz; metrics: `WER` (`Whisper-large-v3`), `UTMOS`, `SIM-o`, `CMOS/SMOS`.
7. **VoiceCraft** — P. Peng et al., *"VoiceCraft: Zero-Shot Speech Editing and Text-to-Speech in the Wild"*, **ACL 2024**. Neural codec token infilling; metrics: `WER`, `UTMOS`, `SIM`, `MOS`.
8. **StoRM / FlowSE / LIFT-SE** (2023–2026) — Discriminative-generative hybridization for speech restoration and analysis of *linguistic hallucination* in generative audio models (`WER`, `UTMOS`, `PESQ`, `STOI`, `LSD`).
9. **Dataset & Tooling:** Koizumi et al., *"LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus"* (**Interspeech 2023**); Chen et al., *"WavLM"* (**IEEE JSTSP 2022**); Kong et al., *"HiFi-GAN"* (**NeurIPS 2020**); Saeki et al., *"UTMOS"* (**Interspeech 2022**); Radford et al., *"Whisper"* (**ICML 2023**).

---

## 9. Methodological Limitations & Threats to Validity

1. **Perceptual trade-off in `Method A Full`:** Loses ~`0.10 UTMOS` and ~`0.08 PESQ` vs. `Method A Audio-only` on `mild`, and trails `Wave-U-Net` in `extreme` `UTMOS` (`2.629` vs. `2.863`) despite large gains in `WER` (`0.311` vs. `0.497`), `LSD` (`5.56` vs. `8.12 dB`), and `STOI` (`0.780` vs. `0.706`); qualitative listening confirms L1/Mel over-smoothing on 30–41% gaps.
2. **Floor effect on `mild`:** Nominally `92–95%` of the audio is observed and preserved bit-exactly; the causal benefit of linguistic conditioning emerges most sharply on `medium` and `extreme`.
3. **Potential domain overlap in `Method B` (`F5-TTS`):** Pretrained on ~100k h (Emilia), which may overlap LibriVox/LibriTTS-R; must be interpreted as a *pretrained reference* (combining scale, architecture, pretraining, and Wave-U-Net blending), not a data-matched comparison against `Method A` (5.5 h strictly speaker-disjoint).
4. **Phase sensitivity of `SI-SDR`:** Mel-vocoder models (HiFi-GAN / Vocos) reconstruct magnitude spectra and phonetics without preserving exact sample-level phase inside gaps (`SI-SDR ≈ 0 dB` on `extreme`).
5. **Benchmark scope & future work:** Known binary mask (realistic for VoIP/WebRTC PLC metadata, though models are offline and not benchmarked for streaming); clean read English (1–4 s); single ASR evaluator (`whisper-base`); nominal utterance-level CIs without speaker clustering; no direct in-gap speaker similarity (`SIM-o`) or blind human MOS — all left for future work alongside component leave-one-out ablations and noisy-text augmentation.
