# Kaggle Experimental Pipeline

> **Status:** All experimental phases (`01 → 10`) are **completed**, including the **Final Held-Out `test.clean` Freeze (`kaggle_10`)**. Verified numerical results are consolidated in [`docs/REPORT_DATA_AND_METRICS.md`](../docs/REPORT_DATA_AND_METRICS.md).

---

## Final Experimental Pipeline (Phases 07–10 — Completed)

### 07 — Preliminary Noisy GSR Stress-Test & Vocoder Diagnostics
`kaggle_07_gsr_mini_flowse_ablation.ipynb` evaluates `MiniFlowSE` (`x1`-residual OT-CFM + `Vocos 24 kHz`) on 4,096 train clips × 20 epochs and 600 validation clips under composite degradation (noise + reverb + clipping + packet loss). It shows that `ablation_3` resolves modality collapse even on `extreme` (`WER 1.183` vs. `null 1.458`), while exposing the perceptual bottleneck of `Vocos 24 kHz` (`UTMOS` ceiling `2.524` due to 18/100 dead Mel bands at 8–12 kHz), motivating the switch to a native 16 kHz vocoder.

### 08 — Method A: Clean 16 kHz Inpainting (`Mini-FlowSE` + `HiFi-GAN 16 kHz` + Aux CTC + CFG)
`kaggle_08_inpainting_16k_hifigan_ablation.ipynb` trains the 3 Method A backbones from scratch on `8,192` clips × `12` epochs (`1h 42m` total on T4, Peak VRAM `1.38–1.48 GiB`), validates `speechbrain/tts-hifigan-libritts-16kHz` after the 80 ms padding crop (`UTMOS 4.023, PESQ 3.030, STOI 0.895`), and evaluates `ablation_0..3` on `400` validation clips × 3 clean erasure regimes (`mild`, `medium`, `extreme`), including a CFG scale sweep (`0.0..2.0`, selecting `CFG = 1.5`) and paired Bootstrap 95% CIs. Demonstrates naive modality collapse in `ablation_2` and its causal resolution in `ablation_3` (`ctc: 2.381 → 0.062`).

### 09 — Method B: Pretrained Reference (`F5-TTS` 337M Pure & Hybrid)
`kaggle_09_method_b_f5tts_inpainting_16k.ipynb` evaluates zero-shot `SWivid/F5-TTS` (`F5TTS_v1_Base`, `337M` frozen, `NFE=16`, `CFG=2.0`, observed-only `target_rms=0.1`) in both `Pure` and `Hybrid` modes (fixed heuristic duration/cosine blending with our trained `Wave-U-Net 05b` + bit-exact recomposition `observed_max_error == 0.0`) on the exact same `400` validation clips as `kaggle_08` (`1h 34m` on T4, zero training). Selects `method_b_f5tts_hybrid` for the held-out `test` freeze.

### 10 — Final Held-Out `test.clean` Freeze (Experimental Closure)
`kaggle_10_final_test_freeze.ipynb` opens **`test.clean` exactly once** with all models and hyperparameters frozen (`1h 52m` on T4, zero errors):
1. Programmatic speaker-disjoint audit (`train 44,472` / `val 1,765` / `test 1,801`; `0` speaker overlap).
2. Unified `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` across all systems.
3. Evaluates `Wave-U-Net 05b`, `Method A Audio-only`, `Method A Text Naive`, `Method A Full (CFG=1.5)`, and `Method B F5-TTS Hybrid` on `400` `test.clean` clips × 3 regimes (`1,200` observations/mode) across `oracle`, `noisy_asr`, `null`, and `shuffled`.
4. Exports `final_test_master_table.csv`, nominal paired Bootstrap 95% CIs within-model (`18/18` `oracle` vs. non-oracle intervals excluding zero) and cross-model, plots, and `final_test_listening_samples.zip`.

---

## Preliminary & Exploratory Phases (01–06c — Historical Archive)

This directory contains only notebooks belonging to the active project history. Audio shards and checkpoints stay on Kaggle; reusable code lives in `src/speech_restore` (packaged via `artifacts/projectdl_training_code.zip`).

### 01 — Audit and Selection
`notebook_01_audit_selection.ipynb` inspects the Kaggle LibriTTS-R mirror and creates deterministic speaker-disjoint manifests without copying or resampling audio (CPU, offline).

### 02 — Audio Materialization
`notebook_02_materialize_audio.ipynb` verifies Phase 01 manifests, resamples selected clips to 16 kHz mono FLAC, and packages six deterministic TAR shards with SHA-256 checksums.

### 03 — Gilbert–Elliott-Only Degradation Audit
`kaggle_03_gilbert_elliott_only.ipynb` verifies hashes, speaker-disjoint splits, deterministic assignments, loaders, masks, and padding; exports protocol diagnostics without training or materializing degraded audio.

### 04 — Audio-Only Waveform Overfit Gate
`kaggle_04_waveform_audio_only_overfit.ipynb` runs the 24-clip overfit gate (8 per severity) on the initial 320× compressed baseline (`missing-L1`: `0.087849 → 0.004636`, `-94.7%`, zero observed-sample error).

### 05 — Speaker-Disjoint Pilot (320× Compressed Baseline)
`kaggle_05_waveform_audio_only_pilot.ipynb` compares three 3-epoch variants on 2,048 train / 600 val clips. Achieved only `+0.25%` missing-L1 gain with slight SI-SDR regression; gate failed.

### 04b — Low-Compression Wave-U-Net Overfit Gate
`kaggle_04b_wave_unet_overfit.ipynb` validates the 16× temporal Wave-U-Net with skip connections and non-causal dilated bottleneck on the same 24 clips (`missing-L1`: `0.087849 → 0.013693`, `-84.4%`; `SI-SDR`: `11.16 → 28.39 dB`; observed max error `0.0`).

### 05b — Speaker-Disjoint Wave-U-Net Pilot (Official Audio-Only Baseline)
`kaggle_05b_wave_unet_pilot.ipynb` trains the preregistered Wave-U-Net on 2,048 train / 600 val clips (up to 12 epochs with early stopping). Passed all gates (`+12.25%` paired missing-L1 gain, 95% CI `[10.93%, 13.62%]`, non-regressed SI-SDR, bit-exact observed samples). Produced `wave_unet_pilot_best.pt`.

### 04c — Frozen-HuBERT Feasibility Gate
`kaggle_04c_hubert_feasibility.ipynb` measures VRAM (`0.766 GiB`), throughput (`14.02 micro-step/s`), trainable params (`6.19M`), and 24-clip overfit (`-87.2%` missing-L1, `SI-SDR 30.96 dB`).

### 05c — Speaker-Disjoint Frozen-HuBERT Pilot
`kaggle_05c_hubert_audio_only_pilot.ipynb` evaluates the frozen-HuBERT architecture on the same 2,048/600 splits as `05b`. Terminated via early stopping at epoch 7 with `-0.443%` paired missing-L1 and SI-SDR regression; not promoted.

### 04d — Zero-Shot Gate for Official Pretrained HuBERT–HiFi-GAN
`kaggle_04d_official_hubert_zero_shot.ipynb` prepares a leak-free 24-clip validation gate for the official VCTK 500-unit HuBERT–HiFi-GAN checkpoint (~3.87 GB assets), feeding only degraded audio to the encoders.

### 06a — Text-Guided Wave-U-Net Overfit Gate
`kaggle_06a_text_guided_overfit.ipynb` initializes from `wave_unet_pilot_best.pt`, builds a versioned `espeak` phoneme cache, and verifies gradient flow and text sensitivity on 24 clips.

### 06b — Speaker-Disjoint Text-Guided Wave-U-Net Pilot
`kaggle_06b_text_guided_pilot.ipynb` trains on the 2,048/600 splits of `05b` and evaluates `correct`/`null`/`shuffled` via frozen Whisper Tiny on medium+severe. Passed acoustic L1 (`-2.37%`) but failed linguistic WER/CER gates; recorded as a negative result.

### 06a2 — Oracle CTC Forced-Alignment Audit
`kaggle_06a2_oracle_alignment_audit.ipynb` runs a frozen CTC phoneme recognizer on 24 train clips to measure alignment coverage, confidence (`0.807868`), and fully erased phonemes (`15/24` clips).

### 06a3 — Degraded-Input Alignment Audit
`kaggle_06a3_degraded_alignment_audit.ipynb` compares degraded-audio forced alignment against `06a2` oracle spans on the same 24 train clips (midpoint error, span IoU, erased-phoneme recall).

### 06a4 — Temporally Aligned Local-Conditioning Gate
`kaggle_06a4_temporally_aligned_overfit.ipynb` freezes `wave_unet_pilot_best.pt` and trains a compact local FiLM conditioning branch on `06a3` deployable spans with `correct`/`null`/`shuffled` checks.

### 05d — Pretrained Audio-Only Benchmark (`UniPASE DeWavLM-Omni`)
`kaggle_05d_unipase_pretrained_pilot.ipynb` benchmarks `Xiaobin-Rong/unipase` (`DeWavLM-Omni`) standalone and boundary-blended with `wave_unet_pilot_best.pt` on the 600 validation clips of `05b`.

### 06c — Pretrained Text-Guided Pilot (`F5-TTS` Flow-Matching)
`kaggle_06c_f5tts_pretrained_text_guided_pilot.ipynb` prototypes multi-burst text-guided infilling with `SWivid/F5-TTS` + `Wave-U-Net 05b` hybrid blending on the 600 validation clips of `05b` under `correct`/`null`/`shuffled`.
