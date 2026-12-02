# Research Pipeline — Text-Guided Speech Restoration

## Research Question and Controlled Comparison

Does a textual transcript allow reconstructing missing temporal segments of speech better than acoustic context alone while preserving observed audio bit-exactly? The controlled comparison evaluates audio-only baselines against text-conditioned models under fixed speaker-disjoint splits, degradation protocol, evaluation budget, and metrics.

## Initial MVP Scope (Phases 0–3)

- LibriTTS-R, 1–4 s clips, mono 16 kHz, strictly speaker-disjoint splits;
- temporal Gilbert–Elliott packet loss (20 ms packets) in the initial waveform baseline;
- offline waveform restoration with one deterministic reconstruction per input;
- no bandwidth reduction, VAE, or quantization in the active pipeline.

## Phase 0 — Realignment

- [x] Read handoff documents and verify actual repository state;
- [x] Verify paths and codebase contents without automatic downloads/training;
- [x] Run pre-modification unit tests (27 passed on Sep 18, 2026);
- [x] Align documentation with the text-guided speech inpainting direction;
- [x] Freeze the Gilbert–Elliott-only configuration;
- [x] Remove legacy unrelated tracks from the repository;
- [x] Run post-modification unit tests and verify baseline reproducibility.

## Phase 1 — Data Contract and Diagnostics

1. [x] Separate temporal degradation from bandwidth reduction behind a testable API.
2. [x] Define the waveform/mask batch contract, keeping analysis metadata strictly outside model inputs.
3. [x] Add unit tests for determinism, padding, missing ratio, and speaker-disjoint split guarantees.
4. [x] Use synthetic/local audio fixtures for fast CPU testing without downloading the full corpus.
5. [x] Inspect and listen to clean/degraded samples across durations and burst severities.

`notebooks/kaggle_03_gilbert_elliott_only.ipynb` was executed on the six materialized TAR shards. It does not materialize degraded audio copies: it freezes the protocol and evaluation assignments and exports compact diagnostic artifacts.

An audit of the initial run detected empty degradations in 13–16% of mild, 8.6–10.1% of medium, and ~4% of severe clips. The protocol was updated to deterministically resample only empty cases until at least one packet is dropped, with a zero-empty-degradation gate before freezing.

## Phase 2 — Audio-Only Pilot

- **Compressed 320× baseline (`04` / `05`):** Overfit gate `04` on 24 clips reduced missing-L1 by 94.7% with zero observed-sample error, but speaker-disjoint pilot `05` (2,048 train / 600 val) only improved missing-L1 by `+0.25%` over copy-input with slight SI-SDR regression. Not promoted.
- **Low-compression `Wave-U-Net` (`04b` / `05b`):** 1-D temporal U-Net with 16× compression, skip connections, and non-causal dilated bottleneck. Gate `04b` reduced missing-L1 from `0.087849` to `0.013693` (`-84.4%`, SI-SDR `11.16 → 28.39 dB`). Speaker-disjoint pilot `05b` (2,048 train / 600 val, up to 12 epochs) achieved **`+12.25%` paired missing-L1 improvement** (95% bootstrap CI `[10.93%, 13.62%]`, win fraction `83.5%`, non-regressed SI-SDR, bit-exact observed samples). Selected as the official audio-only waveform baseline (`wave_unet_pilot_best.pt`).
- **Frozen-HuBERT candidate (`04c` / `05c` / `04d`):** Gate `04c` passed overfit (`-87.2%` missing-L1, 6.19M trainable params, 0.766 GiB peak VRAM on T4), but speaker-disjoint pilot `05c` failed after 7 epochs (`-0.443%` paired missing-L1, SI-SDR regression). A subsequent audit (`docs/HUBERT_CHECKPOINT_AUDIT.md`) distinguished `05c` from the published VCTK 500-unit HuBERT–HiFi-GAN checkpoint, prepared as a leak-free zero-shot gate (`kaggle_04d_official_hubert_zero_shot.ipynb`).

## Phase 3 — Early Audio+Text Exploration (`06a`–`06c`, `05d`)

- **Phoneme-Conditioned Wave-U-Net (`06a` / `06b`):** Proposed in `docs/TEXT_GUIDED_ARCHITECTURE_PROPOSAL.md`. Pilot `06b` on 2,048/600 clips reduced missing-L1 by `2.37%` over audio-only (`SI-SDR 14.67 dB`), but failed linguistic ASR gates (no statistically resolved WER/CER gain of `correct` over `null`/`shuffled`). Recorded as a valid negative result; an audit revealed an oversized 3,450-unit tokenizer v1, later replaced with a 73-symbol ASCII `espeak` tokenizer v2.
- **Forced-alignment audits (`06a2` / `06a3` / `06a4`):** Oracle CTC alignment audit (`06a2`) passed on 24/24 train clips (mean confidence `0.807868`, 15 clips with fully erased phonemes), followed by degraded-input alignment audit (`06a3`) and local FiLM conditioning gate (`06a4`).
- **Initial pretrained benchmarks (`05d` / `06c`):** Benchmarked pretrained `UniPASE DeWavLM-Omni` (16 kHz audio-only) and `SWivid/F5-TTS` (24 kHz text-guided Flow Matching) plus boundary-aware hybrid blending (`src/speech_restore/models/pretrained_restoration.py`) on the 600 validation clips of `05b` without touching `test`.

---

## Phase 4 — Native 16 kHz Flow Matching, Pretrained Reference & Held-Out `test.clean` Freeze (Completed)

Building on the lessons from Phase 3, the final research campaign progressed through four controlled phases (`kaggle_07 → kaggle_10`):

1. **Phase 07 — Preliminary Noisy GSR Stress-Test & Vocoder Diagnostics (`kaggle_07`):**
   - Introduced `MiniFlowSE` (`x1`-residual OT-CFM + frozen `WavLM-base-plus` + phonetic cross-attention + anti-collapse masking + CFG) on 4,096 train / 600 val clips under composite degradation (noise + reverb + clipping + packet loss).
   - Diagnosed the `Vocos 24 kHz` perceptual ceiling (`UTMOS = 2.524`, 18/100 dead Mel bands at 8–12 kHz) and fixed the 80 ms (`inference_padding=5`) shift in `speechbrain/tts-hifigan-libritts-16kHz` (`UTMOS = 4.023, PESQ = 3.030, STOI = 0.895`).
2. **Phase 08 — Method A: Clean 16 kHz Inpainting (`kaggle_08`):**
   - Trained `ablation_1` (Audio-only, 8.61M), `ablation_2` (Text naive, 14.00M), and `ablation_3` (Full: leak-free WavLM masking + 4× gap weighting + Auxiliary CTC `2.381 → 0.062` + 20% text dropout + CFG, 14.01M) on `8,192` clips × `12` epochs (`1h 42m` total on T4).
   - Validation on `400` clips × 3 clean erasure regimes (`mild`, `medium`, `extreme`) + CFG scale sweep (selecting `CFG = 1.5`) + paired bootstrap CIs: empirically demonstrated naive *modality collapse* (`ablation_2`) and its causal resolution (`ablation_3`).
3. **Phase 09 — Method B: Pretrained Flow-Matching Reference (`kaggle_09`):**
   - Zero-shot evaluation of `SWivid/F5-TTS` (`F5TTS_v1_Base`, 337M frozen) in `Pure` and `Hybrid` configurations (heuristic duration/cosine blending with trained `Wave-U-Net 05b` + bit-exact recomposition `observed_max_error == 0.0`) on the exact same `400` validation clips. Selected `method_b_f5tts_hybrid` based on validation gains across all 5 metrics on `medium`/`extreme` and mild `PESQ`/`UTMOS`.
4. **Phase 10 — Final Held-Out `test.clean` Freeze (`kaggle_10` — Completed):**
   - Programmatic speaker-disjoint audit (`train 44,472` / `val 1,765` / `test 1,801`; `0` shared speakers).
   - Single-pass final evaluation on `400` held-out `test.clean` clips × 3 regimes (`1,200` observations/mode) using `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` identically across all models:
     - **Strict point ordering `oracle < noisy_asr < null < shuffled`** across all 3 regimes for both `Method A Full` (`extreme WER: 0.311 < 0.456 < 0.536 < 0.565`) and `Method B Hybrid` (`extreme WER: 0.105 < 0.411 < 0.566 < 0.585`), with **18/18 nominal 95% CIs for `oracle` vs. non-oracle modes excluding zero**.
     - **`Method A Full (14M)` outperforms `Wave-U-Net` and `Method A Audio-only`** across all 3 regimes (`-22.2%` abs WER vs. Audio-only on `extreme`); on `mild`, the `B Hybrid` vs. `A Full` WER difference is not resolved by the 95% CI (`Δ = +0.54%`, CI `[-0.26%, +1.36%]`).
     - **Without text (`null`), compact `Method A Audio-only (8.6M)` beats 337M `Method B Hybrid`** in `WER` and `LSD` across all 3 regimes.

All verified tables, paired Bootstrap 95% CIs, listening analyses, bibliographic references, and methodological limitations are consolidated in [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md).

## Success Criteria (Verified)

- [x] All compared systems generate valid restored audio on unseen speakers (`0` overlap verified) with `observed_max_error == 0.0`;
- [x] `Method A Audio-only` outperforms `Wave-U-Net` on `mild`/`medium` (`WER`, `LSD`, `PESQ`, `STOI`);
- [x] Textual guidance substantially improves intelligibility (`WER`/`CER`) in both multimodal systems (`18/18` nominal 95% CIs for `oracle` vs. non-oracle modes excluding zero);
- [x] Data splits, JSON configs, codebase (`90` passing tests, 0 warnings, clean `ruff`, GitHub Actions CI, `artifacts/PROVENANCE.md`), and Kaggle notebooks are fully documented and reproducible.

## Artifacts

Raw waveforms, TAR shards, checkpoints, caches, and heavy training outputs are excluded from Git and reside on Kaggle.
