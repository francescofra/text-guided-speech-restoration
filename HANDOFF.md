# Operational Handoff

Updated: November 30, 2026 — **Experimental campaign completed (Phases 01–10 + Held-Out `test.clean` Freeze).** See the *Operational Closure* section at the bottom and [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md) for all verified figures.

## Objective

Compare on the exact same 16 kHz speaker-disjoint **text-guided speech inpainting** benchmark (`LibriTTS-R`):
1. Audio-only baseline (`Wave-U-Net 05b`);
2. **Method A** (`Mini-FlowSE 16 kHz`, 14M trainable backbone trained from scratch + frozen WavLM/HiFi-GAN + anti-collapse/CTC/CFG);
3. **Method B** (`F5-TTS Hybrid`, 337M frozen pretrained reference + trained `Wave-U-Net 05b`).

## Sources of Truth

- GitHub repository: `https://github.com/giuxeppe/text-guided-speech-restoration`
- Dataset shards, GPUs, checkpoints, and heavy run outputs: Kaggle
- Verified report figures & tables: [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md)
- Frozen vs. post-audit provenance: [`artifacts/PROVENANCE.md`](artifacts/PROVENANCE.md)

## Materialized Dataset State

- `train`: 44,472 clips, 30.000378 h, 1,127 speakers
- `validation`: 1,765 clips, 1.200033 h, 40 speakers
- `test`: 1,801 clips, 1.200044 h, 38 speakers
- 6 clean TAR shards (~2.185 GiB total, excluded from Git)

Frozen manifest SHA-256 hashes:

```text
train       2e9130bd719f0300fbf89c9616b385c1843208218015ccbf9dd648d411a014e0
validation  573f72a88268aec016a8d88f7b773eccfe493acaa6b09baf42c7c8febdcf99fc
test        f872ee28add37dc29eaa6d5ab21c6d3f779f24b9a9f1e489b87aeb3cad88233d
```

---

## Historical Exploratory Log (Phases 03–06c)

### Baseline Gilbert–Elliott Protocol (Phase 03)
- GE-only, 20 ms packets, seed `20260829`; nominal mild/medium/severe loss 5/10/20% with nominal mean bursts of 3/5/8 packets. Empty degradations are deterministically resampled. Audit reported zero empty evaluation examples, realized mean missing ~6%/11%/20%, mean bursts ~59/100/158 ms.

### Initial Compressed Baseline (`04`/`05`) vs. Low-Compression Wave-U-Net (`04b`/`05b`)
- `WaveformInpaintingNetwork` (320× bottleneck) passed the 24-clip overfit gate (`missing-L1`: `0.087849 → 0.004636`, `-94.7%`, `SI-SDR 11.16 → 37.73 dB`, observed max error `0`), but failed speaker-disjoint generalization in pilot `05` (2,048 train / 600 val, 3 epochs: only `+0.25%` missing-L1 with slight SI-SDR regression).
- `WaveUNetInpaintingNetwork` (1.85M params, 16× compression, skip connections, non-causal dilated bottleneck) passed overfit gate `04b` (`missing-L1`: `0.087849 → 0.013693`, `-84.4%`, `SI-SDR 11.16 → 28.39 dB`, observed max error `0`).
- Speaker-disjoint pilot `05b` (2,048 train / 600 val, up to 12 epochs) passed all gates: **`+12.25%` paired missing-L1 improvement**, 95% bootstrap CI `[10.93%, 13.62%]`, win fraction `83.5%` (mild `17.63%`, medium `10.57%`, severe `6.55%`), non-regressed SI-SDR, bit-exact observed samples. Established `wave_unet_pilot_best.pt` as the official audio-only baseline.

### Frozen-HuBERT Exploration (`04c`/`05c`/`04d`)
- Gate `04c` on T4: `100,557,761` total params (`6,186,049` trainable), `0.766 GiB` peak VRAM, `14.02 micro-step/s`; 24-clip overfit reduced missing-L1 from `0.087870` to `0.011288` (`-87.2%`, `SI-SDR 30.96 dB`, observed max error `0`).
- Speaker-disjoint pilot `05c` terminated via early stopping at epoch 7 (best epoch 3, `522.1 s`, `1.724 GiB` peak VRAM) with `-0.443%` paired missing-L1 and SI-SDR regression. Not promoted.
- Audit (`docs/HUBERT_CHECKPOINT_AUDIT.md`) distinguished `05c` from the published VCTK 500-unit HuBERT–HiFi-GAN system (~3.87 GB assets), prepared as a leak-free zero-shot gate in `notebooks/kaggle_04d_official_hubert_zero_shot.ipynb` (with Fairseq/Hydra Python 3.12 dataclass AST migration).

### Phoneme-Conditioned Wave-U-Net & Forced-Alignment Audits (`06a`–`06a4`, `06b`)
- Design documented in `docs/TEXT_GUIDED_ARCHITECTURE_PROPOSAL.md`.
- Gate `06a` (24 clips, 6.17M params) passed technical gates (`-70.3%` missing-L1 vs. copy-input, `3.62 GiB` peak VRAM, observed max error `0`), with a small `correct` vs. `null` gap.
- Speaker-disjoint pilot `06b` (12 epochs, 2,048/600 clips, `1813.2 s`) passed acoustic gates (`-2.37%` missing-L1 vs. `05b`, `SI-SDR 14.67 dB`) but failed linguistic ASR gates (`WER`: audio-only `24.43%`, `correct 23.91%`, `null 23.85%`, `shuffled 23.89%`; `correct vs null` ΔWER `-0.10%`, CI `[-0.27%, 0.0%]`). Recorded as a valid negative result; an audit uncovered an oversized 3,450-token v1 tokenizer, replaced by a 73-symbol ASCII `espeak-ng 1.51` v2 tokenizer.
- Oracle CTC alignment audit `06a2` passed on 24/24 train clips (zero OOV phones, mean prob `0.807868`, 15/24 clips with ≥1 fully erased phoneme — 50 fully erased phonemes total), followed by degraded-audio alignment audit `06a3` and local FiLM gate `06a4`.

### Initial Pretrained Benchmarks (`05d`/`06c`)
- Added `src/speech_restore/models/pretrained_restoration.py` (bandlimited 16↔24 kHz resampling, frame-mask projection, in-gap RMS/boundary alignment, hybrid Wave-U-Net + Pretrained blending) and `src/speech_restore/training/benchmark.py` for `UniPASE DeWavLM-Omni` (`05d`) and `F5-TTS` (`06c`) validation benchmarks on the 600 clips of `05b`.

---

## Operational Closure — Phases 07–10 & Final Held-Out `test.clean` Freeze (Completed)

**Updated:** November 30, 2026 | **Repository:** `https://github.com/giuxeppe/text-guided-speech-restoration`

All experimental phases are **completed and closed**: no further Kaggle training or test-set runs are required.

### Phases 07–10 Summary
- **Phase 07 (`kaggle_07_gsr_mini_flowse_ablation.ipynb`):** Noisy GSR stress-test (`MiniFlowSE` + `Vocos 24 kHz`, 4,096 train / 600 val) + vocoder copy-synthesis audit (`Vocos 24 kHz UTMOS 2.524` vs. `speechbrain/tts-hifigan-libritts-16kHz` post-80 ms crop `UTMOS 4.023, PESQ 3.030, STOI 0.895`).
- **Phase 08 (`kaggle_08_inpainting_16k_hifigan_ablation.ipynb`):** Full **Method A** training (`ablation_1..3`, 8,192 clips × 12 epochs, `1h 42m` on T4, Peak VRAM `1.38–1.48 GiB`) + 400-clip validation eval + CFG sweep (`cfg_scale = 1.5` frozen) + paired Bootstrap CIs. `ablation_2` demonstrates *modality collapse*; `ablation_3` resolves it (`ctc: 2.381 → 0.062`).
- **Phase 09 (`kaggle_09_method_b_f5tts_inpainting_16k.ipynb`):** Zero-shot **Method B** (`F5TTS_v1_Base` 337M `Pure` vs. `Hybrid` with `Wave-U-Net 05b`) on the identical 400 validation clips (`1h 34m` on T4). Selected `method_b_f5tts_hybrid` for the final freeze.
- **Phase 10 (`kaggle_10_final_test_freeze.ipynb`):** **Final Held-Out `test.clean` Freeze** (`1h 52m` on T4, 400 clips × 3 regimes = 1,200 observations/mode, `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)`):
  - Verified speaker-disjoint split (`train 44,472` / `val 1,765` / `test 1,801`; `0` shared speakers).
  - `Method A Full (14M, oracle)`: `WER 0.1107 / 0.1640 / 0.3113`, `UTMOS 3.356 / 3.027 / 2.629`, `STOI 0.958 / 0.902 / 0.780`.
  - `Method B Hybrid (337M, oracle)`: `WER 0.1053 / 0.1081 / 0.1053`, `UTMOS 3.544 / 3.331 / 3.127`, `STOI 0.968 / 0.932 / 0.854`.
  - `Method B Hybrid (noisy_asr)`: `WER 0.1136 / 0.1955 / 0.4112`, `UTMOS 3.542 / 3.311 / 3.064`.
  - **Paired Bootstrap 95% CIs (nominal):** `18/18` `oracle` vs. non-oracle intervals exclude zero; `Method A Full` outperforms `Wave-U-Net` and `Audio-only` across all 3 regimes; on `mild`, `Method B Hybrid` vs. `Method A Full` WER is not resolved by the 95% CI (`Δ = +0.54%`, CI `[-0.26%, +1.36%]`).

### Final Code & Documentation Status
- **Local verification & GitHub Actions CI:** `pytest -q` (`83 passed`, 0 warnings), `ruff check src tests scripts` (clean), JSON configs + 119 notebook code cells AST-validated in `.github/workflows/ci.yml`.
- **Frozen Kaggle code snapshot vs. post-audit hardening:** documented in [`artifacts/PROVENANCE.md`](artifacts/PROVENANCE.md) (`artifacts/projectdl_training_code.zip` SHA-256 `b6c5471a...` kept unmodified).
- **Consolidated report tables:** [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md).
