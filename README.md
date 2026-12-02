# Text-Guided Speech Restoration & Inpainting

Research project on offline **text-guided multimodal speech inpainting** at **16 kHz** on **LibriTTS-R** (strictly speaker-disjoint splits), designed to causally and reproducibly evaluate whether textual conditioning improves the reconstruction of missing temporal speech segments (*packet loss / burst erasure*) while preserving observed audio bit-exactly.

---

## System Overview (3 Model Families)

1. **Audio-Only Baseline (`Wave-U-Net 05b`):** low-compression 1-D waveform U-Net (16× compression, skip connections, non-causal dilated bottleneck) in [`waveform_restoration.py`](src/speech_restore/models/waveform_restoration.py).
2. **Method A — `Mini-FlowSE 16 kHz` (14.0M trainable backbone from scratch + frozen WavLM & HiFi-GAN):** `x1`-residual Optimal-Transport Conditional Flow Matching (OT-CFM) in native 16 kHz 80-bin Log-Mel space (`speechbrain/tts-hifigan-libritts-16kHz`, selected after diagnosing the `Vocos 24 kHz` bottleneck and fixing the 80 ms padding shift) + frozen `WavLM-base-plus` + phonetic cross-attention + bit-exact observed-region recomposition (`observed_max_error == 0.0`) + **4 anti-collapse mechanisms** (leak-free masking on audio entering WavLM, 4× missing-frame loss weighting, **Auxiliary CTC Phoneme Alignment Loss** `2.381 → 0.062`, **Classifier-Free Guidance** `CFG = 1.5`) in [`mini_flowse.py`](src/speech_restore/models/mini_flowse.py).
3. **Method B — `F5-TTS Hybrid` (337M frozen pretrained reference + trained `Wave-U-Net 05b`):** multi-burst adaptation of `SWivid/F5-TTS` (`F5TTS_v1_Base`, zero-shot backbone) blended via a fixed heuristic duration/cosine window with our trained `Wave-U-Net 05b` on short micro-gaps/edges, followed by bit-exact `in_gap_boundary_align_and_blend` in [`pretrained_restoration.py`](src/speech_restore/models/pretrained_restoration.py).

---

## Project Status (Completed)

- [x] **LibriTTS-R 16 kHz dataset materialized and audited** (`44,472` train / `1,765` validation / `1,801` test; `0` speakers shared across splits — **zero speaker leakage** verified programmatically).
- [x] **Vocoder copy-synthesis diagnostics:** `Vocos 24 kHz` (`UTMOS 2.524`) → `HiFi-GAN 16 kHz` after 80 ms padding crop (`UTMOS 4.023`, `PESQ 3.030`, `STOI 0.895`).
- [x] **Preliminary noisy GSR stress-test** ([`notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb`](notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb), 600 val clips).
- [x] **Method A training + ablations + CFG sweep** ([`notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb`](notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb), 8,192 clips × 12 epochs, 400 val clips): empirical demonstration of *modality collapse* (`ablation_2`) and causal resolution (`ablation_3`).
- [x] **Method B benchmark `Pure` vs. `Hybrid`** ([`notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb`](notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb), 400 val clips): selection of `Hybrid` on validation.
- [x] **Final held-out `test.clean` freeze** ([`notebooks/kaggle_10_final_test_freeze.ipynb`](notebooks/kaggle_10_final_test_freeze.ipynb), opened **once** on 400 clips × 3 regimes = 1,200 observations/mode with unified `GuardedWhisperTranscriber`).
- [x] **Local test suite & GitHub Actions CI:** `93` passing unit tests (`pytest`, 0 warnings), clean lint (`ruff`), CI workflow in [`.github/workflows/ci.yml`](.github/workflows/ci.yml), and post-freeze audit hardening ([`tests/test_audit_hardening.py`](tests/test_audit_hardening.py), [`artifacts/PROVENANCE.md`](artifacts/PROVENANCE.md)).

---

## Final Results on Held-Out `test.clean` (400 clips × 3 regimes, `seed=20260829`)

Final evaluation with `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` applied identically across all systems (nominal erasure regimes: `mild` 5–8% / 40–80 ms, `medium` 12–16% / 80–160 ms, `extreme` 22–32% / 150–300 ms):

| Model | Mode | Mild (WER ↓ / UTMOS ↑ / PESQ ↑ / STOI ↑) | Medium (WER ↓ / UTMOS ↑ / PESQ ↑ / STOI ↑) | Extreme (WER ↓ / UTMOS ↑ / PESQ ↑ / STOI ↑) |
| :--- | :--- | :---: | :---: | :---: |
| `Wave-U-Net 05b` (Baseline) | `null` | `0.1707 / 3.477 / 2.330 / 0.951` | `0.2976 / 3.217 / 1.768 / 0.867` | `0.4970 / 2.863 / 1.311 / 0.706` |
| `Method A — Audio-only` (8.6M) | `null` | `0.1196 / 3.455 / 2.416 / 0.962` | `0.2408 / 3.111 / 1.791 / 0.901` | `0.5333 / 2.637 / 1.300 / 0.763` |
| `Method A — Text Naive` (14.0M) | `oracle` | `0.1193 / 3.466 / 2.395 / 0.962` | `0.2466 / 3.097 / 1.775 / 0.901` | `0.5378 / 2.621 / 1.291 / 0.759` |
| **`Method A — Full`** (`CFG=1.5`, 14.0M) | **`oracle`** | **`0.1107 / 3.356 / 2.337 / 0.958`** | **`0.1640 / 3.027 / 1.790 / 0.902`** | **`0.3113 / 2.629 / 1.315 / 0.780`** |
| `Method A — Full` (14.0M) | `noisy_asr` | `0.1231 / 3.356 / 2.330 / 0.958` | `0.2105 / 3.015 / 1.764 / 0.897` | `0.4555 / 2.562 / 1.283 / 0.757` |
| `Method A — Full` (14.0M) | `null` | `0.1254 / 3.370 / 2.345 / 0.959` | `0.2472 / 3.000 / 1.734 / 0.895` | `0.5356 / 2.522 / 1.279 / 0.756` |
| `Method A — Full` (14.0M) | `shuffled` | `0.1295 / 3.315 / 2.269 / 0.956` | `0.2782 / 2.943 / 1.666 / 0.886` | `0.5652 / 2.489 / 1.253 / 0.739` |
| **`Method B — F5-TTS Hybrid`** (337M) | **`oracle`** | **`0.1053 / 3.544 / 2.801 / 0.968`** | **`0.1081 / 3.331 / 2.155 / 0.932`** | **`0.1053 / 3.127 / 1.564 / 0.854`** |
| `Method B — F5-TTS Hybrid` (337M) | `noisy_asr` | `0.1136 / 3.542 / 2.775 / 0.968` | `0.1955 / 3.311 / 2.068 / 0.921` | `0.4112 / 3.064 / 1.404 / 0.795` |
| `Method B — F5-TTS Hybrid` (337M) | `null` | `0.1308 / 3.454 / 2.574 / 0.962` | `0.2928 / 3.138 / 1.825 / 0.898` | `0.5662 / 2.823 / 1.322 / 0.769` |
| `Method B — F5-TTS Hybrid` (337M) | `shuffled` | `0.1362 / 3.531 / 2.614 / 0.962` | `0.2944 / 3.270 / 1.839 / 0.897` | `0.5850 / 2.963 / 1.323 / 0.765` |

### Key Statistical Takeaways (Clip-Level Paired Percentile Bootstrap, 5,000 resamples, nominal 95% CIs)
- **Strict point ordering `oracle < noisy_asr < null < shuffled`** across all 3 regimes for both multimodal systems, with **18/18 nominal 95% CIs for `oracle` vs. non-oracle modes excluding zero** (without multiplicity or speaker-cluster correction).
- **`Method A Full (oracle, 14M)` outperforms `Wave-U-Net` and `Method A Audio-only` in WER** across all 3 regimes with 95% CIs excluding zero (`-22.2 pp` WER vs. Audio-only on `extreme`, CI `[19.7, 24.7]`; note UTMOS/PESQ trade-offs on `mild` are documented in `docs/REPORT_DATA_AND_METRICS.md`).
- **`mild` regime (`Method A Full` 14M vs. `Method B Hybrid` 337M):** the WER difference is not resolved by the 95% CI (`ΔWER = +0.54%`, CI `[-0.26%, +1.36%]`), whereas CER (`CI [0.02%, 0.99%]`) and UTMOS/PESQ/STOI favor Method B and `Method A Full` leads in LSD (`1.267` vs. `1.392` dB).
- **Text-free (`null`) advantage of compact `Method A Audio-only (8.6M)`:** outperforms `Method B Hybrid (null)` in WER and LSD across every regime (`WER 0.1196/0.2408/0.5333` vs. `0.1308/0.2928/0.5662`).

For complete tables (including `CER`, `LSD`, `SI-SDR`, Bootstrap 95% CIs, vocoder diagnostics, literature comparison, and limitations), see **[`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md)**.

---

## Repository Structure

```text
.github/workflows/       Automated CI (ruff, compileall, JSON configs, notebook AST, pytest)
configs/
  data/                  Baseline Gilbert-Elliott packet-loss protocol
  gsr/                   Phase 07 configs (preliminary noisy GSR stress-test)
  inpainting/            Phase 08-10 configs (Method A 16 kHz + clean 3-regime grid)
src/speech_restore/
  data/                  Manifests, TAR shards, GE/GSR degradation, int16 RAM cache
  models/                Wave-U-Net, MiniFlowSE (16 kHz + HiFi-GAN + Aux CTC + CFG), F5TTSInpaintingWrapper
  losses/                Waveform and spectral losses
  training/              Training/eval runners, gsr_eval (7 metrics + Bootstrap CI95), text_metrics
scripts/                 Data preparation, diagnostics, and Kaggle ZIP packaging
notebooks/               Full Kaggle pipeline (01-06c exploratory; 07-10 final experiments)
report/                  LaTeX report sources (main.tex, references.bib, dlaiml2026.sty) and compiled PDF
docs/                    Consolidated report tables (REPORT_DATA_AND_METRICS.md) and design docs
tests/                   93 local unit tests (including post-audit and code-review regression tests)
artifacts/               Frozen Kaggle code archive (projectdl_training_code.zip) + PROVENANCE.md
```

*(Raw audio files, TAR shards, and large model checkpoints reside on Kaggle and are excluded from Git.)*

---

## Reproducibility

### Local verification (CPU, < 10 seconds)
```bash
python -m pip install -e '.[dev,training]'
python -m pytest -q
ruff check src tests scripts
```

### Experimental pipeline on Kaggle (T4 GPU)
1. **Method A (training + validation eval):** [`notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb`](notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb)
2. **Method B (F5-TTS Pure & Hybrid on validation):** [`notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb`](notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb)
3. **Final Held-Out `test.clean` Freeze:** [`notebooks/kaggle_10_final_test_freeze.ipynb`](notebooks/kaggle_10_final_test_freeze.ipynb)
4. *(Preliminary)* **Noisy GSR Stress-Test:** [`notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb`](notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb)

---

## Core Documentation

- **[`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md)** — Single source of truth for all metrics, tables, paired Bootstrap 95% CIs, literature comparison, and limitations.
- **[`MODEL.md`](MODEL.md)** — Batch contract, final architectures (Baseline, Method A, Method B), and evaluation suite.
- **[`DATASET.md`](DATASET.md)** — Speaker-disjoint LibriTTS-R 16 kHz audit and degradation regimes.
- **[`notebooks/README.md`](notebooks/README.md)** — Guide to all Kaggle notebooks (`07–10` final + `01–06c` exploratory).
- **[`RESEARCH_PIPELINE.md`](RESEARCH_PIPELINE.md)** — Complete research chronology across all experimental phases (`01–10`).
- **[`artifacts/PROVENANCE.md`](artifacts/PROVENANCE.md)** — Exact separation between the frozen Kaggle code archive and post-audit defensive hardening.
