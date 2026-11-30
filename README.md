# Text-Guided Speech Restoration & Inpainting

Progetto di ricerca sul **restauro e inpainting vocale multimodale guidato dal testo** (*text-guided speech inpainting*) a **16 kHz** su **LibriTTS-R** (split rigorosamente speaker-disjoint), sviluppato per valutare in modo causale e riproducibile l'impatto della guida testuale nella ricostruzione di gap temporali (*packet loss / burst erasure*).

---

## Panoramica del Sistema (3 Famiglie a Confronto)

1. **Baseline Audio-Only (`Wave-U-Net 05b`):** rete convoluzionale waveform a bassa compressione (16×, skip connection, contesto dilatato non causale) in [`waveform_restoration.py`](src/speech_restore/models/waveform_restoration.py).
2. **Method A — `Mini-FlowSE 16 kHz` (Backbone addestrato da zero, 14.0M parametri trainabili + WavLM/HiFi-GAN congelati):** Flow Matching (`x1`-residual OT-CFM) nello spazio Log-Mel nativo a 16 kHz (`speechbrain/tts-hifigan-libritts-16kHz`, dopo diagnostica del collo di bottiglia `Vocos 24 kHz` e correzione dello shift di 80 ms) + `WavLM-base-plus` congelato + Cross-Attention fonetica + composizione bit-exact delle zone osservate (`observed_max_error == 0.0`) + **4 meccanismi anti-collapse** (masking leak-free sull'audio in ingresso a WavLM, peso 4× nei gap, **Auxiliary CTC Phoneme Alignment Loss** `2.381 → 0.062`, **Classifier-Free Guidance** `CFG = 1.5`) in [`mini_flowse.py`](src/speech_restore/models/mini_flowse.py).
3. **Method B — `F5-TTS Hybrid` (Riferimento pre-addestrato, 337M frozen + `Wave-U-Net 05b`):** adattamento multi-burst di `SWivid/F5-TTS` (`F5TTS_v1_Base`, componente zero-shot) fuso via finestra euristica durata/coseno con la baseline addestrata `Wave-U-Net 05b` sui micro-gap/bordi e composizione bit-exact `in_gap_boundary_align_and_blend` in [`pretrained_restoration.py`](src/speech_restore/models/pretrained_restoration.py).

---

## Stato del Progetto (Completato)

- [x] **Dataset LibriTTS-R 16 kHz materializzato e auditato** (`44,472` train / `1,765` validation / `1,801` test; `0` speaker in comune tra i 3 split — **zero speaker leakage** verificato via codice).
- [x] **Diagnostica Vocoder Upper Bound:** `Vocos 24 kHz` (`UTMOS 2.524`) → `HiFi-GAN 16 kHz` post-fix 80 ms (`UTMOS 4.023`, `PESQ 3.030`, `STOI 0.895`).
- [x] **Stress-Test preliminare Noisy GSR** (`notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb`, 600 clip val).
- [x] **Method A Training + Ablazioni + CFG Sweep** (`notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb`, 8.192 clip × 12 epoche, 400 clip val): dimostrazione empirica del *modality collapse* (`ablation_2`) e risoluzione causale (`ablation_3`).
- [x] **Method B Benchmark `Pure` vs `Hybrid`** (`notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb`, 400 clip val): selezione di `Hybrid` su validation.
- [x] **Final Held-Out `test.clean` Freeze** (`notebooks/kaggle_10_final_test_freeze.ipynb`, aperto **una sola volta** su 400 clip × 3 regimi = 1.200 esempi/mode con valutatore unificato `GuardedWhisperTranscriber`).
- [x] **Suite di test locali & CI:** `80` unit test verdi (`pytest`), lint pulito (`ruff`), workflow CI in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) e post-freeze audit hardening (`tests/test_audit_hardening.py`).

---

## Risultati Finali su Held-Out `test.clean` (400 clip × 3 regimi, `seed=20260829`)

Valutazione finale con `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` applicato identicamente a tutti i modelli (regimi: `mild` 5–8% / 40–80 ms, `medium` 12–16% / 80–160 ms, `extreme` 22–32% / 150–300 ms):

| Modello | Mode | Mild (WER ↓ / UTMOS ↑ / PESQ ↑ / STOI ↑) | Medium (WER ↓ / UTMOS ↑ / PESQ ↑ / STOI ↑) | Extreme (WER ↓ / UTMOS ↑ / PESQ ↑ / STOI ↑) |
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

### Risultati Statistici Chiave (Paired Percentile Bootstrap CI95 nominale, 5.000 resample clip-level)
- **Ordinamento causale perfetto `oracle < noisy_asr < null < shuffled`** su tutti e 3 i regimi per entrambi i metodi multimodali, con **18/18 intervalli CI 95% nominali within-model che escludono lo zero** (senza correzione per molteplicità né clustering per speaker).
- **`Method A Full (14M)` migliora `Wave-U-Net` e `Method A Audio-only`** su tutti e 3 i regimi con CI 95% che esclude lo zero (`-22.2%` abs WER vs Audio-only su `extreme`, CI `[19.7%, 24.7%]`).
- **Regime `mild` (`Method A Full` 14M vs `Method B Hybrid` 337M):** la differenza di WER non è risolta dal CI 95% (`ΔWER = +0.54%`, CI `[-0.26%, +1.36%]`), mentre CER (`CI [0.02%, 0.99%]`), UTMOS/PESQ/STOI favoriscono Method B e `Method A Full` primeggia in LSD (`1.267` vs `1.392` dB).
- **Vantaggio senza testo (`null`) di `Method A Audio-only (8.6M)`:** batte `Method B Hybrid (null)` su `WER` e `LSD` su tutti e 3 i regimi (`WER 0.1196/0.2408/0.5333` vs `0.1308/0.2928/0.5662`).

Per tutte le tabelle complete (inclusi `CER`, `LSD`, `SI-SDR`, Bootstrap CI95, diagnostica vocoder, riferimenti bibliografici e limiti metodologici), consultare **[`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md)**.

---

## Struttura del Repository

```text
.github/workflows/       CI automatica (ruff, py_compile, JSON config check, pytest)
configs/
  data/                  Protocollo Gilbert–Elliott baseline
  gsr/                   Configurazioni Phase 07 (stress-test Noisy GSR)
  inpainting/            Configurazioni Phase 08–10 (Method A 16 kHz + grid pulito 3 regimi)
src/speech_restore/
  data/                  Manifest, shard TAR, degradazione GE/GSR e RAM cache int16
  models/                Wave-U-Net, MiniFlowSE (16 kHz + HiFi-GAN + Aux CTC + CFG), F5TTSInpaintingWrapper
  losses/                Loss waveform e spettrali
  training/              Runner training/eval, gsr_eval (7 metriche + Bootstrap CI95), text_metrics
scripts/                 Preparazione dati, diagnostica e packaging ZIP per Kaggle
notebooks/               Pipeline Kaggle completa (01–06c preliminari; 07–10 esperimenti finali)
report/                  Sorgenti LaTeX (main.tex, references.bib, dlaiml2026.sty) e PDF compilato (main.pdf)
docs/                    Dati consolidati per il report (REPORT_DATA_AND_METRICS.md) e design doc
tests/                   80 unit test locali (inclusi test di regressione post-audit N01/N02/D01/D04/M03/M07/E01/E04)
artifacts/               Archivio codice congelato (projectdl_training_code.zip) + PROVENANCE.md (frozen vs post-audit)
```

*(I file audio grezzi, gli shard TAR e i checkpoint pesanti risiedono su Kaggle e non sono tracciati su Git.)*

---

## Riproducibilità

### Verifica locale (CPU, < 10 secondi)
```bash
python -m pip install -e '.[dev,training]'
python -m pytest -q
ruff check src tests scripts
```

### Pipeline sperimentale su Kaggle (GPU T4)
1. **Method A (training + eval validation):** [`notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb`](notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb)
2. **Method B (F5-TTS Pure & Hybrid su validation):** [`notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb`](notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb)
3. **Final Held-Out `test.clean` Freeze:** [`notebooks/kaggle_10_final_test_freeze.ipynb`](notebooks/kaggle_10_final_test_freeze.ipynb)
4. *(Preliminare)* **Stress-test Noisy GSR:** [`notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb`](notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb)

---

## Documentazione Principale

- **[`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md)** — Fonte unica di tutti i dati, tabelle, Bootstrap CI95, metriche, bibliografia e limiti per il report finale.
- **[`MODELLO.md`](MODELLO.md)** — Contratto del batch, architetture finali (Baseline, Method A, Method B) e suite di valutazione.
- **[`DATASET.md`](DATASET.md)** — Audit dello split speaker-disjoint LibriTTS-R 16 kHz e regimi di degradazione.
- **[`notebooks/README.md`](notebooks/README.md)** — Guida completa ai notebook Kaggle (`07–10` finali + `01–06c` preliminari).
- **[`PIPELINE_RICERCA.md`](PIPELINE_RICERCA.md)** e **[`HANDOFF.md`](HANDOFF.md)** — Cronologia scientifica completa e stato operativo finale.
