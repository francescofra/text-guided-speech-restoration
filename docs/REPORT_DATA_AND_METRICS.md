# Dati, Tabelle, Metriche e Riferimenti per il Report Finale

> File riepilogativo completo e pronto per la stesura del report finale del progetto **Text-Guided Speech Restoration / Inpainting** (gruppo di 2 persone). Contiene esclusivamente numeri verificati nelle run Kaggle `07 → 10`, spiegazioni delle metriche, riferimenti bibliografici e limiti metodologici.

---

## 1. Audit del Dataset e Garanzia Anti-Leakage (`LibriTTS-R 16 kHz`)

Verificato programmaticamente sui manifest ufficiali (`manifests/{train,validation,test}.jsonl`) in `notebooks/kaggle_10_final_test_freeze.ipynb`:

| Split | Sorgente LibriTTS-R | Clip | % Clip | Ore | % Ore | Speaker unici | Durata media |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `train.clean.100+360` | `44,472` | `92.58%` | `30.0` | `92.59%` | `1,127` | `2.43 s` |
| `validation` | `dev.clean` | `1,765` | `3.67%` | `1.2` | `3.70%` | `40` | `2.45 s` |
| `test` | `test.clean` | `1,801` | `3.75%` | `1.2` | `3.70%` | `38` | `2.40 s` |
| **Totale** | **3 split disgiunti** | **`48,038`** | **`100%`** | **`32.4`** | **`100%`** | **`1,205`** | **`2.43 s`** |

- **Verifica Speaker-Disjoint:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (**ZERO speaker leakage**).
- **Sottoinsieme sperimentale effettivamente usato (Method A + Method B):**
  - Training: **`8,192` clip** (`~5.5 ore`, `91.1%` del subset usato), `seed = 20260829`.
  - Validation (ablazioni, CFG sweep, scelta `Hybrid` vs `Pure`): **`400` clip** (`4.4%`), valutate su 3 regimi = **`1,200` esempi/mode**.
  - Held-Out Test Freeze (aperto **una sola volta** a modelli congelati): **`400` clip** (`4.4%`), valutate su 3 regimi = **`1,200` esempi/mode**.
- **3 Regimi di degradazione temporale pulita (`configs/inpainting/degradation_grid.json`):**
  - `mild`: `5–8%` audio mancante, buchi `40–80 ms` (frazioni di sillaba).
  - `medium`: `12–16%` audio mancante, buchi `80–160 ms` (sillabe intere).
  - `extreme`: `22–32%` audio mancante, buchi `150–300 ms` (parole intere / multi-burst).
- **4 Modalità di condizionamento testuale a test-time:**
  - `oracle`: trascrizione ground-truth esatta (limite superiore, es. editing di script/audiolibri).
  - `noisy_asr`: trascrizione predetta da Whisper sull'audio degradato (scenario realistico senza script).
  - `null`: stringa vuota `""` (fallback audio-only).
  - `shuffled`: trascrizione presa da un'altra frase del batch (controllo causale contro il *modality collapse*).

---

## 2. Suite di Metriche Usate (`src/speech_restore/training/gsr_eval.py`)

| Metrica | Intrusiva? | Direzione | Scala | Cosa misura |
| :--- | :---: | :---: | :---: | :--- |
| **WER / CER** | Trascrizione | **↓** | `0.0 → 1.0+` | Errore su parole / caratteri tramite ASR congelato (`openai/whisper-base`, con guardia anti-loop `max_new_tokens=96, no_repeat_ngram_size=4` nel freeze `test`) |
| **UTMOS** | **No** | **↑** | `1.0 → 5.0` | Naturalezza percettiva predittiva senza riferimento (`SpeechMOS utmos22_strong`, Spearman `> 0.9` con MOS umano) |
| **PESQ** (WB 16 kHz) | Sì | **↑** | `-0.5 → 4.5` | Qualità percettiva wideband ITU-T P.862.2 rispetto al pulito |
| **STOI** | Sì | **↑** | `0.0 → 1.0` | Intelligibilità acustica (correlazione inviluppi spettrali a breve termine) |
| **LSD (dB)** | Sì | **↓** | `0 → ∞ dB` | Distanza Log-Spettrale STFT (`n_fft=512, hop=128`), **invariante alla fase** |
| **SI-SDR (dB)** | Sì | **↑** | `-∞ → +∞ dB` | Fedeltà di forma d'onda campione-per-campione (molto sensibile alla fase; penalizza i vocoder Mel neurali) |
| **Paired Bootstrap CI95** | — | `CI_low > 0` | ΔWER / ΔCER | Intervallo percentile appaiato clip-per-clip su `5,000` ricampionamenti (CI 95% nominale senza correzione per molteplicità o speaker-clustering) |

**Nota chiave:** Nessuna singola metrica basta da sola (`UTMOS` premia audio naturale anche con parole inventate in `shuffled`; `SI-SDR` penalizza tutti i vocoder Mel che non replicano la fase esatta; `WER` non misura la naturalezza timbrica).

---

## 3. Diagnostica Vocoder Upper Bound (32 clip pulite LibriTTS-R 16 kHz)

Clean Ground Truth `UTMOS = 4.230`. Test FFT round-trip 16→24→16 kHz: `max_err = 3.3e-7`, `LSD = 0.0116 dB` (il collo di bottiglia era il vocoder 24 kHz, non il resampling).

| Vocoder | Sample Rate | Resampling | UTMOS ↑ | PESQ ↑ | STOI ↑ | LSD (dB) ↓ | Note diagnostiche |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `charactr/vocos-mel-24khz` | 24 kHz (100 Mel) | 16→24→16 kHz | `2.524` | `2.327` | `0.936` | `7.500` | 18/100 bande Mel morte (8–12 kHz) → soffitto percettivo basso |
| `speechbrain/tts-hifigan-libritts-16kHz` (pre-fix) | 16 kHz (80 Mel) | Nessuno | `4.024` | `2.890` | `0.177` | `19.424` | Bug SpeechBrain `inference_padding=5` (1.280 campioni = 80 ms non ritagliati) |
| **`speechbrain/tts-hifigan-libritts-16kHz` (post-fix)** | **16 kHz (80 Mel)** | **Nessuno** | **`4.023`** | **`3.030`** | **`0.895`** | **`8.633`** | **+1.50 UTMOS su Vocos**, ritardo 0 ms, stats reali `mean=-4.858, std=2.265` |

---

## 4. Studio Preliminare — Stress-Test Noisy GSR (`kaggle_07`, 600 clip val)

Setup: 4.096 clip train × 20 epoche (`x1`-residual OT-CFM + `Vocos 24 kHz`, Peak VRAM `2.4–3.05 GiB`), degrado composito (rumore + riverbero + clipping + packet loss).

- **Ablazione formulazione CFM:** Velocity-CFM pura (`WER = 0.938, UTMOS = 1.28`) → `x1`-Residual OT-CFM (`mild WER = 0.2813`, `-10..18 dB LSD`).
- **Solver ablation (32 clip `mild`):** `midpoint 10 step` (`WER=0.2836, UTMOS=1.914, PESQ=1.619`) vs `1-step direct` (`WER=0.2836, UTMOS=1.705, PESQ=1.595`).

| Modello (Phase 07 GSR) | Mode | Mild WER / UTMOS / LSD / PESQ / STOI | Severe WER / UTMOS / LSD / PESQ / STOI | Extreme WER / UTMOS / LSD / PESQ / STOI |
| :--- | :--- | :---: | :---: | :---: |
| `ablation_0` (Wave-U-Net) | `null` | `0.2269 / 2.212 / 21.33 / 1.450 / 0.899` | `0.9917 / 1.459 / 33.14 / 1.062 / 0.719` | `2.3387 / 1.304 / 31.42 / 1.038 / 0.502` |
| `ablation_1` (Audio-only, 8.66M) | `null` | `0.2999 / 1.920 / 11.35 / 1.645 / 0.867` | `1.0753 / 1.453 / 14.79 / 1.236 / 0.728` | `1.4554 / 1.340 / 16.53 / 1.085 / 0.582` |
| `ablation_2` (Text naive, 14.04M) | `oracle` | `0.2857 / 1.898 / 11.15 / 1.642 / 0.869` | `0.8555 / 1.443 / 14.18 / 1.242 / 0.737` | `1.3570 / 1.323 / 16.12 / 1.083 / 0.576` |
| `ablation_3` (Full + Anti-Collapse + CFG) | `oracle` | `0.2813 / 1.946 / 11.30 / 1.658 / 0.866` | `0.9965 / 1.454 / 14.41 / 1.243 / 0.731` | `1.1828 / 1.343 / 16.06 / 1.088 / 0.588` |
| `ablation_3` (Full) | `null` | `0.3038 / 1.938 / 11.38 / 1.650 / 0.865` | `1.0707 / 1.444 / 14.82 / 1.233 / 0.726` | `1.4577 / 1.340 / 16.50 / 1.084 / 0.581` |

*Takeaway:* `ablation_3` risolve il collapse anche sotto rumore estremo (`1.183 vs 1.458`), ma il collo di bottiglia di `Vocos 24 kHz` + rumore composito limita `UTMOS < 1.95`, motivando la pipeline nativa 16 kHz su temporal-gap inpainting pulito (**Method A & Method B**).

---

## 5. Risultati su `validation` (Model Selection & Ablazioni — `kaggle_08` & `kaggle_09`, 400 clip)

### 5.1 Convergenza Training Method A (`8,192` clip × `12` epoche, `1h 42m` totali su T4)

| Modello | Parametri trainable | Tempo (12 ep.) | Peak VRAM | Best `val_loss` | Configurazione loss |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `inpaint_ablation_1` (Audio-only) | `8,614,861` | `30.3 min` | `1.38 GiB` | `0.1351` | `masked_loss_weight = 4.0`, `ctc_w = 0.0` |
| `inpaint_ablation_2` (Text naive) | `13,995,533` | `33.8 min` | `1.48 GiB` | `0.0634` | `masked_loss_weight = 1.0`, `ctc_w = 0.0` |
| `inpaint_ablation_3` (Full + CTC + CFG) | `14,009,978` | `34.9 min` | `1.48 GiB` | `0.1666` | `masked_loss_weight = 4.0`, **`ctc: 2.381 → 0.062`** (`ctc_w = 0.25`) |

> **Nota metodologica fondamentale:** Le `val_loss` grezze dei 3 modelli **non sono direttamente confrontabili in valore assoluto** perché usano pesi diversi (`masked_loss_weight = 1.0` vs `4.0`, dove `1.0` media ~85% di frame osservati banali da copiare) e `ablation_3` somma anche `+0.25 * L_CTC`. La tabella mostra la convergenza monotona (e il crollo della CTC loss `2.381 → 0.062`), mentre il confronto equo si fa solo sulle metriche downstream.

### 5.2 CFG Scale Sweep su `ablation_3` (`validation`, `extreme`, 150 clip, `oracle`)

| CFG Scale `w` | WER ↓ | UTMOS ↑ | LSD (dB) ↓ | PESQ ↑ | STOI ↑ | Note |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.0` / `1.0` | `0.3506` | `2.578` | `5.662` | `1.309` | `0.778` | Condizionamento puro (`v_cond`) |
| `0.5` | `0.9960` | `2.522` | `5.825` | `1.299` | `0.769` | Sotto-guida + outlier loop Whisper |
| **`1.5` (congelato per `test`)** | `0.3126` | **`2.584`** | **`5.638`** | **`1.311`** | **`0.780`** | **Migliore su 4 metriche su 5** |
| `2.0` | **`0.2900`** | `2.578` | `5.673` | `1.308` | `0.778` | Miglior WER (-6.1% vs `w=1.0`) |

### 5.3 Confronto Method B `Pure` vs `Hybrid` su `validation` (`kaggle_09`, 400 clip, `seed=20260829`)

| Modello Method B (337M frozen) | Mode | Mild WER / UTMOS / LSD / PESQ / STOI | Medium WER / UTMOS / LSD / PESQ / STOI | Extreme WER / UTMOS / LSD / PESQ / STOI |
| :--- | :--- | :---: | :---: | :---: |
| `method_b_f5tts_pure` | `oracle` | **`0.0913`** / `3.413 / 1.434 / 2.469 / 0.966` | `0.0965 / 3.231 / 2.691 / 2.027 / 0.926` | `0.1005 / 3.065 / 5.010 / 1.542 / 0.856` |
| `method_b_f5tts_pure` | `noisy_asr` | `0.1057 / 3.413 / 1.446 / 2.453 / 0.965` | `0.1885 / 3.215 / 2.818 / 1.944 / 0.916` | `0.4737 / 2.993 / 6.033 / 1.371 / 0.790` |
| `method_b_f5tts_pure` | `null` | `0.1188 / 3.279 / 1.664 / 2.276 / 0.955` | `0.2798 / 3.023 / 3.355 / 1.732 / 0.887` | `0.5599 / 2.716 / 6.618 / 1.293 / 0.762` |
| `method_b_f5tts_pure` | `shuffled` | `0.1197 / 3.379 / 1.585 / 2.317 / 0.957` | `0.2838 / 3.165 / 3.344 / 1.720 / 0.884` | `0.5782 / 2.874 / 6.601 / 1.300 / 0.762` |
| **`method_b_f5tts_hybrid` (selezionato per `test`)** | **`oracle`** | `0.0962 /` **`3.561 / 1.425 / 2.814 / 0.969`** | **`0.0959 / 3.327 / 2.677 / 2.157 / 0.929`** | **`0.0999 / 3.127 / 4.939 / 1.594 / 0.858`** |
| `method_b_f5tts_hybrid` | `null` | `0.1240 / 3.471 / 1.559 / 2.598 / 0.964` | `0.2801 / 3.143 / 3.274 / 1.827 / 0.895` | `0.5589 / 2.823 / 6.460 / 1.328 / 0.769` |
| `method_b_f5tts_hybrid` | `shuffled` | `0.1219 / 3.533 / 1.541 / 2.647 / 0.964` | `0.2801 / 3.271 / 3.292 / 1.815 / 0.892` | `0.5794 / 2.964 / 6.457 / 1.335 / 0.768` |

*Motivazione della selezione su validation:* `Hybrid` (fusione adattiva `F5-TTS + Wave-U-Net 05b` + composizione bit-exact `observed_max_error = 0.0`) batte `Pure` su **tutte e 5 le metriche** su `medium` ed `extreme`, e migliora nettamente `PESQ` (`+0.345`) e `UTMOS` (`+0.148`) su `mild` a fronte di un lieve `+0.49%` WER.

---

## 6. Risultati Finali su Held-Out `test.clean` (`kaggle_10`, 400 clip × 3 regimi)

Eseguito **una sola volta** con modelli congelati (`ablation_3` con `cfg_scale = 1.5`) e valutatore unificato `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` identico per tutti i modelli (`1h 52m 19s` su T4, zero errori).

### 6.1 Tabella Maestra Definitiva su `test.clean`

| Modello | Mode | Mild WER / CER / UTMOS / LSD / PESQ / STOI / SI-SDR | Medium WER / CER / UTMOS / LSD / PESQ / STOI / SI-SDR | Extreme WER / CER / UTMOS / LSD / PESQ / STOI / SI-SDR |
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

### 6.2 Paired Bootstrap CI95 su `test.clean` — Within-Model (`5,000` resample, `comparison - oracle`)

**18 su 18 confronti within-model con CI 95% percentile nominale che esclude lo zero** (senza correzione per molteplicità o clustering per speaker):

| Modello | Confronto (`oracle` vs ...) | Regime | ΔWER ↑ | CI 95% WER | Esclude 0 | ΔCER ↑ | CI 95% CER |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Method A Full | `null` | `mild` | `+1.47%` | `[+0.64%, +2.33%]` | **Sì** | `+0.95%` | `[+0.46%, +1.49%]` |
| Method A Full | `null` | `medium` | `+8.33%` | `[+6.85%, +9.78%]` | **Sì** | `+6.13%` | `[+5.17%, +7.15%]` |
| Method A Full | `null` | `extreme` | **`+22.42%`** | `[+20.03%, +24.87%]` | **Sì** | `+16.69%` | `[+15.04%, +18.38%]` |
| Method A Full | `shuffled` | `mild` | `+1.88%` | `[+1.01%, +2.84%]` | **Sì** | `+0.88%` | `[+0.45%, +1.34%]` |
| Method A Full | `shuffled` | `medium` | `+11.42%` | `[+9.48%, +13.34%]` | **Sì** | `+8.16%` | `[+6.92%, +9.39%]` |
| Method A Full | `shuffled` | `extreme` | **`+25.39%`** | `[+22.87%, +27.95%]` | **Sì** | `+19.90%` | `[+18.19%, +21.68%]` |
| Method A Full | `noisy_asr` | `mild` | `+1.24%` | `[+0.44%, +2.33%]` | **Sì** | `+0.80%` | `[+0.30%, +1.53%]` |
| Method A Full | `noisy_asr` | `medium` | `+4.66%` | `[+3.37%, +5.96%]` | **Sì** | `+3.26%` | `[+2.47%, +4.05%]` |
| Method A Full | `noisy_asr` | `extreme` | `+14.42%` | `[+12.18%, +16.81%]` | **Sì** | `+11.46%` | `[+9.91%, +13.03%]` |
| Method B Hybrid | `null` | `mild` | `+2.55%` | `[+1.77%, +3.38%]` | **Sì** | `+1.84%` | `[+1.33%, +2.39%]` |
| Method B Hybrid | `null` | `medium` | `+18.47%` | `[+16.52%, +20.54%]` | **Sì** | `+11.96%` | `[+10.83%, +13.16%]` |
| Method B Hybrid | `null` | `extreme` | **`+46.09%`** | `[+43.83%, +48.39%]` | **Sì** | `+32.96%` | `[+31.53%, +34.43%]` |
| Method B Hybrid | `shuffled` | `mild` | `+3.09%` | `[+2.18%, +4.09%]` | **Sì** | `+1.97%` | `[+1.42%, +2.57%]` |
| Method B Hybrid | `shuffled` | `medium` | `+18.63%` | `[+16.77%, +20.63%]` | **Sì** | `+12.88%` | `[+11.70%, +14.13%]` |
| Method B Hybrid | `shuffled` | `extreme` | **`+47.97%`** | `[+45.68%, +50.34%]` | **Sì** | `+33.95%` | `[+32.48%, +35.43%]` |
| Method B Hybrid | `noisy_asr` | `mild` | `+0.83%` | `[+0.29%, +1.40%]` | **Sì** | `+0.45%` | `[+0.11%, +0.79%]` |
| Method B Hybrid | `noisy_asr` | `medium` | `+8.74%` | `[+7.39%, +10.17%]` | **Sì** | `+5.62%` | `[+4.80%, +6.47%]` |
| Method B Hybrid | `noisy_asr` | `extreme` | `+30.59%` | `[+28.64%, +32.64%]` | **Sì** | `+21.88%` | `[+20.56%, +23.23%]` |

### 6.3 Paired Bootstrap CI95 su `test.clean` — Cross-Model (`5,000` resample)

| Riferimento | Confronto | Regime | ΔWER ↑ | CI 95% WER | Esclude 0 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Method A Full (oracle)` | `Wave-U-Net (null)` | `mild / medium / extreme` | `+6.00% / +13.37% / +18.56%` | `[+4.74,+7.33] / [+11.49,+15.34] / [+16.14,+21.07]` | **Sì / Sì / Sì** |
| `Method A Full (oracle)` | `Method A Audio-only (null)` | `mild / medium / extreme` | `+0.89% / +7.69% / +22.20%` | `[+0.06,+1.78] / [+6.25,+9.16] / [+19.69,+24.72]` | **Sì / Sì / Sì** |
| `Method B Hybrid (oracle)` | `Method A Full (oracle)` | `mild` | `+0.54%` | `[-0.26%, +1.36%]` | **No (WER non risolto dal CI; CER/UTMOS/PESQ/STOI favoriscono B, LSD favorisce A)** |
| `Method B Hybrid (oracle)` | `Method A Full (oracle)` | `medium / extreme` | `+5.58% / +20.61%` | `[+4.20,+7.07] / [+18.60,+22.67]` | **Sì / Sì** |
| `Method B Hybrid (oracle)` | `Method A Audio-only (null)` | `mild / medium / extreme` | `+1.44% / +13.27% / +42.81%` | `[+0.61,+2.32] / [+11.67,+14.94] / [+40.40,+45.11]` | **Sì / Sì / Sì** |
| `Method B Hybrid (oracle)` | `Wave-U-Net (null)` | `mild / medium / extreme` | `+6.54% / +18.95% / +39.17%` | `[+5.38,+7.77] / [+17.09,+20.86] / [+37.16,+41.26]` | **Sì / Sì / Sì** |

---

## 7. Analisi Qualitativa d'Ascolto (`final_test_listening_samples.zip`, `extreme`)

Osservazioni reali dai 4 clip estratti da `test.clean` (`4992`, `237`, `1284`, `27.5%–41.3%` audio mancante):

1. **Over-smoothing vs Allucinazione Fluente in modalità `null`:**
   - **`Method A (null)`** (14M, 5.5h, loss L1/MSE su Mel) produce *over-smoothing* spettrale sui buchi lunghi/finali (percepito come ovattamento o rumore residuo), ma non inventa parole fuorvianti (`WER 0.5356`).
   - **`Method B Hybrid (null)`** (337M pretrained) produce invece **allucinazioni linguistiche fluenti**: voce nitida e naturale (`UTMOS 2.823`) ma parole completamente inventate ed errate (`WER 0.5662`, peggiore di `Method A Audio-only 0.5333`).
2. **Effetto della guida testuale (`oracle`):**
   - In **`Method A Full (oracle)`** le parole nei buchi diventano riconoscibili rispetto a `null`/`Wave-U-Net` (`WER 0.536 → 0.311`), ma sui buchi più lunghi (30–41%) permane un certo impastamento spettrale dovuto alla scala ridotta (`5.5h`, `14M`).
   - In **`Method B Hybrid (oracle)`** la combinazione di pretraining su larga scala (`337M`, ~100k ore), guida testuale, fusione con `Wave-U-Net` sui micro-gap/bordi e composizione bit-exact produce raccordi quasi impercettibili all'orecchio (`WER 0.1053`, `UTMOS 3.127`).

---

## 8. Related Work & Riferimenti Bibliografici per il Report

1. **SpeechPainter** — Z. Borsos, M. Sharifi, M. Tagliasacchi, *"SpeechPainter: Text-conditioned Speech Inpainting"*, **Interspeech 2022** (`arXiv:2202.07273`). LibriTTS, Log-Mel + MelGAN, MOS/SxS; segnala over-smoothing con sola L1 e degrado su audio rumoroso/riverberato.
2. **A³T** — H. Bai et al., *"A³T: Alignment-Aware Acoustic and Text Pretraining for Speech Synthesis and Editing"*, **ICML 2022**. LibriTTS (400 clip, regione mascherata con MFA): `STOI 0.695`, `PESQ 1.379`, `MCD 5.447`.
3. **FluentSpeech** — Z. Jiang et al., *"FluentSpeech: Stutter-Oriented Automatic Speech Editing with Context-Aware Diffusion Models"*, **Findings of ACL 2023**. LibriTTS (400 clip, regione mascherata con MFA, HiFi-GAN): `STOI 0.791`, `PESQ 1.869`, `MCD 4.573`.
4. **FluentEditor / FluentEditor2** — R. Liu et al., **Interspeech 2024** / `arXiv:2410.03719`. LibriTTS (585h, 2M step A100, 400 clip, MFA): `STOI 0.793`, `PESQ 1.875`, `MCD 4.537`.
5. **Voicebox** — M. Le et al., *"Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale"*, **NeurIPS 2023**. Flow Matching non-autoregressivo su 50k+ ore + CFG + midpoint ODE; metriche: `WER`, `SIM-o/r`, `FSD`, `MOS`.
6. **F5-TTS** — Y. Chen et al., *"F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching"*, **ACL 2025** (`arXiv:2410.06885`). OT-CFM su DiT + ConvNeXt + Sway Sampling su 100k ore (Emilia) + Vocos 24 kHz; metriche: `WER` (`Whisper-large-v3`), `UTMOS`, `SIM-o`, `CMOS/SMOS`.
7. **VoiceCraft** — P. Peng et al., *"VoiceCraft: Zero-Shot Speech Editing and Text-to-Speech in the Wild"*, **ACL 2024**. Neural codec token infilling; metriche: `WER`, `UTMOS`, `SIM`, `MOS`.
8. **StoRM / FlowSE / LIFT-SE** (2023–2026) — Ibridazione discriminativo-generativo per speech restoration e analisi della *linguistic hallucination* nei modelli generativi audio (`WER`, `UTMOS`, `PESQ`, `STOI`, `LSD`).
9. **Dataset & Strumenti:** Koizumi et al., *"LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus"* (**Interspeech 2023**); Chen et al., *"WavLM"* (**IEEE JSTSP 2022**); Kong et al., *"HiFi-GAN"* (**NeurIPS 2020**); Saeki et al., *"UTMOS"* (**Interspeech 2022**); Radford et al., *"Whisper"* (**ICML 2023**).

---

## 9. Limiti Metodologici & Threats to Validity (da dichiarare esplicitamente)

1. **Trade-off percettivo di `Method A Full`:** su `mild` cede ~`0.10 UTMOS` e ~`0.08 PESQ` rispetto a `Method A Audio-only`, e su `extreme` ha `UTMOS` inferiore a `Wave-U-Net` (`2.629 vs 2.863`) pur battendolo nettamente su `WER` (`0.311 vs 0.497`), `LSD` (`5.56 vs 8.12 dB`) e `STOI` (`0.780 vs 0.706`); l'ascolto qualitativo conferma over-smoothing su gap del 30–41%.
2. **Effetto pavimento su `mild`:** il `92–95%` dell'audio è osservato e preservato bit-exact; la reale efficacia della guida testuale va giudicata soprattutto su `medium` ed `extreme`.
3. **Possibile overlap di dominio in `Method B` (`F5-TTS`):** pre-addestrato su ~100k ore (Emilia), non garantisce assenza di audiolibri simili a LibriVox/LibriTTS-R; va presentato come *Pretrained Upper Bound*, non come confronto a parità di dati con `Method A` (5.5h garantite speaker-disjoint).
4. **Sensibilità di `SI-SDR` alla fase:** i modelli basati su Mel + vocoder neurale (HiFi-GAN / Vocos) ricostruiscono ampiezza e fonetica senza preservare la fase esatta campione per campione dentro i gap (`SI-SDR ≈ 0 dB` su `extreme`).
5. **Assunzioni del benchmark e Future Work:** maschera binaria nota (realistica per VoIP/WebRTC PLC, non per degrado cieco); parlato inglese pulito (non rumoroso come `kaggle_07`); un solo ASR (`whisper-base`); assenza di `SIM-o` (speaker similarity) e MOS umano su larga scala, da includere come estensioni future insieme a *noisy-text augmentation* per potenziare `noisy_asr`.
