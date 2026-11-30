# Contratto e Architetture del Sistema

## Obiettivo

Task di **text-guided speech inpainting** offline a 16 kHz:

```text
waveform degradata + maschera temporale + trascrizione -> waveform restaurata
```

Il confronto finale mette sullo stesso contratto, gli stessi split speaker-disjoint e le stesse 7 metriche tre famiglie di modelli: **Baseline audio-only (`Wave-U-Net 05b`)**, **Method A (`Mini-FlowSE 16 kHz`, addestrato da zero)** e **Method B (`F5-TTS Hybrid`, upper bound pretrained 337M + `Wave-U-Net 05b`)**.

---

## Contratto del Batch e Garanzia Anti-Leakage

- `clean_waveform [B, T]` — usato **solo** come target di training e per il calcolo delle metriche post-inferenza (mai passato in input al modello);
- `degraded_waveform [B, T]` — audio 16 kHz con gap temporali azzerati;
- `time_observed [B, T]` — booleano (`True` sui campioni osservati, `False` nei gap);
- `valid_samples [B, T]` — booleano (`True` sull'audio valido, `False` sul padding);
- `text: list[str]` — trascrizione condizionante (`oracle`, `noisy_asr`, `null` o `shuffled`);
- `lengths [B]`.

Metadati di analisi (`id`, `regime`, parametri di degradazione) non entrano mai nel modello. Per `Method B`, `verify_anti_leakage_signature` verifica a runtime che il generatore riceva esclusivamente `(degraded_24k, edit_mask, texts)`.

### Composizione Bit-Exact delle Zone Osservate

Sia in Method A (`compose_observed_waveform=True`) sia in Method B (`F5TTSInpaintingWrapper`), i campioni osservati vengono preservati **bit-exact** (`observed_max_error == 0.0`) mediante `in_gap_boundary_align_and_blend`, che allinea RMS/bordi esclusivamente all'interno dei gap con una breve rampa di crossfade anti-click ai margini.

---

## 1. Baseline Audio-Only — `Wave-U-Net 05b`

- **Modulo:** [`src/speech_restore/models/waveform_restoration.py`](src/speech_restore/models/waveform_restoration.py) (`WaveUNetInpaintingNetwork`).
- **Architettura:** U-Net temporale 1D a 4 livelli di downsampling 2× (compressione totale 16×), skip connection encoder–decoder e blocco di contesto dilatato non causale nel bottleneck.
- **Input:** 3 canali `[degraded_waveform, time_observed, valid_samples]` (nessun testo).
- **Ruolo:** baseline waveform solida e componente di fusione ibrida sui micro-gap/bordi per Method B.

---

## 2. Method A — `Mini-FlowSE 16 kHz` (Addestrato da zero)

- **Modulo:** [`src/speech_restore/models/mini_flowse.py`](src/speech_restore/models/mini_flowse.py) (`MiniFlowSE`, `HiFiGAN16kMelExtractor`, `HiFiGAN16kVocoderWrapper`).
- **Configurazioni:** `configs/inpainting/ablation_{1,2,3}_*.json` (8.61M audio-only; 14.00M text naive; 14.01M full).
- **Rappresentazione e Vocoder nativo 16 kHz:**
  - Log-Mel a 80 bande Slaney a 16 kHz (`hop=256`, `win=1024`, `n_fft=1024`, `mel_mean=-4.86`, `mel_std=2.27`), **zero resampling** 16→24→16 kHz.
  - Vocoder congelato `speechbrain/tts-hifigan-libritts-16kHz` con crop simmetrico dei `5` frame di `inference_padding` (1.280 campioni = 80 ms) che alza il ceiling di copy-synthesis a `UTMOS 4.023 / PESQ 3.030 / STOI 0.895`.
- **Formulazione Generativa:** `x1`-residual Optimal-Transport Conditional Flow Matching (OT-CFM) su backbone Transformer 6 layer (`hidden_dim=320`, 8 head, `ff_dim=896`), integrato in inferenza con solver ODE `midpoint` a `10` step.
- **Condizionamento Multimodale:**
  - Feature acustiche contestuali da `microsoft/wavlm-base-plus` congelato (proiettate a 128 dim).
  - Encoder fonetico (`EnglishPhonemizer` + Transformer 2 layer) integrato via Cross-Attention.
- **4 Meccanismi Anti-Collapse (`ablation_3` vs `ablation_2`):**
  1. **Masking temporale leak-free in training** (`p=0.70`, blocchi `100–250 ms` azzerati anche sulla waveform prima di WavLM);
  2. **Loss pesata 4× sui frame mancanti** (`masked_loss_weight=4.0`);
  3. **Auxiliary CTC Phoneme Alignment Loss** (`ctc_loss_weight=0.25`, converge da `2.381` a `0.062`);
  4. **Text dropout `20%` + Classifier-Free Guidance (`CFG = 1.5`)** selezionata tramite sweep su validation.

---

## 3. Method B — `F5-TTS Hybrid` (Pretrained Upper Bound)

- **Modulo:** [`src/speech_restore/models/pretrained_restoration.py`](src/speech_restore/models/pretrained_restoration.py) (`F5TTSInpaintingWrapper`).
- **Backbone:** `SWivid/F5-TTS` (`F5TTS_v1_Base`, `337,096,804` parametri frozen, DiT + ConvNeXt text refinement + `Vocos 24 kHz`, `NFE=16`, `CFG=2.0`, `sway=-1.0`, normalizzazione `target_rms=0.1` stimata esclusivamente sui campioni osservati).
- **Fusione Ibrida:** combina adattivamente `F5-TTS` (dominante nel centro dei gap semantici lunghi, `max_pretrained_weight=0.85`) e `Wave-U-Net 05b` (sui micro-gap corti e bordi di transizione), seguita da composizione bit-exact (`observed_max_error == 0.0`).

---

## 4. Suite di Valutazione e Moduli Attivi

- **Valutazione unificata:** [`src/speech_restore/training/gsr_eval.py`](src/speech_restore/training/gsr_eval.py) + [`src/speech_restore/training/gsr_runner.py`](src/speech_restore/training/gsr_runner.py) + [`src/speech_restore/training/text_metrics.py`](src/speech_restore/training/text_metrics.py).
- **7 Metriche:** `WER`, `CER` (`openai/whisper-base`, wrappato in `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` nel freeze `test`), `UTMOS` (`utmos22_strong`), `PESQ` (WB 16 kHz), `STOI`, `LSD (dB)`, `SI-SDR (dB)` + **Paired Bootstrap CI95** (`5,000` resample, within-model e cross-model).
- **Moduli attivi principali:** `data/{manifest,shards,degradation,gsr_degradation}.py`, `models/{waveform_restoration,mini_flowse,pretrained_restoration}.py`, `losses/{waveform_codec,waveform_restoration}.py`, `training/{metrics,text_metrics,gsr_eval,gsr_runner,checkpointing}.py`.
