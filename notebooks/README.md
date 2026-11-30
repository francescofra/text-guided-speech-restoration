# Pipeline Kaggle

> **Stato:** Tutte le fasi sperimentali (`01 → 10`) sono **completate**, incluso il **Final Held-Out `test.clean` Freeze (`kaggle_10`)**. I risultati completi e verificati sono raccolti in [`docs/REPORT_DATA_AND_METRICS.md`](../docs/REPORT_DATA_AND_METRICS.md).

---

## Pipeline Finale (Fasi 07–10 — Completate)

### 07 — Stress-Test Noisy GSR & Diagnostica Vocoder
`kaggle_07_gsr_mini_flowse_ablation.ipynb` valuta `Mini-FlowSE` (`x1`-residual OT-CFM + `Vocos 24 kHz`) su 4.096 clip train × 20 epoche e 600 clip validation sotto degrado composito (rumore + riverbero + clipping + packet loss). Dimostra che `ablation_3` risolve il modality collapse anche su `extreme` (`WER 1.183` vs `null 1.458`), ma isola il collo di bottiglia percettivo di `Vocos 24 kHz` (`UTMOS` max `2.524` per 18/100 bande Mel morte 8–12 kHz), motivando il passaggio al vocoder nativo 16 kHz.

### 08 — Method A: Clean 16 kHz Inpainting (`Mini-FlowSE` + `HiFi-GAN 16 kHz` + Aux CTC + CFG)
`kaggle_08_inpainting_16k_hifigan_ablation.ipynb` addestra da zero i 3 modelli di Method A su `8,192` clip × `12` epoche (`1h 42m` totali su T4, Peak VRAM `1.38–1.48 GiB`), verifica il vocoder `speechbrain/tts-hifigan-libritts-16kHz` post-fix 80 ms (`UTMOS 4.023, PESQ 3.030, STOI 0.895`) e valuta `ablation_0..3` su `400` clip validation × 3 regimi puliti (`mild`, `medium`, `extreme`), inclusi CFG scale sweep (`0.0..2.0`, selezionando `CFG = 1.5`) e Paired Bootstrap CI95. Dimostra il modality collapse in `ablation_2` e la sua risoluzione in `ablation_3` (`ctc: 2.381 → 0.062`).

### 09 — Method B: Pretrained Upper Bound (`F5-TTS` 337M Pure & Hybrid)
`kaggle_09_method_b_f5tts_inpainting_16k.ipynb` valuta in zero-shot `SWivid/F5-TTS` (`F5TTS_v1_Base`, `337M` frozen, `NFE=16`, `CFG=2.0`, `target_rms=0.1` sui soli campioni osservati) in versione `Pure` e `Hybrid` (fusione adattiva con `Wave-U-Net 05b` + composizione bit-exact `observed_max_error == 0.0`) sugli identici `400` clip validation di `kaggle_08` (`1h 34m` su T4, zero training). Seleziona `method_b_f5tts_hybrid` come vincitore di Method B per il freeze su `test`.

### 10 — Final Held-Out `test.clean` Freeze (Chiusura Sperimentale)
`kaggle_10_final_test_freeze.ipynb` apre **`test.clean` una sola volta** con tutti i modelli e iperparametri congelati (`1h 52m` su T4, zero errori, nessun ri-upload di `projectdl-code` necessario):
1. Esegue audit programmatico speaker-disjoint (`train 44,472` / `val 1,765` / `test 1,801`; `0` speaker overlap).
2. Usa `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` identico per tutti i modelli.
3. Valuta `Wave-U-Net 05b`, `Method A Audio-only`, `Method A Text Naive`, `Method A Full (CFG=1.5)` e `Method B F5-TTS Hybrid` su `400` clip `test.clean` × 3 regimi (`1,200` esempi/mode) su tutte le modalità (`oracle`, `noisy_asr`, `null`, `shuffled`).
4. Esporta `final_test_master_table.csv`, Paired Bootstrap CI95 within-model (`18/18` significativi, $p < 0.05$) e cross-model, grafici PNG e `final_test_listening_samples.zip`.

---

## Fasi Preliminari & Baseline (01–06c — Storico)

### 06a — Gate text-guided

`kaggle_06a_text_guided_overfit.ipynb` richiede il codice corrente, gli shard della
fase 02 e il checkpoint validato `wave_unet_pilot_best.pt`. Crea una cache fonetica
versionata con espeak, misura uso del testo e risorse e non istanzia mai il test.
Internet deve essere abilitato durante il setup: se l'immagine Kaggle non contiene un
phonemizer, il notebook installa esplicitamente il piccolo pacchetto `espeak-ng`.

## 06b — Pilot text-guided speaker-disjoint

`kaggle_06b_text_guided_pilot.ipynb` usa gli stessi 2.048/600 ID di 05b, inizializza
il backbone da `wave_unet_pilot_best.pt` e seleziona il checkpoint sulla missing-L1.
Soltanto dopo il training scarica Whisper Tiny English congelato alla revisione fissata
e confronta audio-only, correct, null e shuffled con WER/CER paired su medium+severe.
Il test non viene istanziato e il full training resta vietato se il gate fallisce.

## 06a2 — Audit forced alignment oracle

`kaggle_06a2_oracle_alignment_audit.ipynb` usa un phoneme recognizer CTC congelato
su 24 clip train per produrre intervalli fonetici oracle e misurare l'intersezione con
i burst. Non addestra il restorer e non carica validation o test. Il gate verifica
copertura del vocabolario, successo, confidenza e presenza di fonemi interamente persi.

Questa directory contiene soltanto i notebook validi per il progetto corrente.
Dataset, shard e checkpoint restano su Kaggle; il codice riutilizzabile appartiene a
`src/speech_restore` e viene caricato tramite `artifacts/projectdl_training_code.zip`.

## 01 — Audit e selezione

`notebook_01_audit_selection.ipynb` controlla il mirror Kaggle di LibriTTS-R e crea
manifest deterministici speaker-disjoint. Non copia né ricampiona audio. Richiede il
dataset originale come input, CPU e Internet disabilitato.

## 02 — Materializzazione audio

`notebook_02_materialize_audio.ipynb` verifica i manifest della fase 01, ricampiona
solo le clip selezionate in FLAC mono 16 kHz e produce sei shard TAR deterministici con
checksum. Richiede LibriTTS-R e l'output salvato della fase 01.

## 03 — Audit della degradazione GE-only

`kaggle_03_gilbert_elliott_only.ipynb` collega gli shard della fase 02 e l'archivio di
codice corrente. Verifica hash, split speaker-disjoint, assegnazioni deterministiche,
loader, maschere e padding; esporta protocollo, riepilogo, checksum e pochi esempi audio.
Non esegue training e non materializza copie degradate del dataset.

## 04 — Gate waveform audio-only

`kaggle_04_waveform_audio_only_overfit.ipynb` esegue l'overfit gate su 24 esempi reali,
otto per severità. Il modello riceve waveform degradata, maschera osservata e maschera
di padding; predice solo le regioni mancanti e copia esattamente i campioni osservati.

Il gate è stato superato: missing-L1 da 0,087849 (copy-input) a 0,004636, riduzione
94,7%, con errore massimo nullo sui campioni osservati.

## 05 — Pilot waveform audio-only speaker-disjoint

`kaggle_05_waveform_audio_only_pilot.ipynb` confronta tre varianti controllate su 2.048
esempi train e 600 validation selezionati deterministicamente. Ogni variante usa tre
epoche, lo stesso seed e lo stesso budget. Il notebook misura copy-input, metriche
globali e per severità, supporta resume a livello di epoca e sceglie il vincitore sulla
missing-L1 di validation. Il test non viene caricato.

Le varianti sono: baseline della fase 04, peso missing-only ridotto e context block
esteso. Il pilot è stato eseguito: la baseline ha migliorato la missing-L1 solo dello
0,25%, con lieve regressione SI-SDR; le altre varianti non hanno battuto copy-input.
Questo gate non è considerato superato.

## 04b — Gate Wave-U-Net a bassa compressione

`kaggle_04b_wave_unet_overfit.ipynb` verifica la nuova architettura prima di ripetere il
pilot. La rete usa quattro riduzioni 2× (16× totale invece di 320×), skip connection e
contesto dilatato non causale. Il gate resta una riduzione minima del 50% della
missing-L1 sulle stesse 24 clip, con campioni osservati invariati.

Il gate è stato superato: missing-L1 da 0,087849 a 0,013693, riduzione dell'84,4%;
SI-SDR da 11,16 a 28,39 dB, errore massimo nullo sui campioni osservati e best step
2900/3000.

## 05b — Pilot Wave-U-Net speaker-disjoint

`kaggle_05b_wave_unet_pilot.ipynb` addestra una sola configurazione preregistrata su
2.048 esempi train e la valuta su 600 esempi validation con speaker mai visti. Prevede
fino a 12 epoche (circa 3.072 aggiornamenti), scheduler, early stopping dopo almeno sei
epoche, resume e selezione sulla missing-L1. Il test non viene istanziato.

Il gate richiede almeno il 5% di miglioramento relativo su copy-input, limite inferiore
del bootstrap paired al 95% maggiore di zero, regressione SI-SDR non superiore a 0,1 dB
e campioni osservati invariati. Esporta anche risultati per esempio e per severità.

## 04c — Fattibilità frozen-HuBERT

`kaggle_04c_hubert_feasibility.ipynb` è un gate concorrente, non un pilot e non accede
al test. Usa HuBERT Base congelato con masking latente esplicito, tre blocchi contestuali
addestrabili e un decoder waveform 16 kHz compatto. Prima misura picco VRAM, throughput
e durata proiettata; interrompe l'esecuzione se supera 14,5 GiB, scende sotto 0,35 step/s
o proietta oltre dieci ore per 3.000 aggiornamenti. Soltanto dopo esegue l'overfit sulle
stesse 24 clip dei gate precedenti e richiede almeno il 50% di riduzione missing-L1 con
campioni osservati invariati. Il checkpoint esclude i 95 M parametri HuBERT congelati.

Il gate è stato eseguito su Tesla T4: 0,766 GiB di picco VRAM, 14,02 micro-step/s e
6.186.049 parametri addestrabili. L'overfit ha ridotto missing-L1 da 0,087870 a 0,011288
(−87,2%), portato SI-SDR a 30,96 dB e mantenuto observed max error a zero. Il test non
è stato caricato. Il risultato autorizza il pilot speaker-disjoint, non il full training.

## 05c — Pilot frozen-HuBERT audio-only speaker-disjoint

`kaggle_05c_hubert_audio_only_pilot.ipynb` usa gli stessi 2.048 ID train e 600 ID
validation del pilot Wave-U-Net 05b. HuBERT Base è congelato; batch, epoche, scheduler,
loss, bootstrap e gate restano allineati a 05b. I checkpoint contengono soltanto i pesi
addestrabili e supportano resume a livello di epoca. Il superamento del 12,2456% ottenuto
dalla Wave-U-Net viene riportato come confronto informativo, mentre il gate obbligatorio
resta miglioramento almeno 5%, CI95 inferiore positivo, SI-SDR non regredito, campioni
osservati invariati e test mai istanziato.

Il pilot 05c è stato eseguito su Tesla T4 ed è terminato dopo sette epoche: best epoch
3, 522,1 s, picco VRAM 1,724 GiB. Il miglioramento paired missing-L1 è −0,443%, CI95
inferiore non positivo e SI-SDR regredito. Campioni osservati e chiusura del test sono
stati rispettati, ma il gate è fallito. Non procedere al full training di questa
configurazione.

## 04d — Gate zero-shot del checkpoint HuBERT–HiFi-GAN ufficiale

`kaggle_04d_official_hubert_zero_shot.ipynb` verifica il sistema preaddestrato
pubblicato dagli autori, che è sostanzialmente diverso dalla configurazione 05c. Scarica
circa 3,87 GB di asset ufficiali fissati per revisione e SHA-256, carica l'esatto HuBERT
Large Fairseq, il codebook VCTK a 500 unità, il d-vector e il generatore HiFi-GAN.

Il gate non esegue training e usa 24 esempi di validation, otto per severity. HuBERT e
speaker encoder ricevono esclusivamente la waveform degradata; il clean viene usato
solo per le metriche dopo l'inferenza. Il confronto con copy-input e con il checkpoint
Wave-U-Net avviene sugli stessi esempi. Il test non viene istanziato. Il notebook è
pronto ma non è ancora stato eseguito su Kaggle.

## 06a3 — Audit allineamento da audio degradato

`kaggle_06a3_degraded_alignment_audit.ipynb` confronta, sugli stessi 24 esempi train,
l'allineamento ottenibile dall'input degradato con l'oracle ottenuto dall'audio pulito.
È il gate di deployability necessario prima del pilot con conditioning fonetico temporale:
non esegue training e non istanzia validation o test.

## 06a4 — Gate text-use con allineamento temporale

`kaggle_06a4_temporally_aligned_overfit.ipynb` riusa gli span deployable prodotti da
06a3 e congela il checkpoint Wave-U-Net di 05b. Addestra soltanto il piccolo ramo di
conditioning locale su 24 esempi train. Il gate richiede un vantaggio preregistrato del
testo corretto sia su null sia su shuffled, oltre a gradienti, risorse e preservazione
esatta dei campioni osservati. Non carica validation o test.

## 05d — Benchmark pretrained audio-only (UniPASE DeWavLM-Omni) e ibrido

`kaggle_05d_unipase_pretrained_pilot.ipynb` valuta il modello pretrained a 16 kHz
`Xiaobin-Rong/unipase` (`DeWavLM-Omni` + `Adapter` + `Vocoder_DWO-L1`) sugli stessi 600
esempi di validation del pilot 05b (`seed=20260829`, epoch 0), sia in versione
`unipase_aligned` sia in versione ibrida boundary-aware `unipase_hybrid_wave_unet` con il
checkpoint `wave_unet_pilot_best.pt`. Riporta metriche waveform (`missing_l1`, `SI-SDR`),
metriche spettrali phase-invariant nelle regioni mancanti (`missing_spectral_l1`,
`missing_envelope_l1`) e WER/CER con Whisper Tiny congelato. Il test non viene istanziato.

## 06c — Benchmark pretrained text-guided (F5-TTS Flow-Matching) e ibrido

`kaggle_06c_f5tts_pretrained_text_guided_pilot.ipynb` valuta `SWivid/F5-TTS`
(`F5TTS_v1_Base` + `Vocos`) per infilling non-autoregressivo multi-burst guidato dal
testo sugli stessi 600 esempi validation di 05b. Confronta `copy_input`, `wave_unet_05b`,
`f5_tts_correct` e le tre condizioni controllate dell'ibrido (`f5_hybrid_correct`,
`f5_hybrid_null`, `f5_hybrid_shuffled`) con bootstrap paired su metriche acustiche,
spettrali missing-only e WER/CER Whisper Tiny. Il test resta chiuso.
