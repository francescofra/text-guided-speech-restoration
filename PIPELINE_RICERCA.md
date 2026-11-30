# Pipeline di ricerca — text-guided speech restoration

## Domanda e confronto

La trascrizione corretta permette di ricostruire le porzioni mancanti di parlato meglio del solo contesto acustico, preservando la voce? Il confronto controllato è audio-only contro audio+text. Restano fissi split, degradazioni, backbone audio, decoder, loss, budget, selezione checkpoint e valutazione.

## Perimetro MVP

- LibriTTS-R, clip 1–4 s, mono 16 kHz, split speaker-disjoint;
- packet-loss temporale Gilbert–Elliott, pacchetti da 20 ms;
- waveform restoration offline e una ricostruzione per input;
- nessuna bandwidth reduction, VAE, quantizzazione o matrice joint/separate;
- nessuna ablation con testo errato, vuoto o scambiato nella prima versione.

## Fase 0 — riallineamento

- [x] leggere handoff e verificare lo stato reale;
- [x] verificare percorso e contenuto reale senza download/training;
- [x] eseguire test pre-modifica: 27 passati il 18 settembre 2026;
- [x] aggiornare documenti alla nuova direzione;
- [x] congelare la config Gilbert–Elliott-only;
- [x] rimuovere dal repository i filoni non appartenenti al progetto corrente;
- [x] eseguire test post-modifica e registrare l'esito in `HANDOFF.md`.

### Stato reale rilevante

La cartella di riferimento è `/Users/francescofratello/Projects/ProjectDL`; il mirror ChatGPT non è una sorgente operativa. La cartella locale non contiene audio o checkpoint. Il manifest `train.jsonl` disponibile nella copia ispezionata ha 44.493 righe e non coincide con lo stato congelato più recente dichiarato nell'handoff (44.472 esempi); validation e test non sono disponibili localmente. Questo blocca il training serio finché i manifest corretti non vengono recuperati e verificati, ma non blocca sviluppo con fixture.

## Fase 1 — data contract e diagnostica

1. [x] Separare la degradazione temporale dalla bandwidth reduction con API testabile.
2. [x] Produrre il contratto waveform e maschere, mantenendo metadati fuori dagli input.
3. [ ] Aggiungere test per determinismo, padding, quota mancante e speaker leakage: i
   primi tre sono coperti; il controllo sui manifest completi resta sospeso finché non
   sono disponibili localmente validation e test.
4. [x] Usare fixture audio sintetiche/locali, senza scaricare il corpus.
5. [ ] Visualizzare e ascoltare clean/degraded su più durate e burst: la figura SVG e i
   WAV clean/mild/medium/severe sono disponibili; resta la revisione umana d'ascolto
   prima di chiudere il gate.

Il notebook `notebooks/kaggle_03_gilbert_elliott_only.ipynb` è stato eseguito sui sei
shard reali. Non materializza copie degradate: congela protocollo e assegnazioni
evaluation e genera soltanto piccoli artefatti diagnostici.

L'audit della prima esecuzione ha rilevato degradazioni vuote nel 13–16% dei mild,
8,6–10,1% dei medium e circa 4% dei severe. Il protocollo ora ricampiona soltanto questi
casi, deterministicamente, fino a ottenere almeno un pacchetto perso. Gli esempi già
non vuoti mantengono la degradazione precedente. Il notebook 03 contiene un gate che
richiede zero esempi evaluation senza perdita prima del freeze.

Gate: determinismo riproducibile, padding escluso, maschera coerente con i campioni azzerati, quota mancante misurata e split completi senza speaker condivisi.

## Fase 2 — audio-only pilot

Implementare il restorer waveform con maschera esplicita; overfit su 16–32 clip; confrontare con copy-input missing-only; fare un pilot speaker-disjoint solo dopo il recupero concordato di manifest/audio. Config, history, checkpoint ed esempi restano fuori Git. I gate quantitativi derivano dalla copy baseline e dalla variabilità validation.

La baseline e il gate di overfit sono implementati in
`models/waveform_restoration.py`, `losses/waveform_restoration.py` e
`notebooks/kaggle_04_waveform_audio_only_overfit.ipynb`. Il subset è composto da 24
clip bilanciate per severità. Il gate richiede almeno il 50% di riduzione della waveform
L1 missing-only rispetto a copy-input e errore massimo nullo/quasi nullo sui campioni
osservati. Il notebook è stato eseguito su Kaggle e ha ridotto la missing-L1 del 94,7%
rispetto a copy-input, con errore massimo zero sui campioni osservati.

Il primo pilot speaker-disjoint sulla baseline compressa 320× non ha prodotto un
miglioramento robusto: +0,25% missing-L1 rispetto a copy-input, con lieve regressione
SI-SDR. Le altre varianti non hanno superato copy-input. Il test non è stato caricato.

La nuova baseline è una Wave-U-Net temporale con compressione 16×, skip connection e
contesto dilatato non causale. Il gate 04b su 24 clip ha ridotto la missing-L1 da
0,087849 a 0,013693 (−84,4%), portato il SI-SDR da 11,16 a 28,39 dB e preservato
esattamente i campioni osservati. Il gate tecnico è quindi superato.

Il pilot 05b usa 2.048 esempi train e 600 validation, fino a 12 epoche con early
stopping. È stato completato con un miglioramento missing-L1 del 12,25%, CI bootstrap
paired 95% [10,93%, 13,62%], win fraction 83,5%, SI-SDR non regredito e campioni
osservati invariati. Tutti i gate sono passati e il test non è stato istanziato. Non
esiste ancora un notebook di full training valido per questa pipeline.

Il candidato frozen-HuBERT ha superato il gate 04c su Tesla T4: 6,19 M parametri
addestrabili, 0,766 GiB di picco VRAM, 14,02 micro-step/s e 0,119 h proiettate per 3.000
aggiornamenti con accumulo 2. Sulle 24 clip fisse ha ridotto missing-L1 dell'87,2%
(0,087870 → 0,011288), portato SI-SDR a 30,96 dB e mantenuto i campioni osservati
invariati. L'overfit non prova generalizzazione, ma autorizza la progettazione del pilot
speaker-disjoint HuBERT. Un eventuale risultato negativo del pilot lascerà invariata la
Wave-U-Net validata.

Il pilot 05c è stato eseguito ed è terminato per early stopping dopo sette epoche. Ha
ottenuto −0,443% di miglioramento paired missing-L1, CI95 inferiore non positivo e
regressione SI-SDR; ha preservato i campioni osservati e non ha aperto il test. Il gate
è fallito. La configurazione frozen-HuBERT diretta non va promossa a full training e la
Wave-U-Net resta la baseline audio-only ufficiale.

Un audit successivo ha stabilito che 05c non era una replica del sistema pubblicato.
Gli autori rilasciano un generatore VCTK preaddestrato basato su 500 unità HuBERT
discrete e d-vector, utilizzabile in zero-shot con circa 3,87 GB di asset. Prima di
abbandonare questa famiglia è autorizzato soltanto un gate zero-shot su 24 esempi di
validation, senza training e senza accesso del modello alla waveform pulita. Lo script
ufficiale usa informazioni clean durante l'inferenza dimostrativa; tale leakage deve
essere esplicitamente eliminato. Specifiche e hash sono in
`docs/HUBERT_CHECKPOINT_AUDIT.md`. Il test resta chiuso.

## Fase 3 — audio+text pilot

La proposta preregistrata è descritta in
`docs/TEXT_GUIDED_ARCHITECTURE_PROPOSAL.md`: Phoneme-Conditioned Wave-U-Net con
backbone inizializzato dal checkpoint audio-only, encoder fonetico compatto e fusione
bidirezionale a 50 Hz. SIEDD/HiCoDD motiva fonemi e contesto bidirezionale, ma non viene
replicato da zero perché il training pubblicato richiede 550.000 step su GigaSpeech XL
e due A6000 per circa una settimana.

La fase si divide in 06a (overfit, risorse, gradienti e text sensitivity) e 06b (pilot
speaker-disjoint sugli stessi 2.048/600 ID di 05b). Il modello deve essere valutato con
testo corretto, null e shuffled; missing-L1 da sola non basta, quindi WER/CER su
medium/severe sono metriche obbligatorie. Procedere al full training 06c solo con
beneficio paired e test ancora chiuso.

Il pilot 06b è stato eseguito su GPU Kaggle: gate acustici superati (missing-L1 ridotta del
2,37% rispetto ad audio-only reference, SI-SDR 14,67 dB, campioni osservati intatti), ma
gate linguistici ASR non superati (nessun vantaggio statisticamente significativo di correct
rispetto a null o shuffled su medium+severe; CI95 bootstrap per WER/CER non positivo).
Il risultato è registrato come risultato negativo valido; il full training 06c non viene avviato
e il test set rimane chiuso.

Un audit successivo ha rilevato che i 6.819.026 parametri del run corrispondono a un
vocabolario di 3.450 unità, troppo grande per essere fonetico. Il tokenizer v1 non è
quindi riutilizzabile. La versione v2 usa mnemonici espeak ASCII e un gate obbligatorio
di 20–256 simboli; validarla senza training prima di progettare forced alignment o
ripetere il pilot.

Il tokenizer v2 ha superato l'audit con 73 simboli. Prima di modificare il restorer,
la fase 06a2 esegue un audit oracle su 24 clip train con un phoneme recognizer CTC
congelato: copertura delle etichette, successo dell'allineamento, confidenza e numero
di esempi in cui un fonema risulta interamente cancellato. Nessun training e nessun
accesso a validation/test sono autorizzati in questa fase.

L'audit 06a2 è passato (24/24 allineamenti, confidenza media 0,807868, 15 esempi con
fonemi completamente mancanti). Poiché usa audio pulito, non è ancora una procedura
disponibile in inferenza. La fase 06a3 confronta quindi l'allineamento forzato ricavato
dall'audio degradato con l'oracle sugli stessi esempi train, usando errore dei midpoint,
IoU degli span e un'analisi separata dei fonemi interamente mancanti. Solo il superamento
di questo gate autorizza il pilot con conditioning fonetico temporale.

La fase 06a4 congela il backbone audio-only validato e addestra soltanto un ramo locale
embedding–convoluzioni–FiLM alimentato dalla mappa fonetica ottenuta in 06a3. Il gate
correct/null/shuffled deve dimostrare un vantaggio causale del testo prima di spendere
GPU sul pilot speaker-disjoint; il test resta chiuso.

Le fasi 05d (`notebooks/kaggle_05d_unipase_pretrained_pilot.ipynb`) e 06c
(`notebooks/kaggle_06c_f5tts_pretrained_text_guided_pilot.ipynb`) affiancano al ramo
Wave-U-Net un benchmark controllato di modelli generativi pretrained (UniPASE
`DeWavLM-Omni` audio-only a 16 kHz e `F5-TTS` Flow-Matching audio+text a 24 kHz con
controlli `correct`/`null`/`shuffled`) e una fusione ibrida boundary-aware in-gap
(`src/speech_restore/models/pretrained_restoration.py`) con il checkpoint `05b`. Tutte
le varianti sono confrontate sugli stessi 600 esempi validation di 05b tramite
`src/speech_restore/training/benchmark.py` (metriche waveform, spettrali phase-invariant
nelle regioni mancanti e WER/CER Whisper Tiny), senza mai aprire il test set.


## Fase 4 — Flow Matching 16 kHz, Upper Bound Pretrained & Freeze Finale su Held-Out `test` (Completata)

A seguito dei risultati negativi/preliminari della Fase 3 su Wave-U-Net condizionata, il progetto è proseguito attraverso 4 fasi controllate (`kaggle_07 → kaggle_10`):

1. **Fase 07 — Stress-Test Noisy GSR & Diagnostica Vocoder (`kaggle_07`):**
   - Introduzione di `MiniFlowSE` (`x1`-residual OT-CFM + `WavLM-base-plus` + Cross-Attention fonetica + masking anti-collapse + CFG) su 4.096 clip train / 600 val con degrado composito.
   - Isolamento del collo di bottiglia percettivo di `Vocos 24 kHz` (`UTMOS = 2.524`) e correzione dello shift di 80 ms (`inference_padding=5`) di `speechbrain/tts-hifigan-libritts-16kHz` (`UTMOS = 4.023, PESQ = 3.030, STOI = 0.895`).
2. **Fase 08 — Method A: Clean 16 kHz Inpainting (`kaggle_08`):**
   - Training di `ablation_1` (Audio-only, 8.61M), `ablation_2` (Text naive, 14.00M) e `ablation_3` (Full + Leak-Free Anti-Collapse + peso 4× + Auxiliary CTC `2.381 → 0.062` + CFG, 14.01M) su `8,192` clip × `12` epoche (`1h 42m` su T4).
   - Eval su `400` clip validation × 3 regimi (`mild`, `medium`, `extreme`) + CFG sweep (`CFG = 1.5` congelato) + Paired Bootstrap CI95: dimostrazione empirica del *modality collapse* (`ablation_2`) e risoluzione causale (`ablation_3`).
3. **Fase 09 — Method B: Pretrained Flow-Matching Upper Bound (`kaggle_09`):**
   - Valutazione zero-shot di `SWivid/F5-TTS` (`F5TTS_v1_Base`, 337M frozen) in configurazione `Pure` e `Hybrid` (fusione adattiva con `Wave-U-Net 05b` + composizione bit-exact `observed_max_error == 0.0`) sugli identici `400` clip validation. Selezione di `method_b_f5tts_hybrid` per superiorità su `medium`/`extreme` e `UTMOS`/`PESQ`.
4. **Fase 10 — Final Held-Out `test.clean` Freeze (`kaggle_10` — Completato):**
   - Audit programmatico speaker-disjoint (`train 44,472` / `val 1,765` / `test 1,801`; `0` speaker overlap).
   - Unica valutazione finale su `400` clip `test.clean` × 3 regimi (`1,200` esempi/mode) con `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)` identico per tutti i modelli:
     - **Ordinamento causale perfetto `oracle < noisy_asr < null < shuffled`** su tutti e 3 i regimi sia per `Method A Full` (`extreme WER: 0.311 < 0.456 < 0.536 < 0.565`) sia per `Method B Hybrid` (`extreme WER: 0.105 < 0.411 < 0.566 < 0.585`), con **18/18 test Paired Bootstrap within-model significativi ($p < 0.05$)**.
     - **`Method A Full (14M)` batte significativamente `Wave-U-Net` e `Method A Audio-only`** su tutti e 3 i regimi (`-22.2%` abs WER vs Audio-only su `extreme`) e **pareggia statisticamente `Method B Hybrid (337M)` su `mild`** (`Δ = +0.54%`, CI `[-0.26%, +1.36%]`).
     - **Senza testo (`null`), `Method A Audio-only (8.6M)` batte `Method B Hybrid (337M)`** su `WER` e `LSD` su tutti e 3 i regimi.

Tutte le tabelle verificate, i Bootstrap CI95, l'analisi qualitativa d'ascolto, i riferimenti bibliografici e i limiti metodologici sono archiviati in [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md).

## Criterio di successo (Verificato)

- [x] Entrambi i sistemi producono audio valido su speaker mai visti (`0` overlap verificato) con `observed_max_error == 0.0`;
- [x] `Method A Audio-only` supera `Wave-U-Net` su `mild`/`medium` (`WER`, `LSD`, `PESQ`, `STOI`);
- [x] La guida testuale migliora significativamente l'intelligibilità (`WER`/`CER`) in entrambi i metodi (`18/18` Bootstrap CI95 $p < 0.05$);
- [x] Dati, configurazioni JSON, codice (`74` test verdi, `ruff` pulito) e notebook Kaggle sono interamente riproducibili.

## Artefatti

Waveform, TAR, checkpoint, cache, feature pesanti, ambienti e output di training non vanno versionati su Git e risiedono su Kaggle.

