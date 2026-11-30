# Handoff operativo

Aggiornato: 30 novembre 2026 — **Progetto sperimentale completato (Fasi 01–10 + Held-Out `test` Freeze).** Vedi la sezione finale *Chiusura Operativa* in fondo al file e [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md) per tutti i risultati verificati.

## Obiettivo

Confrontare, sullo stesso task di **text-guided speech inpainting** a 16 kHz speaker-disjoint (`LibriTTS-R`), la baseline audio-only (`Wave-U-Net 05b`), **Method A** (`Mini-FlowSE 16 kHz` addestrato da zero con anti-collapse + Aux CTC + CFG) e **Method B** (`F5-TTS Hybrid`, upper bound pretrained 337M + `Wave-U-Net 05b`).

## Fonte di verità

- repository GitHub: `https://github.com/giuxeppe/text-guided-speech-restoration` (branch `feat/text-conditioned-gsr`);
- dataset, shard, GPU, checkpoint e output pesanti: Kaggle;
- dati verificati per il report finale: [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md).

## Stato dati

- train: 44.472 esempi, 30,000378 h, 1.127 speaker;
- validation: 1.765 esempi, 1,200033 h, 40 speaker;
- test: 1.801 esempi, 1,200044 h, 38 speaker;
- sei shard clean materializzati, circa 2,185 GiB;
- manifest locali reali esclusi da Git perché la copia train disponibile è obsoleta.

Hash congelati dei manifest:

```text
train       2e9130bd719f0300fbf89c9616b385c1843208218015ccbf9dd648d411a014e0
validation  573f72a88268aec016a8d88f7b773eccfe493acaa6b09baf42c7c8febdcf99fc
test        f872ee28add37dc29eaa6d5ab21c6d3f779f24b9a9f1e489b87aeb3cad88233d
```

## Protocollo congelato

GE-only, pacchetti da 20 ms, seed `20260829`; mild/medium/severe con perdita nominale
5/10/20% e burst nominale 3/5/8 pacchetti. I casi senza perdita vengono ricampionati in
modo deterministico. Train varia deterministicamente per epoca; validation/test sono
fissi a epoca 0. La severità è solo metadato di analisi.

L'audit reale ha riportato zero esempi evaluation senza perdita e missing medio circa
6%/11%/20%, con burst medio circa 59/100/158 ms.

## Baseline iniziale e nuovo candidato

La baseline iniziale `WaveformInpaintingNetwork` usa waveform degradata,
`time_observed` e `valid_samples`, con contesto non causale dilatato nel bottleneck.
L'output copia esattamente le regioni osservate. Il gate del primo modello compresso su
24 clip ha ottenuto:

- missing-L1: 0,087849 copy-input → 0,004636 dopo training;
- riduzione: 94,7%;
- SI-SDR: 11,16 dB copy-input → 37,73 dB;
- observed max error: 0;
- best step: 2900/3000.

Il risultato prova capacità e correttezza tecnica, non generalizzazione. Il pilot ha poi
mostrato che il bottleneck 320× non generalizza in modo utile. Il nuovo candidato
`WaveUNetInpaintingNetwork` mantiene lo stesso contratto ma usa compressione 16×, skip
connection e contesto dilatato non causale. Il gate 04b ha ottenuto:

- missing-L1: 0,087849 copy-input → 0,013693 dopo training;
- riduzione: 84,4%;
- SI-SDR: 11,16 dB copy-input → 28,39 dB;
- spectral convergence: 0,292694 → 0,050701;
- observed max error: 0;
- best step: 2900/3000.

Il gate tecnico della Wave-U-Net è superato. La minore capacità di memorizzazione
rispetto al vecchio modello (84,4% contro 94,7%) non determina la generalizzazione.

## Esito Fase 05 compressa

Il pilot della baseline compressa 320× è stato eseguito su 2.048 esempi train e 600
validation per tre epoche. La baseline ha migliorato la missing-L1 solo dello 0,25%
(0,087252 → 0,087031), peggiorando leggermente SI-SDR e complex-L1. Le varianti con
loss più bilanciata e contesto esteso non hanno battuto copy-input. Il test non è stato
caricato. Il risultato va considerato inconcludente/negativo, non un gate superato.

La diagnosi è una compressione temporale eccessiva: il bottleneck a 50 frame/s deve
rigenerare fase e pitch senza skip. È stata quindi introdotta una Wave-U-Net PLC da
1,85 M parametri, quattro downsampling 2× (16× totale), skip encoder-decoder e contesto
dilatato non causale. Il pilot 05b è stato eseguito su 2.048 esempi train e 600
validation: miglioramento missing-L1 del 12,25%, CI bootstrap paired 95%
[10,93%, 13,62%], win fraction 83,5%, campioni osservati invariati e tutti i gate
superati. I guadagni per severity sono 17,63% mild, 10,57% medium e 6,55% severe. Il
test non è stato istanziato.

Prima di ogni GPU run: condividere config, budget, metriche, gate, input Kaggle e output
attesi. Aggiornare questo documento solo con risultati verificabili.

## Candidato frozen-HuBERT — gate 04c superato

Per massimizzare la qualità senza rendere il progetto incompatibile con Kaggle è stato
aggiunto un candidato basato su HuBERT Base congelato. Il modello usa masking latente
esplicito, un adapter contestuale a 256 canali e un decoder waveform 16 kHz compatto;
i campioni osservati vengono ricomposti rigidamente. HuBERT conta circa 95 M parametri
ma non riceve gradienti; il conteggio addestrabile reale viene registrato dal notebook.

Il notebook 04c è stato eseguito su una Tesla T4. Il benchmark ha misurato 100.557.761
parametri totali, 6.186.049 addestrabili, 0,766 GiB di picco VRAM e 14,02 micro-step/s;
la durata proiettata per 3.000 aggiornamenti con accumulo 2 era 0,119 h. Il gate di
risorse è quindi superato con ampio margine.

Sulle stesse 24 clip dell'overfit gate, il modello ha ridotto missing-L1 da 0,087870 a
0,011288 (−87,2%), aumentato SI-SDR da 11,16 a 30,96 dB, ridotto spectral convergence
da 0,292694 a 0,044446 e mantenuto observed max error a zero. Best update: 2700/3000.
Il test non è stato caricato. Questo risultato autorizza un pilot speaker-disjoint, ma
non costituisce ancora evidenza di generalizzazione né di superiorità sulla Wave-U-Net.

Il pilot autorizzato è implementato in
`notebooks/kaggle_05c_hubert_audio_only_pilot.ipynb` ma non è ancora stato eseguito.
Usa gli stessi 2.048 ID train e 600 ID validation di 05b, batch 8, massimo 12 epoche,
selezione su validation missing-L1 e lo stesso gate statistico della Wave-U-Net. I
checkpoint sono ripristinabili a livello di epoca ed escludono i pesi HuBERT congelati.
Il confronto con il miglioramento Wave-U-Net del 12,2456% è informativo e non modifica
il gate preregistrato. Il test resta chiuso.

### Esito pilot 05c frozen-HuBERT

Il pilot è stato eseguito su Tesla T4 ed è terminato per early stopping dopo sette
epoche. Best epoch: 3; tempo di training 522,1 s; picco VRAM 1,724 GiB. Il miglioramento
paired missing-L1 rispetto a copy-input è stato −0,443%: non ha raggiunto il minimo del
5%, il limite inferiore CI95 non è positivo e SI-SDR è regredito. I campioni osservati
sono rimasti invariati e il test non è stato caricato. Il gate 05c è quindi fallito.

Il risultato mostra che l'architettura entra ampiamente nelle risorse disponibili, ma
che adapter e decoder addestrati direttamente sul piccolo pilot non generalizzano la
mappatura da rappresentazioni HuBERT mascherate alla waveform. La Wave-U-Net resta la
baseline audio-only ufficiale. Non avviare il full training di questa configurazione
HuBERT né aprire il test.

### Audit del sistema HuBERT–HiFi-GAN pubblicato

Il fallimento di 05c non basta a escludere il metodo pubblicato: 05c era una nostra
architettura semplificata e non usava né le 500 unità HuBERT discrete, né il d-vector
del parlante, né il generatore HiFi-GAN preaddestrato rilasciato dagli autori. L'audit
completo è in `docs/HUBERT_CHECKPOINT_AUDIT.md`.

Gli asset minimi ufficiali per inferenza occupano circa 3,87 GB (3,60 GiB), quindi una
valutazione zero-shot su Kaggle è materialmente fattibile senza training. Il checkpoint
VCTK pubblicato non usa F0. Tuttavia, lo script dimostrativo ufficiale usa anche la
waveform pulita per ricavare codici esterni al gap e speaker embedding: questa procedura
non è ammessa nel nostro protocollo e sovrastimerebbe la qualità in un caso reale.

Il solo esperimento HuBERT ora autorizzato è pertanto un gate zero-shot su 24 clip di
validation, con checkpoint fissati dagli hash, feature e d-vector calcolati unicamente
dall'audio degradato, ricomposizione esatta dei campioni osservati e test ancora chiuso.
Il gate è implementato in `notebooks/kaggle_04d_official_hubert_zero_shot.ipynb` ma non
è ancora stato eseguito. Richiede il dataset Phase-02, il codice corrente, il checkpoint
`wave_unet_pilot_best.pt`, GPU e Internet durante setup/download. Dichiara circa 3,87 GB
di traffico per i pesi, verifica dimensioni e SHA-256 e non contiene optimizer o loop
di training. Non progettare il fine-tuning prima di aver esaminato questo risultato.

Il primo setup su Kaggle Python 3.12 si è fermato, prima del download dei checkpoint,
per il noto errore `dataclass` di Fairseq 0.12.2. Il notebook è stato aggiornato con la
patch `default_factory` proposta upstream; al prossimo tentativo si può rieseguire
dall'inizio senza dover recuperare o cancellare asset parziali.

Il secondo setup ha confermato la correzione Fairseq ed è poi arrivato allo stesso
errore nei dataclass di Hydra 1.0.7. Il notebook applica adesso anche la correzione dei
nove default Hydra prima di importare Fairseq. Anche questo arresto è avvenuto prima
del download dei checkpoint.

Il terzo setup ha applicato entrambe le patch, ma l'inizializzatore Fairseq ha passato
`dataclasses.MISSING` a OmegaConf invece di invocare i nuovi `default_factory`. Il
notebook corregge ora anche quel lookup, con controllo del frammento atteso e hash
prima/dopo. L'arresto è ancora precedente al download dei checkpoint.

Il quarto setup ha superato questi punti ed è poi fallito sul default mutabile
`TransformerConfig.encoder`. Per evitare patch iterative, il notebook migra ora tutti
e soli i campi Fairseq individuati via AST con forma `x: Classe = Classe()` dentro una
classe `@dataclass`; ogni file viene ricompilato e gli hash vengono registrati. Anche
questo arresto è avvenuto prima del download dei checkpoint.

## Proposta text-guided successiva

Il paper SIEDD/HiCoDD è direttamente pertinente ma il training pubblicato (DiT 24×1024,
quattro codebook, 512 step di sampling, 550.000 update su GigaSpeech XL) non è
riproducibile nel budget. La proposta concreta è quindi PC-Wave-U-Net, documentata in
`docs/TEXT_GUIDED_ARCHITECTURE_PROPOSAL.md`: backbone Wave-U-Net validato, fonemi,
percorso semantico bidirezionale a 50 Hz e fusione gated nel bottleneck.

Non implementare ancora il full training. L'ordine è 06a overfit/resource/text-use
gate, poi 06b sugli stessi split del pilot audio-only. Correct/null/shuffled text e
WER/CER medium+severe sono necessari per dimostrare che il testo viene realmente usato.

La fase 06a è implementata in `notebooks/kaggle_06a_text_guided_overfit.ipynb`.
Il modello conta 6.171.986 parametri con un vocabolario di esempio da 80 simboli,
carica obbligatoriamente `wave_unet_pilot_best.pt` e installa espeak-ng nel setup se
l'immagine Kaggle non lo contiene, per poi creare `phoneme_cache.json`. Internet deve
quindi essere abilitato. Eseguire 06a prima di progettare
06b; conservare `summary.json`, `history.json`, `phoneme_cache.json`, curva e checkpoint.

06a è stato eseguito con successo: missing-L1 correct `0,023745`, null `0,023849`,
shuffled `0,023966`, riduzione sul copy-input 70,3%, observed max error zero, picco
VRAM 3,62 GiB e pilot proiettato 0,42 ore. Tutti i gate tecnici sono passati; il
vantaggio correct/null è però piccolo e non costituisce ancora evidenza linguistica.

La fase 06b è implementata in `notebooks/kaggle_06b_text_guided_pilot.ipynb`. Usa gli
stessi subset di 05b, seleziona il checkpoint solo sulla missing-L1 e calcola WER/CER
con Whisper Tiny English congelato soltanto alla fine. Il gate richiede correct migliore
di null e shuffled su medium+severe con evidenza bootstrap; non aprire il test se fallisce.

### Esito pilot 06b text-guided (PC-Wave-U-Net)

Il pilot speaker-disjoint 06b è stato eseguito su GPU Kaggle (1813,2 s, 6.819.026 parametri,
12 epoche su 2.048 ID train, valutazione su 600 ID validation con best epoch 11 / index 10).

I gate acustici sono passati:
- missing-L1 correct (0,078162) non regredisce rispetto ad audio-only (0,080058, miglioramento del 2,37%);
- SI-SDR non regredisce (14,67 dB contro 14,30 dB di audio-only reference);
- campioni osservati rigorosamente preservati (observed max error = 0,0).

I gate linguistici ASR sono invece falliti:
- WER overall: audio-only 24,43%, correct 23,91%, null 23,85%, shuffled 23,89%;
- CER overall: audio-only 15,48%, correct 14,91%, null 14,87%, shuffled 14,91%;
- WER severe: audio-only 39,34%, correct 37,65%, null 37,43%, shuffled 37,57%;
- correct vs null (medium+severe): riduzione assoluta WER −0,10%, CI95 [−0,27%, 0,0%];
- correct vs shuffled (medium+severe): riduzione assoluta WER −0,03%, CI95 [−0,10%, 0,0%];
- limite inferiore bootstrap paired CI95 non positivo per alcuna metrica linguistica.

Il gate 06b è fallito ed è registrato come risultato negativo valido:
il lieve miglioramento complessivo rispetto alla baseline acustica (24,43% → 23,91% WER)
è dovuto al fine-tuning aggiuntivo del backbone acustico e non all'uso dell'informazione fonetica,
dato che le condizioni null e shuffled ottengono prestazioni indistinguibili.
La cross-attention globale a 50 Hz non riesce a veicolare l'informazione fonetica precisa nei gap
locali senza un allineamento temporale esplicito (forced alignment).
In conformità con il protocollo preregistrato: il full training 06c resta bloccato e il test set chiuso.

### Audit tokenizer dopo 06b

Il conteggio di 6.819.026 parametri implica un vocabolario di 3.450 token, incompatibile
con un inventario fonetico inglese. La pipeline v1 con `--ipa=3` ha quindi prodotto
unità troppo frammentate o aggregate e 06b non costituisce un test affidabile del
conditioning a livello di fonema. Il risultato negativo resta valido per quella
configurazione, ma non va generalizzato a un modello fonetico corretto.

La pipeline v2 usa i mnemonici ASCII di espeak (`-x --sep=_`), fonemizza ogni parola
separatamente, inserisce `<wb>`, riusa una cache per parola e impone un vocabolario tra
20 e 256 simboli. I notebook 06a/06b stampano cinque esempi e si arrestano prima del
training se il gate fallisce. Prima di qualunque nuova run GPU, eseguire 06a soltanto
fino alla cella della cache fonetica e conservare dimensione, versione ed esempi.

L'audit v2 è passato su Kaggle: espeak-ng 1.51, vocabolario di 73 simboli ed esempi
correttamente segmentati; il modello torna a circa 6,17 M parametri. Non ripetere il
training 06a. Il passo successivo è `notebooks/kaggle_06a2_oracle_alignment_audit.ipynb`:
usa il checkpoint fonetico CTC Meta congelato, allinea 24 clip train pulite e misura
quali fonemi sono coperti dai burst. Non addestra il restorer e non istanzia validation
o test. Conservare `summary.json` e `oracle_alignment_audit.jsonl`.

06a2 è passato su 24/24 clip: unknown-phone fraction zero, probabilità media 0,807868
e 15 esempi con almeno un fonema interamente mancante (mild 3/8, medium 4/8,
severe 8/8; 50 fonemi completamente mancanti in totale). Questo dimostra che il testo
contiene informazione non recuperabile dall'input, ma l'allineamento oracle usa il target
pulito e non è disponibile in inferenza. Prima di addestrare il restorer temporale eseguire
`notebooks/kaggle_06a3_degraded_alignment_audit.ipynb`: confronta gli span prodotti
dall'audio degradato con l'oracle sugli stessi 24 esempi train. Il pilot è autorizzato
solo se i gate di errore temporale, IoU, confidenza e successo passano; validation e test
restano chiusi.

Il passo implementato successivo è 06a4: un `TemporallyAlignedPhonemeWaveUNet` colloca
gli embedding fonetici sugli span ricavati dall'audio degradato e li fonde localmente
nel bottleneck tramite FiLM gated. In `kaggle_06a4_temporally_aligned_overfit.ipynb`
il backbone 05b resta congelato e vengono addestrati solo embedding/conv/FiLM sui 24
esempi train già auditati. Per autorizzare il pilot servono almeno +2% correct vs null
e +1% correct vs shuffled in missing-L1, oltre ai gate tecnici. Il notebook richiede
come input anche `degraded_alignment_audit.jsonl`; validation e test restano chiusi.

In parallelo, per confrontare la baseline 05b con modelli generativi pretrained ad alta
capacità senza violare i vincoli anti-leakage né `observed_max_error == 0.0`, sono stati
introdotti:
- `src/speech_restore/models/pretrained_restoration.py` (resampling bandlimited
  16 kHz <-> 24 kHz, proiezione maschere frame-level, allineamento in-gap di RMS/polarità
  e continuità ai bordi, fusione ibrida adattiva Wave-U-Net + Pretrained);
- `src/speech_restore/training/benchmark.py` (metriche spettrali ed envelope
  phase-invariant missing-only, bootstrap paired verso `copy-input` e verso `05b`,
  generazione leaderboard unificata);
- `notebooks/kaggle_05d_unipase_pretrained_pilot.ipynb` (benchmark audio-only UniPASE
  `DeWavLM-Omni` + ibrido su 600 validation) e
  `notebooks/kaggle_06c_f5tts_pretrained_text_guided_pilot.ipynb` (benchmark audio+text
  `F5-TTS` Flow-Matching + ibrido con controlli `correct`/`null`/`shuffled` su 600
  validation);
- `docs/PRETRAINED_BENCHMARK_AND_HYBRID_DESIGN.md` e `scripts/package_code.py`.
Il test set resta chiuso in tutti gli esperimenti fino alla Fase 09 inclusa.

---

## Chiusura Operativa — Fasi 07–10 & Final Held-Out `test` Freeze (Completato)

**Aggiornato:** 30 novembre 2026 | **Repository:** `https://github.com/giuxeppe/text-guided-speech-restoration` (`feat/text-conditioned-gsr`)

Tutte le fasi sperimentali sono **completate e chiuse**: non sono necessari ulteriori training o run Kaggle.

### Sintesi avanzamento Fasi 07–10
- **Fase 07 (`kaggle_07_gsr_mini_flowse_ablation.ipynb`):** stress-test Noisy GSR (`MiniFlowSE` + `Vocos 24 kHz`, 4.096 train / 600 val) + diagnostica vocoder (`Vocos 24 kHz UTMOS 2.524` vs `speechbrain/tts-hifigan-libritts-16kHz` post-fix 80 ms `UTMOS 4.023, PESQ 3.030, STOI 0.895`).
- **Fase 08 (`kaggle_08_inpainting_16k_hifigan_ablation.ipynb`):** training completo **Method A** (`ablation_1..3`, 8.192 clip × 12 epoche, `1h 42m` su T4, Peak VRAM `1.38–1.48 GiB`) + eval 400 clip validation + CFG sweep (`cfg_scale = 1.5` congelato) + Bootstrap CI95. `ablation_2` prova il *modality collapse*; `ablation_3` lo risolve (`ctc: 2.381 → 0.062`).
- **Fase 09 (`kaggle_09_method_b_f5tts_inpainting_16k.ipynb`):** eval zero-shot **Method B** (`F5TTS_v1_Base` 337M `Pure` vs `Hybrid` con `Wave-U-Net 05b`) sugli identici 400 clip validation (`1h 34m` su T4). Selezionato `method_b_f5tts_hybrid` per il freeze finale.
- **Fase 10 (`kaggle_10_final_test_freeze.ipynb`):** **Final Held-Out `test.clean` Freeze** (`1h 52m` su T4, 400 clip × 3 regimi = 1.200 esempi/mode, `GuardedWhisperTranscriber(max_new_tokens=96, no_repeat_ngram_size=4)`):
  - Audit speaker-disjoint certificato (`train 44,472` / `val 1,765` / `test 1,801`; `0` speaker overlap).
  - `Method A Full (14M, oracle)`: `WER 0.1107 / 0.1640 / 0.3113`, `UTMOS 3.356 / 3.027 / 2.629`, `STOI 0.958 / 0.902 / 0.780`.
  - `Method B Hybrid (337M, oracle)`: `WER 0.1053 / 0.1081 / 0.1053`, `UTMOS 3.544 / 3.331 / 3.127`, `STOI 0.968 / 0.932 / 0.854`.
  - `Method B Hybrid (noisy_asr)`: `WER 0.1136 / 0.1955 / 0.4112`, `UTMOS 3.542 / 3.311 / 3.064`.
  - **Paired Bootstrap CI95:** `18/18` confronti within-model significativi ($p < 0.05$); `Method A Full` batte significativamente `Wave-U-Net` e `Audio-only` su tutti e 3 i regimi e pareggia `Method B Hybrid` su `mild` (`Δ = +0.54%`, CI `[-0.26%, +1.36%]`).

### Stato Finale Codice & Documentazione
- **Test e lint locali:** `pytest -q` (`74 passed`), `ruff check src tests scripts` (clean).
- **Archivio codice Kaggle:** `artifacts/projectdl_training_code.zip` (`SHA-256: b6c5471a...`, allineato all'ultima release).
- **Fonte unica per il report finale:** [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md) (tabelle complete, Bootstrap CI95, analisi d'ascolto, bibliografia e limiti).

