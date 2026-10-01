# Project handoff — direzione corrente

## Obiettivo

Confronto controllato fra baseline audio-only e modello audio+text per speech inpainting con packet loss Gilbert–Elliott. VAE, VQ/RVQ, codec a bitrate controllato e geometria Euclidea/geodetica sono lavoro storico.

## Stato verificato il 18 settembre 2026

- workspace attivo e fonte del codice: `/Users/francescofratello/Projects/ProjectDL`;
- il mirror ChatGPT non deve essere usato come sorgente operativa;
- la directory ProjectDL non espone attualmente metadati Git utilizzabili;
- suite pre-modifica: 27 test passati in 3,37 s;
- suite post-modifica: 27 test passati in 0,93 s;
- nessun download, accesso di rete o training eseguito;
- nessun FLAC, TAR audio o checkpoint trovato nella cartella locale;
- `train.jsonl`: 44.493 esempi, hash `474b1e50b96725dbfe17e8302ccb249796df07685ed63cf51ffd865935a0e1d5`;
- `summary.json` locale descrive solo train; validation/test sono assenti;
- lo stato non coincide con il dataset congelato più recente (44.472/1.765/1.801 esempi), quindi non va usato per full training;
- la degradazione implementata combina ancora packet loss e bandwidth reduction;
- il restorer esistente usa STFT; il backbone waveform clean non implementa ancora inpainting.

## Decisioni Fase 0

- `degradation_protocol.json` resta storico e immutato;
- `gilbert_elliott_only.json` è la config attiva proposta;
- manifest, shard loader, waveform autoencoder/loss e utility training sono candidati al riuso;
- VAE/VQ/RVQ, quantizzazione, trainer RVQ e notebook associati restano legacy in situ;
- nessun file legacy viene spostato o cancellato;
- la Fase 1 comincia dalla separazione della degradazione e dai test del nuovo contratto, usando fixture locali.

## Risultato storico conservato

Il backbone waveform clean full-training dichiarato ha best epoch 20, validation loss circa 0,19109, SI-SDR circa 25,75 dB e spectral convergence circa 0,0396. Il checkpoint non è presente localmente e l'MVP non deve dipenderne.

## Blocco prima del training reale

Recuperare e verificare i tre manifest congelati e stabilire dove risiedono gli shard. Prima di trasferimenti locali comunicare sorgente, destinazione, formato, traffico, spazio e cache. Non scaricare il corpus originale da circa 100 GB.

## Prossimo passo

La prima parte della Fase 1 è implementata: Gilbert–Elliott-only è il default del codice,
mentre la modalità storica con bandwidth reduction resta disponibile soltanto tramite
flag esplicito nel protocollo. Determinismo, cambio per epoca, padding, campioni osservati
e quota mancante sono coperti da test; la suite conta 30 test passati.

Prossimo passo: aggiungere diagnostica locale con fixture (riepilogo burst e quota
mancante, più esportazione di pochi esempi ascoltabili) e preparare il controllo
anti-leakage da eseguire quando saranno disponibili tutti e tre i manifest.

La diagnostica dataset-free è ora disponibile in `scripts/diagnose_degradation.py`.
Genera quattro WAV sintetici e `summary.json` sotto `outputs/degradation_diagnostic/`;
misura direttamente numero e durata dei burst e conferma che i campioni osservati siano
immutati. Genera inoltre `waveform_and_masks.svg`, senza dipendenze grafiche aggiuntive,
con le regioni mancanti sovrapposte alle waveform. La suite conta 33 test passati. Resta
da effettuare la revisione umana degli esempi audio.

È stato aggiunto `notebooks/kaggle_03_gilbert_elliott_only.ipynb` come fase 3 attiva
della pipeline Kaggle. Verifica gli hash dei manifest materializzati, lo speaker split,
le assegnazioni deterministiche validation/test, il batch contract e alcuni esempi reali;
esporta protocollo, summary, checksum, assegnazioni, figura e quattro WAV senza training
o duplicazione del dataset. `artifacts/projectdl_training_code.zip` è stato rigenerato
dal codice corrente (circa 52 KB) per l'upload su Kaggle. Il notebook è stato validato
staticamente ma non ancora eseguito su Kaggle.

La prima esecuzione reale della fase 3 ha superato hash, speaker split, contratto,
determinismo e disattivazione bandwidth, con medie aggregate circa 5%/10%/19–20% e burst
medi 51/91/152 ms. L'audit dettagliato ha però trovato esempi senza alcuna perdita
(mild 13–16%, medium 8,6–10,1%, severe ~4%). Il generatore e il notebook sono stati
aggiornati per ricampionare deterministicamente solo tali casi; il protocollo non è
congelato finché il notebook 03 aggiornato non riporta `zero_loss_examples: 0`.

La seconda esecuzione della fase 3 ha riportato zero esempi senza perdita e distribuzioni
coerenti tra validation e test (missing medio circa 6%/11%/20%, burst medio circa
59/100/158 ms): il protocollo dati è congelato.

La fase 2 è iniziata con una nuova baseline waveform audio-only. Il modello usa tre
canali (waveform degradata, maschera osservata, validità/padding), un backbone waveform
con context block dilatato non causale e copia esatta dei campioni osservati. Il nuovo
notebook `kaggle_04_waveform_audio_only_overfit.ipynb` esegue il gate su 24 clip
bilanciate. La suite locale conta 39 test passati; il notebook non è ancora stato
eseguito su Kaggle.
