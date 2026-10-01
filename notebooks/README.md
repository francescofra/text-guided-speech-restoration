# Pipeline Kaggle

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
esteso. Il notebook è pronto ma non ancora eseguito su Kaggle.
