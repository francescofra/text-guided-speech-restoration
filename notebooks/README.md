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

## Prossima fase

La fase 05 non è ancora presente. Sarà un nuovo pilot audio-only speaker-disjoint basato
sul restorer waveform della fase 04. Non riutilizzare vecchi notebook STFT o codec.
