# ProjectDL — Text-guided speech restoration

Il progetto confronta due sistemi di **speech inpainting offline** sullo stesso task:

1. **audio-only**: waveform degradata + maschera temporale;
2. **audio+text**: gli stessi input + trascrizione corretta.

L'obiettivo è misurare se il testo migliora la ricostruzione delle regioni mancanti senza perdere identità vocale. La prima versione usa soltanto packet loss temporale Gilbert–Elliott (pacchetti da 20 ms): niente bandwidth reduction, VAE, VQ/RVQ, bitrate o quantizzazione geodetica nella pipeline attiva.

## Stato verificato il 18 settembre 2026

- i test locali passano: 27/27;
- il progetto attivo e punto di riferimento è `/Users/francescofratello/Projects/ProjectDL`;
- la directory non contiene attualmente metadati Git utilizzabili;
- è presente il solo manifest MVP `train.jsonl`; validation e test dichiarati nei vecchi documenti non sono presenti nel mirror e vanno recuperati/verificati prima del training;
- non sono presenti waveform, shard audio o checkpoint nella cartella locale;
- la pipeline implementata applica ancora Gilbert–Elliott + bandwidth reduction e deve essere adattata nella Fase 1;
- il restorer esistente opera su STFT; il backbone waveform è un autoencoder clean e non è ancora un modello di restoration.

## Organizzazione

```text
configs/                 Configurazioni riproducibili
src/speech_restore/      Dati, degradazioni, modelli, loss e training
scripts/                 Entry point
notebooks/               Launcher Kaggle e analisi storiche
tests/                   Test locali veloci
data/manifests/          Metadati leggeri, non audio
artifacts/               Piccoli pacchetti di codice storici
```

Il codice VAE/VQ/RVQ e i notebook associati sono conservati come lavoro storico: non fanno parte dell'MVP corrente e non vanno riavviati senza una decisione esplicita.

## Sviluppo locale

```bash
source .venv/bin/activate
python -m pytest -q
```

I test non richiedono il dataset completo. Prima di scaricare audio occorre concordare sorgente, destinazione assoluta, formato, traffico, spazio e cache. Il training completo resta su Kaggle dopo il superamento dei gate locali e dei pilot.

Vedere `MODELLO.md` per il contratto, `PIPELINE_RICERCA.md` per il piano e `HANDOFF.md` per lo stato operativo.

Per lavorare in coppia o avviare un secondo assistente AI, partire da
`COLLABORATION_HANDOFF.md` e `GEMINI_START_PROMPT.md`.
