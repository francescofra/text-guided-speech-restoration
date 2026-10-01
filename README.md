# Text-guided speech restoration

Ricerca controllata sullo **speech inpainting offline** in presenza di packet loss:

1. audio-only: waveform degradata + maschera temporale → waveform restaurata;
2. audio+text: gli stessi input + trascrizione corretta → waveform restaurata.

L'obiettivo è misurare se il testo migliora la ricostruzione delle regioni mancanti
senza sacrificare identità vocale, prosodia o continuità. L'MVP usa solo packet loss
temporale Gilbert–Elliott con pacchetti da 20 ms.

## Stato

- dataset speaker-disjoint materializzato su Kaggle: 30 h train, 1,2 h validation,
  1,2 h test;
- protocollo GE-only verificato e congelato, senza esempi evaluation a perdita zero;
- gate della Wave-U-Net 16× superato: missing-L1 ridotta dell'84,4% su 24 clip;
- primo pilot speaker-disjoint concluso senza miglioramento robusto sul copy-input;
- nuovo pilot speaker-disjoint Wave-U-Net 05b pronto con confronto paired e bootstrap;
- test non utilizzato fino al freeze finale.

## Struttura

```text
configs/                 Protocollo dati e configurazioni attive
src/speech_restore/      Dataset, degradazione, modello, loss e utility
scripts/                 Diagnostica e preparazione dati
notebooks/               Pipeline Kaggle e launcher sperimentali validi
tests/                   Test locali senza dataset completo
data/manifests/          Piccole fixture; manifest MVP reali esclusi da Git
artifacts/               Archivio di codice da caricare su Kaggle
```

Il repository non contiene dataset audio, shard TAR, checkpoint o output di training.
Questi restano su Kaggle. Non scaricare o avviare training senza concordare sorgente,
destinazione, costo e artefatti attesi.

## Sviluppo locale

```bash
python -m pytest -q
ruff check src tests scripts
```

Per iniziare: `MODELLO.md` definisce il contratto, `PIPELINE_RICERCA.md` la sequenza
scientifica e `HANDOFF.md` lo stato operativo. Per la collaborazione usare
`COLLABORATION_HANDOFF.md`, `CONTRIBUTING.md` e `GEMINI_START_PROMPT.md`.
