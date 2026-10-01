# Dataset MVP: LibriTTS-R

## Decisione

Sorgente: `mythicinfinity/libritts_r` su Hugging Face, licenza indicata nella dataset card: CC BY 4.0. Il repository contiene circa 101 GB, perciò la prima fase usa streaming e crea manifest leggeri senza duplicare l'intero corpus.

Configurazione Hugging Face: `clean`.

Subset iniziale:

| Split progetto | Split sorgente | Target | Filtro durata |
|---|---|---:|---:|
| train | `train.clean.100` + `train.clean.360` | 30 h | 1–4 s |
| validation | `dev.clean` | 1,5 h | 1–4 s |
| test | `test.clean` | 1,5 h | 1–4 s |

La selezione è deterministica e round-robin per speaker. Prima di scrivere i manifest viene verificata l'assenza di speaker condivisi tra le tre partizioni.

Il pool di training usa entrambi gli split clean: `train.clean.100` da solo non contiene abbastanza ore dopo il filtro massimo di 4 secondi. Il builder fallisce esplicitamente se, dopo i filtri, un target non può essere raggiunto.

`dev.clean` contiene circa 1,62 ore dopo il filtro, quindi validation e test sono fissati a 1,5 ore. Ogni manifest viene scritto appena il relativo split è completato, prima di iniziare il successivo.

## Installazione

Creare un ambiente Python 3.11 e installare:

```bash
python -m pip install -e '.[dev]'
```

## Smoke test

Il primo comando legge al massimo 100 esempi per split e verifica l'integrazione senza costruire il subset completo:

```bash
python scripts/prepare_libritts_r.py --max-source-examples 100 \
  --output-dir data/manifests/libritts_r_smoke
```

Poi eseguire i test:

```bash
pytest
```

## Creazione manifest MVP

```bash
python scripts/prepare_libritts_r.py
```

Output:

```text
data/manifests/libritts_r_mvp/
  train.jsonl
  validation.jsonl
  test.jsonl
  summary.json
```

Ogni riga contiene ID, speaker, capitolo, durata, sample rate, testo originale e normalizzato e un riferimento stabile alla sorgente HF. Il waveform non viene ancora ricampionato o duplicato. Il passo successivo materializzerà esclusivamente gli ID selezionati a 16 kHz e calcolerà statistiche audio/QC.

## Note importanti

- La sorgente è a 24 kHz; il resampling a 16 kHz avverrà dopo il freeze dei manifest.
- Le degradazioni non vengono salvate: saranno generate on-the-fly da seed e parametri registrati.
- `text_normalized` sarà il testo di training; `text_original` resta per audit.
- La revisione HF è configurabile. Prima delle run finali va sostituito `main` con un commit hash immutabile.
- I file audio devono essere redistribuiti nel rispetto della licenza e con attribuzione al corpus originale e al mirror.
