# Contratto e architettura dell'MVP

## Obiettivo vincolante

Il task corrente è text-guided packet-loss concealment:

```text
waveform degradata + maschera temporale + trascrizione corretta -> waveform restaurata
```

Il confronto principale contiene soltanto una baseline audio-only e lo stesso sistema, per quanto possibile, condizionato dal testo. Codec neurali e quantizzazione non fanno parte di questa versione del progetto.

## Contratto del batch

- `clean_waveform [B,T]`;
- `degraded_waveform [B,T]`;
- `time_observed [B,T]` booleano, `True` sui campioni osservati;
- `valid_samples [B,T]` booleano, `True` sull'audio e `False` sul padding;
- `text: list[str]`;
- `lengths [B]`.

ID, fascia, packet-loss realizzato e parametri del generatore sono metadati di logging e analisi, mai input del modello. La severità non è visibile al modello. Validation e test devono essere deterministici per ID e seed; il training può variare la degradazione per esempio ed epoca in modo riproducibile.

## Degradazione attiva

Solo Gilbert–Elliott temporale con pacchetti da 20 ms e burst correlati. Le fasce mild/medium/severe governano campionamento e aggregazione, ma ogni input produce una sola ricostruzione. La bandwidth reduction non appartiene alla pipeline attiva.

La configurazione congelata è `configs/data/gilbert_elliott_only.json`.

## Composizione dell'output

```text
missing = valid_samples & ~time_observed
restored = where(time_observed, degraded_waveform, prediction)
```

Il padding è escluso dalla loss. Un eventuale crossfade ai bordi dei burst dovrà essere breve, testato e documentato. Le regioni osservate devono restare identiche o quasi.

## Baseline audio-only

Input: waveform degradata, maschera osservata e maschera di padding come tre canali.
La baseline corrente è una Wave-U-Net temporale: quattro downsampling 2×, skip
encoder-decoder e context model dilatato non causale nel bottleneck. La compressione
temporale è 16×, così fase e pitch non devono attraversare il vecchio collo di bottiglia
320×. Il task è offline e usa contesto sinistro e destro.

Gate: overfit di 16–32 clip; calo della loss missing-only; conservazione delle regioni osservate; miglioramento rispetto alla copia dell'input; sensibilità ad audio e maschera.

## Modello audio+text

Mantiene backbone audio, decoder, loss, dati e budget della baseline. Aggiunge tokenizer semplice e versionato, text encoder Transformer leggero, una cross-attention con query audio e key/value testuali, e fusione residua/gated prima del decoder.

Per l'MVP non si usa forced alignment oracle. Positional encoding e cross-attention sono la prima scelta; bias monotono o forced alignment saranno considerati solo se la diagnostica dimostra un problema di allineamento.

## Loss e metriche

La loss phase-aware waveform già validata è il punto di partenza: waveform L1, log-magnitude multirisoluzione, spectral convergence e complex-STFT L1. I pesi devono essere rivalidati sul restauro e il padding escluso.

Le metriche vanno riportate globalmente e nelle regioni mancanti: waveform L1, errori spettrali, spectral convergence e SI-SDR. WER/CER e speaker cosine con modelli congelati entrano dopo i pilot e richiedono audit di dipendenze/licenze.

## Moduli attivi

La pipeline usa `data/manifest.py`, `data/shards.py`, `data/degradation.py`,
`models/waveform_restoration.py`,
`losses/waveform_codec.py`, `losses/waveform_restoration.py`,
`training/metrics.py` e `training/checkpointing.py`.
