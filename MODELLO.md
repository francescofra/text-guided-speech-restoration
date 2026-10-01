# Contratto e architettura dell'MVP

## Obiettivo vincolante

Il task corrente è text-guided packet-loss concealment:

```text
waveform degradata + maschera temporale + trascrizione corretta -> waveform restaurata
```

Il confronto principale contiene soltanto una baseline audio-only e lo stesso sistema, per quanto possibile, condizionato dal testo. VAE, KL, VQ/RVQ, codebook, bitrate, quantizzazione Euclidea/geodetica e modello autoregressivo sono legacy e fuori scope per la prima versione.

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

La nuova configurazione è `configs/data/gilbert_elliott_only.json`. La vecchia `configs/data/degradation_protocol.json` resta congelata come riferimento storico.

## Composizione dell'output

```text
missing = valid_samples & ~time_observed
restored = where(time_observed, degraded_waveform, prediction)
```

Il padding è escluso dalla loss. Un eventuale crossfade ai bordi dei burst dovrà essere breve, testato e documentato. Le regioni osservate devono restare identiche o quasi.

## Baseline audio-only

Input: waveform degradata e maschera come canale esplicito. Si riutilizzano, ove utile, encoder e decoder di `waveform_autoencoder.py`, aggiungendo un context model temporale non causale nel bottleneck. Il task è offline e può usare contesto sinistro e destro.

Gate: overfit di 16–32 clip; calo della loss missing-only; conservazione delle regioni osservate; miglioramento rispetto alla copia dell'input; sensibilità ad audio e maschera.

## Modello audio+text

Mantiene backbone audio, decoder, loss, dati e budget della baseline. Aggiunge tokenizer semplice e versionato, text encoder Transformer leggero, una cross-attention con query audio e key/value testuali, e fusione residua/gated prima del decoder.

Per l'MVP non si usa forced alignment oracle. Positional encoding e cross-attention sono la prima scelta; bias monotono o forced alignment saranno considerati solo se la diagnostica dimostra un problema di allineamento.

## Loss e metriche

La loss phase-aware waveform già validata è il punto di partenza: waveform L1, log-magnitude multirisoluzione, spectral convergence e complex-STFT L1. I pesi devono essere rivalidati sul restauro e il padding escluso.

Le metriche vanno riportate globalmente e nelle regioni mancanti: waveform L1, errori spettrali, spectral convergence e SI-SDR. WER/CER e speaker cosine con modelli congelati entrano dopo i pilot e richiedono audit di dipendenze/licenze.

## Moduli riutilizzati e legacy

Riutilizzare o adattare: `data/manifest.py`, `data/shards.py`, `data/degradation.py`, `models/waveform_autoencoder.py`, `losses/waveform_codec.py`, `training/metrics.py`, `training/checkpointing.py` e `training/waveform_backbone.py`.

Legacy, preservati ma fuori dalla nuova pipeline: `continuous_vae.py`, `vq_vae.py`, `waveform_vq_vae.py`, le loss VAE/VQ, `waveform_rvq.py`, `train_waveform_rvq.py` e relative config/notebook. Il restorer STFT esistente è una baseline esplorativa, non automaticamente il modello principale.
