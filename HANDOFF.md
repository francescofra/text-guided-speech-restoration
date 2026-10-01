# Handoff operativo

Aggiornato: 1 ottobre 2026.

## Obiettivo

Confrontare, sullo stesso task di packet-loss concealment Gilbert–Elliott, un modello
waveform audio-only e lo stesso sistema condizionato dalla trascrizione corretta.

## Fonte di verità

- codice locale: `/Users/francescofratello/Projects/ProjectDL`;
- repository privato: `https://github.com/francescofra/text-guided-speech-restoration`;
- dataset, shard, GPU, checkpoint e output pesanti: Kaggle;
- il mirror ChatGPT non è una sorgente operativa.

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

## Baseline corrente

`WaveformInpaintingNetwork` usa waveform degradata, `time_observed` e `valid_samples`,
con contesto non causale dilatato nel bottleneck. L'output copia esattamente le regioni
osservate. Il gate su 24 clip ha ottenuto:

- missing-L1: 0,087849 copy-input → 0,004636 dopo training;
- riduzione: 94,7%;
- SI-SDR: 11,16 dB copy-input → 37,73 dB;
- observed max error: 0;
- best step: 2900/3000.

Il risultato prova capacità e correttezza tecnica, non generalizzazione.

## Prossimo passo

Creare da zero la fase 05: pilot waveform audio-only speaker-disjoint con 2–4 varianti
motivate, stesso subset, seed, degradazioni e budget. Selezione esclusivamente su
validation; il test resta chiuso. Dopo il pilot: full audio-only, gate e pilot
audio+text matched, full audio+text, freeze e singola valutazione test.

Prima di ogni GPU run: condividere config, budget, metriche, gate, input Kaggle e output
attesi. Aggiornare questo documento solo con risultati verificabili.
