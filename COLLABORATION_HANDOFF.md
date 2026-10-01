# ProjectDL — handoff per collaborazione a due persone

Aggiornato: 1 ottobre 2026.

Questo documento permette a un secondo sviluppatore e al suo assistente AI di entrare
nel progetto senza ricostruire decisioni, esperimenti e vincoli dalla cronologia della
chat originale. Va letto integralmente prima di modificare codice o lanciare notebook.

## 1. Obiettivo scientifico vincolante

Il progetto confronta due sistemi di **text-guided speech restoration**:

```text
audio-only: audio degradato + maschera temporale -> audio restaurato
audio+text: audio degradato + maschera temporale + trascrizione -> audio restaurato
```

Domanda principale: la trascrizione permette di ricostruire parti mancanti meglio del
solo contesto acustico, mantenendo identità vocale, prosodia e continuità?

La prima versione non include codec neurali, quantizzazione, bandwidth reduction,
testo errato/scambiato o molte famiglie di degradazione.

## 2. Fonti operative

- Il codice sorgente di riferimento è la cartella `ProjectDL` sul computer dello
  sviluppatore. Il percorso assoluto è specifico della macchina e non va hardcodificato.
- Kaggle contiene dataset, shard, output dei notebook, GPU e checkpoint pesanti.
- I notebook devono essere launcher/audit leggibili; la logica riutilizzabile appartiene
  a `src/speech_restore`.
- Waveform, TAR, checkpoint, cache, ambienti e output di training non vanno versionati.

Il repository privato condiviso è
`https://github.com/francescofra/text-guided-speech-restoration`. Il ramo `main` è la
base comune; ogni modifica va sviluppata su un branch e integrata tramite pull request.

## 3. Dataset e pipeline Kaggle

Dataset: subset speaker-disjoint di LibriTTS-R, mono 16 kHz, clip 1–4 secondi.

| Split | Esempi | Ore | Speaker |
|---|---:|---:|---:|
| train | 44.472 | 30,000378 | 1.127 |
| validation | 1.765 | 1,200033 | 40 |
| test | 1.801 | 1,200044 | 38 |

Pipeline ufficiale:

1. `notebook_01_audit_selection.ipynb`: audit e selezione manifest.
2. `notebook_02_materialize_audio.ipynb`: resampling 16 kHz e sei TAR clean, circa
   2,185 GiB.
3. `kaggle_03_gilbert_elliott_only.ipynb`: protocollo di degradazione, loader e audit.
4. `kaggle_04_waveform_audio_only_overfit.ipynb`: gate del modello compresso iniziale.
5. `kaggle_04b_wave_unet_overfit.ipynb`: gate tecnico Wave-U-Net, superato.
6. `kaggle_05b_wave_unet_pilot.ipynb`: pilot speaker-disjoint Wave-U-Net corrente.

I notebook 01 e 02 non devono essere rieseguiti senza motivo. Gli shard clean restano
immutabili; Gilbert–Elliott viene applicato on-the-fly.

Hash dei manifest materializzati:

```text
train       2e9130bd719f0300fbf89c9616b385c1843208218015ccbf9dd648d411a014e0
validation  573f72a88268aec016a8d88f7b773eccfe493acaa6b09baf42c7c8febdcf99fc
test        f872ee28add37dc29eaa6d5ab21c6d3f779f24b9a9f1e489b87aeb3cad88233d
```

## 4. Protocollo di degradazione congelato

- Gilbert–Elliott-only, pacchetti da 20 ms;
- seed globale `20260829`;
- mild: loss nominale 5%, burst medio nominale 3 pacchetti;
- medium: loss nominale 10%, burst medio nominale 5 pacchetti;
- severe: loss nominale 20%, burst medio nominale 8 pacchetti;
- almeno un pacchetto perso per esempio, tramite ricampionamento deterministico dei soli
  casi con degradazione vuota;
- training deterministico per `(ID, epoch, seed)` e variabile fra epoche;
- validation/test congelati a epoch 0, una degradazione e una ricostruzione per ID;
- severità e parametri generatori sono analysis-only, mai input del modello.

Audit definitivo validation/test:

| Severità | Missing medio | Burst medio |
|---|---:|---:|
| mild | 5,9–6,2% | circa 59 ms |
| medium | 11,0–11,3% | circa 99–103 ms |
| severe | 20,1–20,4% | circa 157–159 ms |

Zero esempi evaluation senza perdita. Bandwidth reduction disattivata.

## 5. Contratto dati

Input visibili al modello:

- `degraded_waveform [B,T]`;
- `time_observed [B,T]`, booleano;
- `valid_samples [B,T]`, booleano per distinguere audio e padding;
- `text: list[str]` solo nel modello multimodale;
- `lengths [B]`.

Target: `clean_waveform [B,T]`.

Metadati esclusivamente per analisi: ID, severità, packet-loss realizzato e parametri del
generatore.

Composizione obbligatoria dell'output:

```text
restored = where(time_observed, degraded_waveform, prediction)
```

Il padding è azzerato ed escluso dalle loss. I campioni osservati devono rimanere
identici o entro una tolleranza numerica esplicitamente dichiarata.

## 6. Baseline audio-only corrente

File principali:

- `src/speech_restore/models/waveform_restoration.py`;
- `src/speech_restore/losses/waveform_restoration.py`;
- `configs/model/audio_only_waveform_overfit.json`;
- `tests/test_waveform_restoration.py`;
- `notebooks/kaggle_04_waveform_audio_only_overfit.ipynb`.

Architettura:

- input a tre canali: waveform degradata, `time_observed`, `valid_samples`;
- baseline iniziale: autoencoder waveform compresso 320× con context block dilatato;
- nuova baseline candidata: Wave-U-Net 16× con skip e contesto non causale;
- circa 1,85 milioni di parametri nella nuova configurazione;
- output hard-composed, quindi campioni osservati invariati.

Loss iniziale:

- waveform L1 missing-only, peso 5;
- waveform L1 globale;
- log-magnitude multi-resolution;
- spectral convergence;
- complex-STFT L1 phase-aware.

## 7. Risultato del gate audio-only

Overfit su 24 clip reali fisse, bilanciate 8/8/8 per severità:

| Metrica | Copy input | Prima | Dopo |
|---|---:|---:|---:|
| missing L1 | 0,087849 | 0,136327 | 0,004636 |
| observed max error | 0 | 0 | 0 |
| SI-SDR dB | 11,1639 | 8,6979 | 37,7270 |
| total loss | — | 1,357271 | 0,056740 |

Riduzione missing L1: **94,7%**. Best step: 2900/3000. Gate superato.

Interpretazione: implementazione e capacità sono corrette; non è evidenza di
generalizzazione, perché il modello può memorizzare le 24 clip.

## 8. Milestone corrente: pilot audio-only speaker-disjoint

Obiettivo: scegliere una configurazione che generalizzi prima del training sulle 30 ore.

Il primo pilot del modello compresso è stato eseguito sulle tre configurazioni seguenti, con gli stessi train
subset, validation subset, degradazioni, budget e seed:

1. configurazione corrente;
2. peso missing-only meno aggressivo;
3. campo ricettivo/context model più ampio.

La configurazione ha usato 2.048 esempi train, 600 validation e tre epoche per variante.
Il test non è stato istanziato. La migliore variante ha ottenuto solo +0,25% missing-L1
e ha peggiorato lievemente SI-SDR: il gate non è superato. La Wave-U-Net ha poi
superato il gate 04b con riduzione missing-L1 dell'84,4%, SI-SDR da 11,16 a 28,39 dB e
campioni osservati invariati.

Il prossimo esperimento è il pilot 05b su 2.048 train e 600 validation, fino a 12
epoche. Il gate preregistrato richiede miglioramento missing-L1 almeno del 5%, limite
inferiore bootstrap paired 95% positivo, regressione SI-SDR non oltre 0,1 dB e campioni
osservati invariati. Il test non viene istanziato.

Metriche minime:

- missing-region waveform L1 e miglioramento su copy-input;
- metriche spettrali missing-aware;
- SI-SDR globale;
- observed max error;
- risultati separati mild/medium/severe;
- memoria, durata e ascolto di esempi validation mai visti.

Non aprire il test. La selezione avviene soltanto su validation.

## 9. Sequenza successiva

```text
pilot audio-only speaker-disjoint
-> full audio-only
-> overfit audio+text
-> pilot audio+text matched
-> full audio+text matched
-> freeze
-> test finale una sola volta
```

Il ramo audio+text deve mantenere invariati backbone audio, decoder, loss, dati e budget
per quanto possibile. Aggiungerà tokenizer versionato, text encoder leggero,
cross-attention e fusion residua/gated.

## 10. Regole di collaborazione

1. Prima di lavorare, sincronizzare il branch principale e leggere questo documento,
   `README.md`, `MODELLO.md`, `PIPELINE_RICERCA.md` e `HANDOFF.md`.
2. Una persona per branch; nessuna modifica diretta simultanea agli stessi file.
3. Ogni cambiamento deve indicare: obiettivo, file toccati, test, costo Kaggle e artefatti.
4. Prima di lanciare GPU, condividere config e gate previsti.
5. Non modificare contemporaneamente dataset protocol e modello nello stesso esperimento.
6. Non usare il test per selezione di architetture o iperparametri.
7. Ogni notebook Kaggle salvato deve registrare versione del codice, input collegati,
   seed, config, metriche e checksum degli output.
8. Gli assistenti AI non devono inventare risultati o assumere presenti file/checkpoint.
9. In caso di conflitto, fermarsi e confrontare evidenza, diff e output riproducibili.
10. Aggiornare questo handoff dopo ogni decisione o gate rilevante.

## 11. Divisione del lavoro consigliata per il pilot

- Persona A: implementazione trainer/evaluation harness e configurazione corrente.
- Persona B: revisione indipendente delle metriche, una variante motivata del context
  model e audit del notebook Kaggle.
- Entrambi: concordare subset, budget e gate prima di eseguire; confrontare i risultati
  con una tabella unica; scegliere la configurazione senza usare il test.

Se entrambi modificano codice, la divisione va fatta per file/moduli e ricomposta tramite
review, non copiando cartelle intere da un computer all'altro.

## 12. Controlli locali

Al momento dell'handoff:

- la suite locale deve passare integralmente prima di ogni pull request;
- Ruff passa su `src`, `tests` e `scripts`;
- nessun full training del nuovo task è stato eseguito;
- il repository contiene soltanto codice e notebook della pipeline corrente.
