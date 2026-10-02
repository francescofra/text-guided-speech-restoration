# Proposta realistica: Phoneme-Conditioned Wave-U-Net

Aggiornato: 2 ottobre 2026.

## Decisione

La prima architettura text-guided di ProjectDL sarà una **Phoneme-Conditioned
Wave-U-Net (PC-Wave-U-Net)**. Mantiene il percorso waveform e le skip connection della
Wave-U-Net audio-only già validata, ma aggiunge un ramo fonetico compatto e una fusione
bidirezionale nel collo di bottiglia.

Non verrà addestrata da zero una versione ridotta di SIEDD/HiCoDD. Il modello originale
usa un DiT da 24 blocchi e hidden size 1024, quattro codebook EnCodec, 512 passi di
sampling per codebook e 550.000 update su GigaSpeech XL; gli autori riportano circa una
settimana su due RTX A6000. Ridurre drasticamente modello, dati e sampling cambierebbe
contemporaneamente troppe variabili e renderebbe probabile una baseline codec debole.

PC-Wave-U-Net trasferisce invece gli elementi di SIEDD pertinenti e sostenibili:

- testo a livello fonetico;
- contesto acustico bidirezionale;
- fusione esplicita fra contenuto linguistico e regione mascherata;
- text dropout e confronto correct/null/shuffled per misurare l'uso effettivo del testo;
- enfasi scientifica su medium e severe, dove il segnale acustico non basta.

## Input e output

Input visibili al modello:

- waveform degradata mono 16 kHz;
- maschera temporale osservata;
- maschera di padding e lunghezze;
- trascrizione completa convertita in fonemi.

Il clean rimane esclusivamente target. L'output finale copia rigidamente i campioni
osservati e usa la predizione soltanto nelle regioni mancanti, come la baseline attuale.

La durata dei gap è già nota dalla maschera: non serve il duration predictor di SIEDD.
Non serve forced alignment per il primo pilot; la cross-attention può usare l'intera
sequenza fonetica. Un allineamento esplicito verrà considerato solo se l'attenzione
globale non mostra text sensitivity.

## Architettura

### Percorso acustico

Si riusa `WaveUNetInpaintingNetwork`:

- base channels: 16;
- quattro livelli 2×, compressione totale 16×;
- skip connection waveform-locali;
- dilatazioni locali `[1, 3, 9]`;
- contesto bottleneck `[1, 3, 9, 27, 81, 243]`;
- inizializzazione dal checkpoint `wave_unet_pilot_best.pt`.

Il bottleneck acustico ha 256 canali e frequenza 1 kHz. Le skip conservano fase,
intonazione e transizioni locali; il ramo testuale non deve risintetizzare l'intera
waveform.

### Tokenizzazione fonetica

- normalizzazione identica ai manifest;
- conversione offline e deterministica in IPA o ARPAbet;
- vocabolario versionato, con `<pad>`, `<unk>`, `<bos>`, `<eos>` e separatore di parola;
- cache dei fonemi nei manifest derivati, senza modificare gli shard audio;
- embedding appreso da 192 dimensioni;
- positional encoding sinusoidale;
- quattro Transformer encoder block, 6 head, FFN 768, dropout 0,1;
- massimo 192 token, con errore esplicito anziché troncamento silenzioso.

Non si usa XPhoneBERT nel primo pilot: aggiungerebbe un encoder grande e un nuovo
checkpoint senza che il dataset richieda capacità multilingue. Un encoder fonetico
appreso sul task rende l'ablation più pulita e il budget controllabile.

### Ponte semantico a 50 Hz

La cross-attention direttamente sul bottleneck a 1 kHz sarebbe costosa e ridondante.
Il modello crea quindi un percorso semantico separato:

1. il bottleneck acustico viene proiettato 256 → 192;
2. una convoluzione depthwise-separable con stride 20 lo porta da 1 kHz a 50 Hz;
3. si aggiungono maschera osservata aggregata e posizione temporale;
4. quattro blocchi bidirezionali eseguono self-attention temporale e cross-attention
   verso i fonemi;
5. l'uscita viene interpolata al rate del bottleneck e proiettata 192 → 256;
6. un gate inizializzato vicino a zero applica un residuo FiLM al bottleneck acustico.

La forma proposta è:

`z_fused = z_audio + sigmoid(g) * (gamma(text, context) * norm(z_audio) + beta(text, context))`

Il gate vicino a zero permette di partire dal comportamento della Wave-U-Net già
addestrata, evitando di distruggerne immediatamente la ricostruzione acustica.

### Dimensione prevista

- Wave-U-Net esistente: 1,85 M parametri;
- encoder fonetico: circa 2,0–2,5 M;
- percorso semantico e cross-attention: circa 4–6 M;
- totale previsto: 8–11 M parametri;
- encoder fonetico e fusione sono addestrabili; nessun backbone esterno congelato.

Il limite preregistrato sarà 12 M parametri. Il conteggio reale sostituirà la stima nel
gate di fattibilità.

## Training

### Curriculum

1. caricare la migliore Wave-U-Net audio-only;
2. epoca di warm-up con percorso acustico congelato e soli moduli testuali addestrabili;
3. sbloccare tutto con learning rate differenziati:
   - Wave-U-Net: `2e-5`;
   - ramo fonetico/fusione: `1e-4`;
4. text dropout con probabilità 0,25, usando un embedding `<null>`;
5. campionamento bilanciato per severity o peso doppio per severe;
6. AMP, gradient clipping 1,0 e gradient accumulation se necessario.

Il text dropout produce nello stesso modello una modalità condizionata e una null-text,
utile per un confronto controllato senza duplicare l'architettura.

### Loss

Si mantengono le loss waveform/STFT validate:

- missing-region waveform L1;
- waveform L1 globale;
- multi-resolution log-magnitude L1;
- spectral convergence;
- complex STFT L1.

La selezione del checkpoint non userà soltanto missing-L1. Verrà impiegato uno score
validation preregistrato che richiede simultaneamente:

- nessuna regressione materiale di missing-L1;
- miglioramento intelligibilità ASR su medium/severe;
- campioni osservati invariati.

Non si introduce una loss ASR differenziabile nel primo pilot: aumenterebbe memoria e
potrebbe ottimizzare artefatti specifici del recognizer. ASR resta una metrica esterna.

## Esperimenti obbligatori

### Fase 06a — overfit e text-use gate

Stesse 24 clip dei gate precedenti, otto per severity.

Controlli:

- almeno 50% di riduzione missing-L1 rispetto a copy-input;
- observed max error ≤ `1e-7`;
- gradiente non nullo verso embedding e cross-attention;
- output diverso nella regione mancante fra testo corretto e `<null>`;
- testo shuffled non deve sistematicamente battere il testo corretto;
- picco VRAM ≤ 14,5 GiB;
- proiezione del pilot ≤ 3 ore.

Questo gate verifica funzionamento e uso del testo, non generalizzazione.

### Fase 06b — pilot speaker-disjoint

Usare esattamente i 2.048 train ID e 600 validation ID di 05b, mantenendo il test
chiuso. Budget massimo iniziale: 12 epoche con early stopping.

Valutare ogni esempio tre volte con gli stessi pesi:

1. fonemi corretti;
2. `<null>`;
3. fonemi shuffled da un altro esempio del batch.

Confronti principali:

- PC-Wave-U-Net correct text vs Wave-U-Net audio-only;
- correct vs null;
- correct vs shuffled.

Il pilot passa solo se:

- correct text migliora missing-L1 o non regredisce oltre l'1% relativo;
- correct text migliora WER/CER su medium+severe rispetto sia a null sia a shuffled;
- il limite inferiore del bootstrap paired 95% per almeno una metrica linguistica è
  positivo;
- SI-SDR non regredisce oltre 0,1 dB;
- observed max error resta ≤ `1e-7`;
- il test non è stato istanziato.

Le metriche per severity sono obbligatorie. Mild misura soprattutto fedeltà acustica;
medium e severe sono il test scientifico dell'informazione testuale.

### Fase 06c — full train condizionale

Si autorizza soltanto se 06b passa. Usare tutte le 30 ore train e 1,5 ore validation,
checkpoint per epoca e resume. Il numero di epoche non viene fissato prima del
benchmark: il run deve rimanere sotto 10 ore, lasciando margine al limite Kaggle di 12.

## Metriche e report

Metriche acustiche:

- missing-L1;
- SI-SDR;
- spectral convergence e complex STFT L1;
- errore massimo sui campioni osservati.

Metriche linguistiche:

- WER e CER dell'intera frase con recognizer congelato;
- delta paired correct/null/shuffled;
- risultati separati mild/medium/severe;
- successivamente, se gli alignment sono affidabili, accuratezza delle parole che
  intersecano i gap.

Nel report SIEDD giustifica la scelta di fonemi, contesto bidirezionale e valutazione
linguistica. Non si deve affermare di aver implementato SIEDD o HiCoDD: PC-Wave-U-Net è
una nostra architettura ibrida waveform, ispirata ai loro risultati.

## Stima risorse

Il pilot Wave-U-Net esistente ha richiesto circa 28 minuti per 12 epoche su 2.048
esempi. La fusione semantica a 50 Hz dovrebbe aumentare il costo di circa 2–3×:

- gate 06a: 20–45 minuti;
- pilot 06b: 1–1,5 ore;
- picco VRAM atteso: 3–7 GiB;
- full 30 h: stima preliminare 6–10 ore, da sostituire con benchmark misurato.

Queste sono proiezioni, non risultati. Il notebook 06a deve misurare throughput e VRAM
e interrompersi se supera i limiti preregistrati.

## Rischi e contromisure

- **Il modello ignora il testo:** text dropout, correct/null/shuffled e gate sui
  gradienti.
- **Il testo rovina mild:** gate residuo inizializzato vicino a zero e learning rate
  minore sul backbone.
- **Manca allineamento fonema-tempo:** prima cross-attention globale; forced alignment
  solo come esperimento successivo e versionato.
- **WER globale è dominato dall'audio osservato:** report per severity e futura metrica
  gap-localizzata.
- **30 ore non bastano per generazione codec:** per questo il primo candidato conserva
  il prior acustico Wave-U-Net e non addestra una diffusion codec da zero.
- **Dipendenza dal recognizer:** WER/CER affiancati da metriche acustiche e ascolto.

## Cosa non fare

- non aprire il test durante 06a/06b;
- non addestrare una mini-SIEDD e PC-Wave-U-Net contemporaneamente;
- non usare il clean per ricavare fonemi, alignment o embedding acustici;
- non dichiarare beneficio testuale senza il confronto shuffled;
- non avviare il full training prima del pilot speaker-disjoint.
