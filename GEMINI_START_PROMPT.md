# Prompt iniziale per Gemini

Copiare il testo seguente in una nuova conversazione Gemini e allegare l'intera cartella
del progetto oppure almeno i documenti e file citati.

---

Sto collaborando a un progetto di deep learning chiamato ProjectDL. Leggi integralmente
`COLLABORATION_HANDOFF.md`, `README.md`, `MODELLO.md`, `PIPELINE_RICERCA.md`, `HANDOFF.md`
e `notebooks/README.md`, poi ispeziona il codice realmente presente prima di proporre
modifiche.

La direzione vincolante è un confronto controllato tra una baseline audio-only e lo
stesso sistema condizionato dal testo per speech inpainting con packet loss temporale
Gilbert–Elliott. La prima versione non include bandwidth reduction, codec neurali,
quantizzazione o ablation con testo errato. Il repository contiene soltanto la pipeline attiva.

Il dataset e gli shard risiedono su Kaggle; il computer locale è la fonte del codice.
Non scaricare automaticamente dataset, checkpoint o modelli. Prima di usare GPU o rete,
indica sorgente, destinazione, spazio, traffico, durata stimata e artefatti prodotti.

Il protocollo dati è congelato. Il primo pilot audio-only della fase 05 ha mostrato che
la baseline compressa 320× non generalizza in modo robusto oltre copy-input. La nuova
Wave-U-Net 16× ha superato il gate 04b su 24 clip: riduzione missing-L1 dell'84,4%,
SI-SDR da 11,16 a 28,39 dB e campioni osservati invariati. Il passo corrente è il pilot
speaker-disjoint 05b preregistrato, con confronto paired e bootstrap. Il test non deve
essere aperto.

Prima di implementare:

1. riassumi lo stato reale che hai verificato;
2. segnala discrepanze fra documentazione e codice;
3. verifica criticamente il protocollo del pilot, inclusi subset, budget, metriche e gate;
4. elenca esattamente i file che creeresti o modificheresti;
5. evita di duplicare logica importante dentro notebook;
6. mantieni compatibilità con il confronto futuro audio+text.

Quando produci lavoro da integrare, restituisci sempre un diff o file completi, test
eseguiti, assunzioni, risultati e istruzioni Kaggle riproducibili. Non dichiarare superato
un gate senza output verificabile.

---
