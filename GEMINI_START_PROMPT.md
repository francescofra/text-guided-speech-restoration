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

Il protocollo dati è congelato e il gate waveform audio-only su 24 clip è superato. Il
primo pilot audio-only della fase 05 ha mostrato che la baseline compressa 320× non
generalizza in modo robusto oltre copy-input. È pronta una Wave-U-Net 16×, che deve
prima superare il gate 04b. Il test non deve essere aperto.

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
