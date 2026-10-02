# Mac, VS Code and Kaggle workflow

## Source of truth

The canonical project lives in `/Users/francescofratello/Projects/ProjectDL` and is opened as a
folder in VS Code. Edit reusable logic under `src/`, parameters under `configs/`, and tests under
`tests/`. A notebook must not contain a second independent implementation of a model or trainer.

## What remains on the Mac

The repository contains source code, manifests and small configuration files. The following are
ignored by version control: `data/audio/`, `data/features/`, `data/cache/`, `checkpoints/`, `runs/`
and `outputs/`. No 2.2 GiB audio dataset is needed for editing or unit tests.

Download only compact experiment evidence when useful:

- the selected `*_best.pt` checkpoint;
- `summary.json` and training history;
- a small set of qualitative audio examples and plots.

Checkpoint size must be inspected on Kaggle before downloading. It belongs under `checkpoints/`
locally and must not be committed.

## What remains on Kaggle

Kaggle stores the phase-2 audio dataset and runs GPU experiments. Each launcher should:

1. locate the attached phase-2 dataset and code package;
2. import the implementation from `speech_restore`;
3. load a committed JSON configuration;
4. call the reusable trainer/evaluator;
5. display only diagnostics, plots and audio comparisons.

Internet remains disabled unless an experiment explicitly requires a documented dependency.
Use a committed Kaggle version to preserve large outputs and make long jobs reproducible.

## Experiment lifecycle

1. Implement and test on the Mac without the full dataset.
2. Package `src/speech_restore` as `artifacts/projectdl_training_code.zip`.
3. Upload the package as a private Kaggle dataset version.
4. Run the thin Kaggle launcher with the frozen configuration.
5. Commit the output and record metrics/checkpoint provenance in `HANDOFF.md`.
6. Download only the best checkpoint and small evidence needed for later analysis.

Il gate 04c frozen-HuBERT ha dimostrato fattibilità tecnica, ma il pilot 05c
speaker-disjoint è fallito con −0,443% di miglioramento missing-L1 e regressione
SI-SDR. Non promuovere questa configurazione a full training. Il pilot 05 compresso e
05c restano risultati negativi; il gate 04b e il pilot 05b della Wave-U-Net sono i
risultati positivi di riferimento. Il test resta chiuso.

L'audit in `docs/HUBERT_CHECKPOINT_AUDIT.md` distingue 05c dal sistema ufficiale
preaddestrato. Il prossimo e unico run HuBERT consentito è un gate zero-shot su 24 clip
di validation: nessun training, checkpoint ufficiali verificati, encoder e speaker
embedding alimentati esclusivamente dall'audio degradato, campioni osservati ricomposti
esattamente. Il notebook pronto è `notebooks/kaggle_04d_official_hubert_zero_shot.ipynb`;
eseguirlo prima di qualsiasi fine-tuning e conservare `summary.json`, la tabella paired
e gli esempi audio. Il test non deve essere istanziato.
