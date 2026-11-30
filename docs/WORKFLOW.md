# Local Development and Kaggle Workflow

## Source of Truth

Edit reusable logic under `src/`, experiment configurations under `configs/`, and unit tests under `tests/`. Notebooks must act strictly as thin launchers importing `speech_restore` rather than duplicating model or trainer implementations.

## What Stays Local (Tracked in Git)

The repository tracks source code, compact manifests, JSON configurations, documentation, tests, and the LaTeX report. Heavy artifacts (`data/audio/`, `data/features/`, `data/cache/`, `checkpoints/`, `runs/`, `outputs/`) are ignored by Git. The 2.2 GiB audio corpus is never required for local editing or unit tests.

Download only compact experiment evidence from Kaggle when needed:

- selected `*_best.pt` checkpoints;
- `summary.json`, evaluation tables, and training histories;
- compact qualitative listening samples and plots.

Checkpoints belong under local `checkpoints/` and must not be committed.

## What Runs on Kaggle

Kaggle stores the materialized LibriTTS-R audio shards and executes GPU experiments. Each launcher notebook should:

1. locate the attached audio dataset and code archive;
2. import the implementation from `speech_restore`;
3. load a committed JSON configuration;
4. call the reusable trainer/evaluator;
5. display concise diagnostics, metrics, and audio comparisons.

Use committed Kaggle versions to preserve outputs and ensure reproducibility.

## Experiment Lifecycle

1. Implement and verify locally on CPU (`pytest -q`, `ruff check src tests scripts`).
2. Package `src/speech_restore` and `configs/` via `scripts/package_code.py`.
3. Upload the archive as a Kaggle dataset version.
4. Execute the Kaggle launcher with the frozen configuration.
5. Record metrics and checkpoint provenance in `HANDOFF.md` and `artifacts/PROVENANCE.md`.
6. Keep the held-out `test.clean` split frozen until the single final evaluation pass (`kaggle_10_final_test_freeze.ipynb`).

## Historical Exploratory Gate Notes (Phases 04–05)

- The `04c` frozen-HuBERT overfit gate demonstrated technical feasibility, but the `05c` speaker-disjoint pilot failed (`-0.443%` missing-L1 improvement and SI-SDR regression). It was not promoted to full training.
- The compressed `05` autoencoder pilot and `05c` remain negative exploratory results; the `04b` gate and `05b` Wave-U-Net pilot established the positive audio-only reference baseline.
- `docs/HUBERT_CHECKPOINT_AUDIT.md` distinguishes `05c` from the official pretrained HuBERT inpainting checkpoint, evaluated zero-shot in `notebooks/kaggle_04d_official_hubert_zero_shot.ipynb` on 24 validation clips before pivoting to the native 16 kHz Flow Matching (`Mini-FlowSE`) and `F5-TTS Hybrid` architecture comparison.
