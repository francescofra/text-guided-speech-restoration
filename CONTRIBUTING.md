# Contributing to ProjectDL

## Source of truth

The private Git repository is the source for code, configs, tests, documentation and
Kaggle notebooks. Kaggle is the source for clean audio shards, notebook outputs,
checkpoints and GPU runs. Never commit audio, checkpoints, caches or training outputs.

Read `README.md`, `MODEL.md`, `RESEARCH_PIPELINE.md`, and `artifacts/PROVENANCE.md` before starting work.

## Branch workflow

1. Synchronize `main` before starting.
2. Create one focused branch:
   - `feature/<short-name>` for implementation;
   - `experiment/<short-name>` for configs/notebooks;
   - `fix/<short-name>` for corrections;
   - `docs/<short-name>` for documentation only.
3. Do not have two people edit the same files without agreeing ownership first.
4. Open a pull request; the other collaborator reviews it before merge.
5. Delete the branch after merge.

Do not commit directly to `main` once the remote repository is shared.

## Required checks

Before requesting review:

```bash
python -m pytest -q
python -m ruff check src tests scripts
```

For notebooks also verify:

- valid notebook JSON and Python syntax;
- no unintended embedded outputs;
- exact Kaggle inputs and code-package version documented;
- seed, config, budget, gates and output directory declared;
- no test-set access during model or hyperparameter selection.

## Pull-request scope

Every pull request must state:

- scientific or engineering objective;
- files changed;
- assumptions and trade-offs;
- tests executed and results;
- Kaggle CPU/GPU time expected or consumed;
- artifacts produced and where they live;
- whether results change a frozen decision or protocol.

Code and experiment results should be separate commits when practical. Never report a
gate as passed without reproducible output.

## AI-assisted contributions

Both Codex and Gemini may assist, but generated changes receive the same human review as
handwritten changes. Each assistant must inspect current files, preserve unrelated work,
avoid inventing results and keep reusable logic outside notebooks.

When documenting major engineering or experimental updates, record decisions, evidence, and artifact provenance in `RESEARCH_PIPELINE.md` and `artifacts/PROVENANCE.md`.

