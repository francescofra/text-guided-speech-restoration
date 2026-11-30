# Collaboration Handoff (Two-Person Project Workflow)

> **Historical Note:** This document was written during early development (October 2026) to coordinate two-person collaboration across Phases 01–05b. For the final completed state of the project (Phases 07–10, held-out `test.clean` freeze, 83 unit tests, CI, and LaTeX report), see [`README.md`](README.md), [`HANDOFF.md`](HANDOFF.md), and [`docs/REPORT_DATA_AND_METRICS.md`](docs/REPORT_DATA_AND_METRICS.md).

---

## 1. Core Scientific Objective

Compare audio-only and text-conditioned systems on offline **text-guided speech restoration**:

```text
audio-only: degraded audio + temporal mask -> restored audio
audio+text: degraded audio + temporal mask + transcript -> restored audio
```

Primary research question: does a transcript enable reconstructing missing speech segments better than acoustic context alone while preserving observed audio bit-exactly?

## 2. Operational Sources

- Reusable implementation lives under `src/speech_restore/`, configs under `configs/`, and tests under `tests/`. Do not hardcode machine-specific absolute paths.
- Kaggle hosts the materialized audio dataset, TAR shards, GPUs, and large checkpoints.
- Notebooks act as thin launchers/audits importing `speech_restore`.
- Waveforms, TAR archives, checkpoints, caches, environments, and raw training outputs are excluded from Git.
- Shared repository: `https://github.com/giuxeppe/text-guided-speech-restoration`. Develop on feature branches and integrate into `main` via pull requests.

## 3. Dataset and Materialized Splits

Speaker-disjoint subset of LibriTTS-R, mono 16 kHz, 1–4 s clips:

| Split | Clips | Hours | Speakers |
| :--- | ---: | ---: | ---: |
| `train` | 44,472 | 30.000378 | 1,127 |
| `validation` | 1,765 | 1.200033 | 40 |
| `test` | 1,801 | 1.200044 | 38 |

Frozen manifest SHA-256 hashes:

```text
train       2e9130bd719f0300fbf89c9616b385c1843208218015ccbf9dd648d411a014e0
validation  573f72a88268aec016a8d88f7b773eccfe493acaa6b09baf42c7c8febdcf99fc
test        f872ee28add37dc29eaa6d5ab21c6d3f779f24b9a9f1e489b87aeb3cad88233d
```

Notebooks `01` and `02` freeze the clean TAR shards (~2.185 GiB) and should not be re-run unnecessarily; degradations are applied deterministically on the fly.

## 4. Baseline Gilbert–Elliott Degradation Protocol (Phases 03–06)

- Gilbert–Elliott-only, 20 ms packets, global seed `20260829`;
- `mild`: nominal 5% loss, mean burst 3 packets (~59 ms realized);
- `medium`: nominal 10% loss, mean burst 5 packets (~99–103 ms realized);
- `severe`: nominal 20% loss, mean burst 8 packets (~157–159 ms realized);
- At least one dropped packet per example via deterministic resampling of empty cases;
- Deterministic per `(ID, epoch, seed)` in training; frozen at `epoch = 0` in validation/test;
- Severity and generator parameters are analysis-only metadata, never model inputs.

## 5. Data Contract

Model inputs:
- `degraded_waveform [B, T]`
- `time_observed [B, T]` (boolean)
- `valid_samples [B, T]` (boolean distinguishing valid audio from padding)
- `text: list[str]` (multimodal models only)
- `lengths [B]`

Target: `clean_waveform [B, T]`.

Mandatory observed-sample preservation:

```text
restored = where(time_observed, degraded_waveform, prediction)
```

Padding is zeroed and excluded from losses.

## 6. Early Audio-Only Gates (Phases 04–05b)

- Initial 320× compressed autoencoder (`kaggle_04`): passed 24-clip overfit gate (`missing-L1`: `0.087849 → 0.004636`, `-94.7%`, `SI-SDR 11.16 → 37.73 dB`), but failed speaker-disjoint pilot `05` (`+0.25%` missing-L1).
- Low-compression 16× `Wave-U-Net` (`1.85M` params, `kaggle_04b` / `kaggle_05b`): passed overfit gate (`-84.4%` missing-L1, `SI-SDR 28.39 dB`) and speaker-disjoint pilot `05b` (`+12.25%` missing-L1, 95% CI `[10.93%, 13.62%]`), becoming the official audio-only baseline.

## 7. Collaboration Rules

1. Sync `main` and read `README.md`, `MODEL.md`, `RESEARCH_PIPELINE.md`, `HANDOFF.md`, and `artifacts/PROVENANCE.md` before starting work.
2. One contributor per branch; avoid conflicting edits to the same files.
3. Every change must document objective, modified files, test results, compute cost, and produced artifacts.
4. Do not simultaneously change dataset protocol and model architecture in a single experiment.
5. Never use the held-out `test` split for architecture or hyperparameter selection.
6. Record code version, attached inputs, seed, config, metrics, and checksums in every saved Kaggle notebook.
7. Run the local test suite (`pytest -q`) and linter (`ruff check src tests scripts`) before every pull request.

## 8. Two-Person Division of Work

Both contributors shared design, evaluation, and writing equally:
- **Contributor A:** speaker-disjoint dataset pipeline, Wave-U-Net baseline, Method B hybrid anti-leakage wrapper, and qualitative listening analysis.
- **Contributor B:** HiFi-GAN 16 kHz vocoder diagnostics, Method A `Mini-FlowSE` architecture and anti-collapse/CTC/CFG training, and unified evaluation/bootstrap freeze.
