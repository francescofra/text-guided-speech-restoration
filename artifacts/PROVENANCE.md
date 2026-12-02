# Artifact Provenance: Frozen Experimental Snapshot vs. Post-Audit Hardening

This file documents the exact separation between the code snapshot executed in the published Kaggle experiments (`kaggle_07`–`kaggle_10`, Appendix Table 4 of `report/main.pdf`) and subsequent defensive post-audit hardening in `src/`.

## 1. Frozen Experimental Code Snapshot (Unmodified)
- **Archive:** `artifacts/projectdl_training_code.zip`
- **SHA-256:** `b6c5471a604f0d0736ece7735dc31353b0c8a8bf630695fe846c2cfd573c3b18`
- **Executed runs:**
  - `notebooks/kaggle_07_gsr_mini_flowse_ablation.ipynb` (preliminary noisy GSR stress-test, 600 val clips)
  - `notebooks/kaggle_08_inpainting_16k_hifigan_ablation.ipynb` (Method A training on 8,192 clips × 12 epochs, validation on 400 clips)
  - `notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb` (Method B F5-TTS Pure vs. Hybrid on 400 val clips)
  - `notebooks/kaggle_10_final_test_freeze.ipynb` (single-pass frozen `test.clean` evaluation, 400 clips × 3 regimes = 1,200 observations/mode, seed `20260829`)

## 2. Post-Audit Defensive Hardening (Not Retroactively Applied to Table 4)
To preserve the single-pass held-out `test.clean` freeze, Table 4 metrics were **not** re-computed after post-audit codebase hardening. The following fixes apply to `src/` for future runs and reproducibility:
- **`M03`** (`src/speech_restore/models/pretrained_restoration.py`): Nyquist bin scaling fix in `bandlimited_resample_waveform` (verified against `scipy.signal.resample` across 1,056 length pairs, max error `7.15e-7`).
- **`D04` / `N02` / `N07` / `N08`** (`src/speech_restore/data/gsr_degradation.py`): Disjoint burst allocator in `apply_time_masking` enforcing both target missing-ratio budgets and burst duration bounds (0/450 violations on 1s/2s/4s × 3 regimes × 50 seeds), explicit edge-input validation (empty/non-mono audio, zero-ratio), and exact half-open sample spans (`block_spans_samples`). Historical frozen runs used the original masking generator identically across all compared models, which could overshoot nominal upper ratios on short clips (e.g., up to 41.3% missing in extreme listening samples).
- **`D01`** (`src/speech_restore/data/gsr_degradation.py`): Unique manifest ID / `(shard, member)` checks and fail-fast missing-payload detection in RAM preload.
- **`E01`** (`src/speech_restore/training/gsr_eval.py`): Stripping `targets` (`clean_waveform`) and replacing `model_inputs["text"]` with `conditioning_texts` before calling `predict_fn`.
- **`E04` / `N01` / `N06` / `N09`** (`src/speech_restore/training/text_metrics.py`): Centralized strict integer count validation shared across `aggregate_error_rates` and `paired_bootstrap_error_reduction`, rejecting duplicate IDs, mismatched/non-positive denominators, fractional floats, booleans, negative error counts, and non-finite values.
- **`M04` / `M07`** (`src/speech_restore/models/mini_flowse.py`): Strict validation of ODE solver enum, positive step count, non-negative CFG scale, and monotonic time schedule.
- **`R02`** (`.github/workflows/ci.yml` + `tests/test_audit_hardening.py`): Automated CI (`ruff`, `compileall`, JSON config parsing, notebook AST parsing, `pytest`).
- **Post-review hardening round 2 (`src/` & `notebooks/`):**
  - Multi-regime uniqueness keying `(id, regime/severity)` in `aggregate_error_rates` (`text_metrics.py`) fixing the post-freeze multi-regime pooling crash in `gsr_runner.py`.
  - Moved `WhisperTranscriber` repetition guard (`max_new_tokens`, `no_repeat_ngram_size`) into `gsr_eval.py`, recorded `decoding_kwargs` in export metadata, and added `pesq_valid_count`, `stoi_valid_count`, and `utmos_valid_count` to evaluation summaries.
  - Moved `ssl_layer_weights` softmax/sum outside `torch.no_grad()` in `MiniFlowSE._extract_ssl_features` (frozen Kaggle runs used a fixed uniform 13-layer average), zeroed the waveform prior to Mel extraction on extra training masks to eliminate STFT edge leakage, and disabled AMP autocast inside Log-Mel extraction (`mini_flowse.py`).
  - Fixed whitespace-before-strip `<wb>` handling and added `backend_version` in `EnglishPhonemizer` (`g2p.py`), persisted `stale_epochs` and `phonemizer_backend` in checkpoints, asserted backend parity on evaluation (`gsr_runner.py`), and raised loudly on missing explicit `--resume` or incompatible auto-resume checkpoints (`gsr_trainer.py`).
  - Zeroed padded Mel frames at the end of `MiniFlowSE.sample_mel` and validated `prediction_type` (`mini_flowse.py`).
  - Protected the frozen archive by changing `scripts/package_code.py` default output to `projectdl_training_code_latest.zip`, removed token-in-URL clone fallbacks from `kaggle_07`/`08`, added `speechbrain` to `pyproject.toml`, and hardened `.gitignore`.

Any future re-evaluation using the post-audit codebase should be run on validation or a newly declared holdout rather than replacing the frozen Table 4 numbers retroactively.
