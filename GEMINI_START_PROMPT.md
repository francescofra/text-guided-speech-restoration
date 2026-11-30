# Onboarding Prompt for Collaborators / Coding Assistants

Copy the prompt below into a new session and attach the repository (or the referenced core documents).

---

I am working on the **Text-Guided Speech Restoration & Inpainting** project (`text-guided-speech-restoration`). Please read `README.md`, `MODEL.md`, `DATASET.md`, `RESEARCH_PIPELINE.md`, `HANDOFF.md`, `artifacts/PROVENANCE.md`, and `notebooks/README.md` in full, then inspect the actual codebase before proposing any changes.

The core research direction is a controlled causal evaluation of text-guided offline temporal speech inpainting at 16 kHz on strictly speaker-disjoint LibriTTS-R splits, comparing an audio-only Wave-U-Net baseline, Method A (`Mini-FlowSE 16 kHz` with frozen WavLM + HiFi-GAN 16 kHz + anti-collapse/CTC/CFG), and Method B (`F5-TTS Hybrid` pretrained reference).

Audio shards and heavy checkpoints live on Kaggle; this Git repository is the source of truth for code, configs, tests, documentation, and the LaTeX report. Do not automatically download large datasets or checkpoints. Keep reusable logic under `src/speech_restore/`, configurations under `configs/`, and tests under `tests/` (notebooks are thin launchers).

The held-out `test.clean` split (`kaggle_10_final_test_freeze.ipynb`) is **frozen** after the single final evaluation pass. Do not select hyperparameters on `test.clean` or retroactively overwrite Table 1 results without a newly declared holdout.

Before making changes:
1. Verify actual repository state (`pytest -q`, `ruff check src tests scripts`).
2. Flag any discrepancy between documentation and code.
3. List exact files to create or modify.
4. Keep reusable logic in `src/` rather than duplicating code inside notebooks.

Always report exact diffs, test outputs, assumptions, and provenance impact.
