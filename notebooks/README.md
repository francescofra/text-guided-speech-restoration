# Kaggle notebooks

## 01 — Audit and selection

`kaggle_01_audit_selection.ipynb` audits the Kaggle mirror of LibriTTS-R and creates deterministic, speaker-disjoint manifests. It does not copy or resample audio.

### Run on Kaggle

1. Create a new Kaggle Notebook.
2. Upload/import `kaggle_01_audit_selection.ipynb`.
3. Use **Add Input** and attach `justsahil/libritts-r`.
4. Use a CPU session; GPU is unnecessary.
5. Keep Internet disabled.
6. Run all cells.
7. Review `/kaggle/working/projectdl_selection` before saving a notebook version.

Do not proceed to audio materialization if the audit reports missing transcripts, unknown splits, speaker leakage, unexpected sample rate/channels, or ambiguous licensing.

## 02 — Audio materialization

`kaggle_02_materialize_audio.ipynb` verifies the frozen phase-1 manifests, resamples only the selected utterances to mono 16 kHz FLAC, and packages them into deterministic TAR shards with checksums. Attach both the original LibriTTS-R dataset and the saved output of notebook 01.

## 03 — Gilbert–Elliott-only degradation audit

`kaggle_03_gilbert_elliott_only.ipynb` is the active phase-3 notebook. Attach the saved
output of notebook 02 and the current `projectdl_training_code.zip`. It keeps the clean
shards immutable and generates packet loss on the fly. It:

- verifies all three materialized manifest hashes, counts and speaker separation;
- assigns deterministic validation/test severities and temporal masks;
- streams a real batch from TAR without extraction;
- checks the waveform, mask, padding and metadata contract;
- compares clean, mild, medium and severe audio with waveform/mask plots;
- exports a small protocol, assignments, summary, checksums and example audio;
- performs no training and applies no bandwidth reduction.

`notebook_03_degradation_pipeline.ipynb` is retained as the historical GE + bandwidth
reduction implementation and must not be used for the current MVP.

## 04 — Waveform audio-only overfit gate

`kaggle_04_waveform_audio_only_overfit.ipynb` is the active phase-4 notebook. It
overfits 24 fixed examples, balanced 8/8/8 across the analysis-only severities. The
model receives degraded waveform, temporal observation mask and padding validity,
predicts missing audio, and copies observed samples exactly. The primary gate is a 50%
reduction of missing-region waveform L1 relative to zero-filled copy-input.

Attach the phase-2 output and current `projectdl_training_code.zip`, enable one GPU and
keep Internet disabled. `kaggle_04_audio_only_overfit.ipynb` is the historical STFT
baseline and is not the active MVP path.

## 05 — Full audio-only baseline

`kaggle_05_audio_only_training.ipynb` trains from random initialization on the full 30-hour train split and evaluates the fixed 1.2-hour speaker-disjoint validation split. It supports checkpoint resume, early stopping, mixed precision, and severity-stratified comparison against the untouched degraded input.

`kaggle_05b_audio_only_temporal_pilot.ipynb` is the follow-up three-epoch pilot after the local-convolution baseline failed to beat copy-input. It adds a bidirectional temporal Transformer, positional information, exact copy-input initialization, and checkpoint names isolated under `temporal_v2`.

## 06 — Continuous speech VAE implementation gate

`kaggle_06_continuous_vae_overfit.ipynb` realigns the work with the assigned VAE → post-hoc VQ → autoregressive-code workflow. It overfits 32 clean utterances using a Gaussian sequence posterior, reparameterization, KL warm-up and a decoder with no skip path around the latent.

`kaggle_06b_continuous_vae_staged_overfit.ipynb` corrects the first VAE gate: it crops decoder surplus instead of bilinearly interpolating complex STFT coefficients, initializes a narrow posterior, pretrains reconstruction deterministically for 1,500 steps, then enables stochastic sampling and KL warm-up for 3,500 steps.

`kaggle_06c_continuous_vae_beta_sweep.ipynb` shares one deterministic warm-up across three controlled stochastic branches (`beta=0.001, 0.003, 0.01`) and reports posterior-mean/sample rate–distortion metrics, latent activity and diagnostic prior samples before full VAE training.

`kaggle_06d_continuous_vae_beta_extension.ipynb` reuses the saved 06c deterministic warm-up and extends the controlled sweep only to `beta=0.03, 0.1`, then combines both result tables and freezes the beta decision.

## 07 — Full continuous VAE

`kaggle_07_continuous_vae_full_training.ipynb` trains the phase-safe continuous VAE on the complete 30-hour clean train split with frozen `beta=0.03`, evaluates the 1.2-hour speaker-disjoint validation split, and saves resumable latest/best checkpoints and latent diagnostics.

## 08 — Standard VQ-VAE implementation gate

`kaggle_08_standard_vq_vae_overfit.ipynb` overfits 32 clean utterances with an end-to-end Euclidean VQ-VAE, checks straight-through reconstruction, perplexity, active/dead codes and audio quality before any full VQ-VAE baseline is launched.

`kaggle_08b_ema_vq_vae_overfit.ipynb` keeps the same Euclidean VQ-VAE architecture but replaces gradient-updated embeddings with EMA updates and deterministic dead-code revival after the naive full run exposed codebook collapse.

## 09 — Full standard VQ-VAE

`kaggle_09_standard_vq_vae_full_training.ipynb` trains the end-to-end Euclidean VQ-VAE on the full clean 30-hour split, selects checkpoints on speaker-disjoint validation reconstruction, and tracks SI-SDR, perplexity and global code usage for comparison with the continuous VAE.

`kaggle_09b_ema_vq_vae_full_training.ipynb` repeats the matched full clean experiment with the validated EMA codebook update and dead-code revival, preserving the naive run as an explicit instability baseline.

`kaggle_09c_ema_vq_vae_safe_continuation.ipynb` resumes strictly from 09b's pre-collapse best checkpoint and continues with a conservative dead-code policy (`threshold=0.05`, checked every 1,000 updates). It writes separate checkpoints so the unstable run and its best checkpoint remain untouched.

## 10 — Strong waveform-codec baseline

`kaggle_10a_waveform_autoencoder_overfit.ipynb` starts the replacement baseline with a quantization-free implementation gate. Our own 16 kHz waveform autoencoder uses periodic activations, dilated residual blocks, 320× downsampling (50 latent frames/s), and waveform plus multi-resolution STFT losses. It uses no external model or weights. Quantization is deliberately added only after this backbone passes.

`kaggle_10b_waveform_phase_finetune.ipynb` is the controlled A2 continuation after 10a produced a visually plausible reconstruction but only 10.76 dB SI-SDR. A lag sweep excluded temporal misalignment. A2 resumes the exact 10a checkpoint when attached; if Quick Save did not publish that output, it first reproduces the same 5,000-step Gate-A warm-up internally. It then runs 3,000 additional updates with a phase-sensitive multi-resolution complex-STFT term and increased waveform weight. All outputs are isolated from 10a.

`kaggle_10c_factorized_vq_overfit.ipynb` adds the first discrete bottleneck to the validated 10b backbone. It uses one 1,024-entry Euclidean codebook, learned 128→8→128 factorization and unit-normalized lookup. At 50 latent frames/s the nominal rate is 500 bit/s. The 32-example gate measures the SI-SDR gap from the continuous backbone and global—not merely per-batch—perplexity, active codes and maximum code ownership before any full training.

`kaggle_10d_factorized_vq_dimension_sweep.ipynb` follows the non-collapsed but under-capacity 8D result (12.37 dB SI-SDR, perplexity 444). It independently trains 16D and 32D normalized lookup branches from the exact same 10b checkpoint, with the codebook size, frame rate and 500 bit/s rate unchanged. The frozen selection rule chooses the smallest dimension passing all quality and code-usage gates.

`kaggle_10e_factorized_vq_soft_to_hard.ipynb` addresses the failed hard-start sweep without changing final bitrate or model family. The 32D branch receives 2,000 continuous-projection updates, data-driven codebook reinitialization, a 2,000-step linear transition, and 6,000 fully hard updates. Evaluation and the final checkpoint always use hard nearest-neighbour assignments; intermediate mixing is training curriculum only.

`kaggle_10f_waveform_rvq_overfit.ipynb` establishes the strong codec gate after the single-codebook curriculum improved quality but remained rate-limited. Four ordered residual codebooks provide 500/1,000/1,500/2,000 bit/s prefixes in one model. Training combines the same soft-to-hard curriculum with prefix dropout; evaluation reports a complete rate–distortion curve and global usage statistics for every residual stage. The primary gate is fixed at 2,000 bit/s.

## 11 — Full waveform baseline

`kaggle_11a_waveform_backbone_full_training.ipynb` trains the validated phase-aware continuous waveform backbone from random initialization on all 30 hours of clean training speech. It selects the best checkpoint on the fixed speaker-disjoint validation split, supports exact epoch-level resume, and embeds the best model state in the latest checkpoint so it remains recoverable across Kaggle runs. RVQ is deliberately deferred until this full-data backbone passes its quality gate.

`kaggle_11b_waveform_rvq_full_training.ipynb` is the first thin launcher. It attaches the phase-2 audio, code package v13 and committed 11a output, then invokes `scripts/train_waveform_rvq.py`. The reusable trainer performs one projection epoch, one soft-to-hard transition epoch and up to twelve hard-RVQ epochs with prefix dropout, checkpoint resume and final validation curves at 500/1,000/1,500/2,000 bit/s.
