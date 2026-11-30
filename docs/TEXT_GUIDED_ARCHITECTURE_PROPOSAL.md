# Historical Architecture Proposal: Phoneme-Conditioned Wave-U-Net (PC-Wave-U-Net)

Updated: October 2, 2026 (Phase 06 Exploratory Proposal — later superseded by native 16 kHz `Mini-FlowSE` in Phase 08 after Pilot `06b` demonstrated global-attention text collapse).

## Design Decision

The first text-guided architecture explored was a **Phoneme-Conditioned Wave-U-Net (PC-Wave-U-Net)**, retaining the validated 16× audio-only `Wave-U-Net` waveform backbone and skip connections while adding a compact phonetic encoder and a 50 Hz bidirectional cross-attention bridge at the bottleneck.

Training a scaled-down SIEDD/HiCoDD codec diffusion model from scratch was ruled out under single-GPU budget constraints (upstream SIEDD uses a 24-block 1024-d DiT, four EnCodec codebooks, 512 sampling steps per codebook, and 550,000 updates on GigaSpeech XL across two RTX A6000 GPUs). PC-Wave-U-Net instead adapted the key design principles:

- phoneme-level textual conditioning;
- bidirectional acoustic context;
- explicit fusion between linguistic tokens and masked regions;
- text dropout and `correct` / `null` / `shuffled` evaluation to test causal text usage;
- focus on `medium` and `severe` gaps where acoustic context alone is insufficient.

## Inputs, Outputs, and Architecture

- **Inputs:** degraded 16 kHz mono waveform, `time_observed` mask, `valid_samples` padding mask, and phoneme sequence. Clean audio remains strictly target-only; observed samples are hard-composed bit-exactly.
- **Acoustic Backbone:** `WaveUNetInpaintingNetwork` (`base_channels=16`, four 2× downsampling stages = 16× compression, local skip connections, dilated bottleneck `[1, 3, 9, 27, 81, 243]` at 1 kHz / 256 channels, initialized from `wave_unet_pilot_best.pt`).
- **Phonetic Encoder:** deterministic offline phonemization, versioned vocabulary (`<pad>`, `<unk>`, `<bos>`, `<eos>`, `<wb>`), 192-d learned embeddings, sinusoidal positional encoding, 4 Transformer encoder blocks (6 heads, FFN 768, dropout 0.1).
- **50 Hz Semantic Bridge:** projects bottleneck `256 → 192`, downsamples `1 kHz → 50 Hz` (depthwise-separable conv, stride 20), runs 4 bidirectional self-attention + phoneme cross-attention blocks, upsamples back to 1 kHz, and applies a zero-initialized residual FiLM gate:

```text
z_fused = z_audio + sigmoid(g) * (gamma(text, context) * norm(z_audio) + beta(text, context))
```

## Training & Preregistered Gates (`06a` / `06b`)

- **Curriculum:** warm-up epoch with frozen acoustic backbone, then joint fine-tuning with differential learning rates (`2e-5` Wave-U-Net, `1e-4` text/fusion branch), `0.25` text dropout (`<null>` token), and validated waveform/STFT losses (missing-L1, global L1, multi-resolution log-magnitude L1, spectral convergence, complex STFT L1).
- **Gate `06a` (24-clip overfit & text-use):** ≥50% missing-L1 reduction vs. copy-input, `observed_max_error <= 1e-7`, non-zero text/cross-attention gradients, peak VRAM ≤ 14.5 GiB.
- **Gate `06b` (2,048 train / 600 val speaker-disjoint pilot):** evaluated under `correct`, `null`, and `shuffled` transcripts with frozen ASR WER/CER on `medium + severe` and paired Bootstrap 95% CIs.

## Outcome & Pivot to Method A (`Mini-FlowSE`)

As recorded in [`HANDOFF.md`](../HANDOFF.md) and [`RESEARCH_PIPELINE.md`](../RESEARCH_PIPELINE.md), Pilot `06b` passed acoustic L1 gates (`-2.37%`) but failed linguistic ASR gates (`correct`, `null`, and `shuffled` WER were statistically indistinguishable), revealing both an oversized v1 tokenizer and the tendency of global cross-attention to ignore text without explicit anti-collapse objectives. This directly motivated **Method A (`Mini-FlowSE 16 kHz`)** in Phase 08 (OT-CFM + leak-free WavLM masking + 4× gap weighting + Auxiliary CTC Phoneme Alignment Loss + CFG), which decisively resolved modality collapse.
