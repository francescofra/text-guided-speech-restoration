# Official HuBERT–HiFi-GAN Checkpoint Audit

Updated: October 2, 2026 (Historical Exploratory Audit — Phase 04d).

## Summary

The official pretrained checkpoints make a rigorous zero-shot evaluation feasible within Kaggle resource limits. They do not yet justify fine-tuning: Fairseq runtime compatibility, cross-dataset transfer quality, and strict absence of clean-audio leakage must be verified first using degraded audio only.

The earlier `05c` configuration did not replicate the published system. It used continuous HuBERT features without a discrete codebook or speaker embedding, a compact decoder trained directly on missing samples, and no discriminator. In contrast, the official VCTK checkpoint uses 500 discrete HuBERT units, 128-d content embeddings, 128-d speaker d-vectors, and a ~55 MB pretrained HiFi-GAN generator.

## Minimum Inference Assets

Repository: [jacquelm/speech-inpainting](https://huggingface.co/jacquelm/speech-inpainting), revision `23c18158358f9408642ec8de4018c1f394ad3843`. Original code: [speech-inpainting](https://gricad-gitlab.univ-grenoble-alpes.fr/huebert/speech-inpainting).

| File | Bytes | LFS SHA-256 | Role |
| :--- | ---: | :--- | :--- |
| `I_da/hubert_large.pt` | 3,799,512,571 | `c345287731fb3225a5cd0018fa5be4d8e87dd822a23e5410ef86db8544fcdcc3` | Exact Fairseq encoder required by the codebook |
| `I_da/hubert_large_km500.bin` | 8,932,935 | `492ca017b52b0764a92cd2a3e7382c58f015ea9cfb0ae214c1c15e02abd4c5ea` | 500-cluster VCTK k-means quantizer |
| `I_da/vctk_hubert_large_500/g_00400000` | 55,279,980 | `c8ea2e3fa62fabb8ac21dbcccc63c5850541fbaa421f76f940d4d904cab72799` | Pretrained generator (step 400,000) |
| `I_da/dvector-step250000.pt` | 5,714,361 | `ca2cec7aa1e74d2aad9d141546a712a08984905b28e70fc10c9534862ddebeaa` | Speaker d-vector encoder |
| `I_da/wav2mel.pt` | 55,707 | `b6d5c3fb563fe1ad4479dbd82665f211f8b62d108313aa6cdb384c7cf0b0a536` | Speaker encoder frontend |
| `I_da/vctk_hubert_large_500/config.json` | 1,843 | Standard Git file | Generator configuration |

Total: ~3.87 GB decimal (3.60 GiB). Discriminator weights (`do_00400000`, 959.6 MB), optimizer states, and LJSpeech checkpoints are not required for inference. Weights are licensed CC BY 4.0; GitLab source code is CC BY-NC 4.0 (academic non-commercial use with attribution).

## Project Compatibility & Python 3.12 Runtime Notes

- 16 kHz sample rate and 320-sample unit hop are compatible;
- Multi-speaker English VCTK transfer to LibriTTS-R is plausible but unverified;
- Continuous d-vectors support unseen LibriTTS-R speakers without a closed speaker ID table;
- The VCTK checkpoint sets `f0_stats=false`, requiring no clean/oracle F0;
- The codebook and generator strictly require the exact Fairseq HuBERT Large encoder;
- On Kaggle Python 3.12, Fairseq 0.12.2 and Hydra 1.0.7 fail due to mutable dataclass defaults (`x: Cls = Cls()`) and `dataclasses.MISSING` forwarding in `fairseq/dataclass/initialize.py`. The setup cell applies an audited, AST-based migration to `field(default_factory=...)`, recompiles each patched file, and logs before/after SHA-256 hashes without altering model weights or inference math.

## Clean-Audio Leakage to Remove

The upstream demo script computes HuBERT codes outside the gap and speaker d-vectors from the full clean waveform. Under our strict protocol, clean audio is target-only. Therefore, the zero-shot gate must:

1. extract all discrete units exclusively from the degraded waveform;
2. extract the speaker d-vector exclusively from the degraded waveform / observed regions;
3. never pass clean audio, oracle F0, or clean-derived timings to any encoder;
4. recompose observed samples bit-exactly (`observed_max_error == 0`);
5. evaluate only on `validation` (keeping `test` closed).

## Authorized Zero-Shot Gate (`notebooks/kaggle_04d_official_hubert_zero_shot.ipynb`)

24 severity-balanced validation clips, zero training, pinned LFS SHA-256 verification, degraded-only signature check, and paired comparison against `copy-input` and `Wave-U-Net 05b`. Fine-tuning (estimated ~20–50k updates on T4 vs. 400k upstream steps) was contingent on passing this zero-shot gate; the project subsequently pivoted to native 16 kHz Flow Matching (`Mini-FlowSE`) and `F5-TTS Hybrid`.
