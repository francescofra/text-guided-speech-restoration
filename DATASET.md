# Dataset: LibriTTS-R 16 kHz (Speaker-Disjoint)

## Source and License

- **Source:** `mythicinfinity/libritts_r` on Hugging Face (`clean`, CC BY 4.0 license), derived from LibriTTS-R (Koizumi et al., Interspeech 2023).
- **Selection:** Deterministic round-robin speaker selection (`seed = 20260829`), filtered to `1–4 s` clip durations, resampled to **16 kHz mono FLAC**, and packaged into 6 TAR shards with checksums ([`notebooks/notebook_01_audit_selection.ipynb`](notebooks/notebook_01_audit_selection.ipynb) and [`notebooks/notebook_02_materialize_audio.ipynb`](notebooks/notebook_02_materialize_audio.ipynb)).

---

## Official Audit of Materialized Splits

Programmatically verified on `manifests/{train,validation,test}.jsonl` in [`notebooks/kaggle_10_final_test_freeze.ipynb`](notebooks/kaggle_10_final_test_freeze.ipynb):

| Project Split | LibriTTS-R Source Split | Clips | % Clips | Hours | % Hours | Unique Speakers | Mean Duration |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `train.clean.100` + `train.clean.360` | `44,472` | `92.58%` | `30.0` | `92.59%` | `1,127` | `2.43 s` |
| `validation` | `dev.clean` | `1,765` | `3.67%` | `1.2` | `3.70%` | `40` | `2.45 s` |
| `test` | `test.clean` | `1,801` | `3.75%` | `1.2` | `3.70%` | `38` | `2.40 s` |
| **Total** | **3 disjoint splits** | **`48,038`** | **`100%`** | **`32.4`** | **`100%`** | **`1,205`** | **`2.43 s`** |

- **Speaker-Disjoint Guarantee:** `train ∩ validation = 0`, `train ∩ test = 0`, `validation ∩ test = 0` (**zero speaker leakage**).
- **Frozen Manifest SHA-256 Hashes:**
  - `train`: `2e9130bd719f0300fbf89c9616b385c1843208218015ccbf9dd648d411a014e0`
  - `validation`: `573f72a88268aec016a8d88f7b773eccfe493acaa6b09baf42c7c8febdcf99fc`
  - `test`: `f872ee28add37dc29eaa6d5ab21c6d3f779f24b9a9f1e489b87aeb3cad88233d`

---

## Active Experimental Subset and Degradation Protocol (Phases 08–10)

To enable reproducible training, full ablations, and multi-regime evaluation within a Kaggle T4 GPU budget (`seed = 20260829`):

- **Training (Method A):** `8,192` deterministic clips (`~5.5 h`, `91.1%` of active clips) from `train`, loaded via a compact `int16` RAM cache (`cache_in_memory=True`) with on-the-fly epoch-varying degradation.
- **Validation (ablations, CFG sweep, `Pure` vs. `Hybrid` selection):** `400` deterministic clips (`4.4%`) from `validation`, evaluated across all 3 regimes (`1,200` observations/mode).
- **Held-Out Test Freeze (`kaggle_10`):** `400` deterministic clips (`4.4%`) from `test`, opened **once** with frozen models across all 3 regimes (`1,200` observations/mode).

### Clean Multi-Burst Erasure Grid (`configs/inpainting/degradation_grid.json`)

| Regime | Nominal Missing Ratio | Burst Duration | Use Case |
| :--- | :---: | :---: | :--- |
| `mild` | `5–8%` | `40–80 ms` | Light loss (partial syllables) |
| `medium` | `12–16%` | `80–160 ms` | Moderate loss (full syllables) |
| `extreme` | `22–32%` | `150–300 ms` | Severe multi-burst loss (full words) |

*(In preliminary Phase 07, `configs/gsr/degradation_grid.json` also ran a composite noisy stress-test combining additive noise, reverb, clipping, and packet loss on 4,096 train / 600 val clips.)*

---

## Local Commands and Smoke Test

```bash
python -m pip install -e '.[dev,training]'
python scripts/prepare_libritts_r.py --max-source-examples 100 \
  --output-dir data/manifests/libritts_r_smoke
python -m pytest -q
```

## Operational Notes

- Degradations are never materialized to disk: they are generated deterministically on the fly from fixed seeds and versioned JSON configs.
- `text_normalized` is used for conditioning and evaluation; `text_original` is retained in manifests for auditability.
- Audio TAR shards and checkpoints live on Kaggle and are excluded from Git via `.gitignore`.
