# Dataset: LibriTTS-R 16 kHz (Speaker-Disjoint)

## Sorgente e Licenza

- **Sorgente:** `mythicinfinity/libritts_r` su Hugging Face (`clean`, licenza CC BY 4.0), derivata da LibriTTS-R (Koizumi et al., Interspeech 2023).
- **Selezione:** deterministica round-robin per speaker (`seed = 20260829`), clip filtrate in durata `1–4 s`, ricampionate a **16 kHz mono FLAC** e pacchettizzate in 6 shard TAR con checksum (`notebooks/notebook_01_audit_selection.ipynb` e `notebooks/notebook_02_materialize_audio.ipynb`).

---

## Audit Ufficiale degli Split Materializzati

Verificato programmaticamente su `manifests/{train,validation,test}.jsonl` in [`notebooks/kaggle_10_final_test_freeze.ipynb`](notebooks/kaggle_10_final_test_freeze.ipynb):

| Split progetto | Split sorgente LibriTTS-R | Clip | % Clip | Ore | % Ore | Speaker unici | Durata media |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `train.clean.100` + `train.clean.360` | `44,472` | `92.58%` | `30.0` | `92.59%` | `1,127` | `2.43 s` |
| `validation` | `dev.clean` | `1,765` | `3.67%` | `1.2` | `3.70%` | `40` | `2.45 s` |
| `test` | `test.clean` | `1,801` | `3.75%` | `1.2` | `3.70%` | `38` | `2.40 s` |
| **Totale** | **3 split disgiunti** | **`48,038`** | **`100%`** | **`32.4`** | **`100%`** | **`1,205`** | **`2.43 s`** |

- **Garanzia Speaker-Disjoint:** `train ∩ validation = 0`, `train ∩ test = 0`, `validation ∩ test = 0` (**ZERO speaker leakage**).
- **Hash SHA-256 congelati dei manifest:**
  - `train`: `2e9130bd719f0300fbf89c9616b385c1843208218015ccbf9dd648d411a014e0`
  - `validation`: `573f72a88268aec016a8d88f7b773eccfe493acaa6b09baf42c7c8febdcf99fc`
  - `test`: `f872ee28add37dc29eaa6d5ab21c6d3f779f24b9a9f1e489b87aeb3cad88233d`

---

## Sottoinsieme Sperimentale e Protocollo di Degradazione (Fasi 08–10)

Per consentire training, ablazioni complete e valutazione multi-regime riproducibili su Kaggle T4 (`seed = 20260829`):

- **Training (Method A):** `8,192` clip deterministiche (`~5.5 h`, `91.1%` del subset attivo) da `train`, con cache compatta `int16` in RAM (`cache_in_memory=True`) e degradazione on-the-fly variabile per epoca.
- **Validation (ablazioni, CFG sweep, selezione `Pure` vs `Hybrid`):** `400` clip deterministiche (`4.4%`) da `validation`, valutate su tutti e 3 i regimi (`1,200` esempi/mode).
- **Held-Out Test Freeze (`kaggle_10`):** `400` clip deterministiche (`4.4%`) da `test`, aperte **una sola volta** a modelli congelati su tutti e 3 i regimi (`1,200` esempi/mode).

### Griglia di Degradazione Pulita (`configs/inpainting/degradation_grid.json`)

| Regime | Quota mancante | Durata burst | Contesto d'uso |
| :--- | :---: | :---: | :--- |
| `mild` | `5–8%` | `40–80 ms` | Perdita lieve (frazioni di sillaba) |
| `medium` | `12–16%` | `80–160 ms` | Perdita moderata (sillabe intere) |
| `extreme` | `22–32%` | `150–300 ms` | Perdita severa multi-burst (parole intere) |

*(Nella Fase 07 preliminare `configs/gsr/degradation_grid.json` è stato inoltre eseguito uno stress-test composito con rumore, riverbero, clipping e packet loss su 4.096 train / 600 val.)*

---

## Comandi Locali e Smoke Test

```bash
python -m pip install -e '.[dev]'
python scripts/prepare_libritts_r.py --max-source-examples 100 \
  --output-dir data/manifests/libritts_r_smoke
python -m pytest -q
```

## Note Operative

- Le degradazioni non vengono materializzate su disco: sono generate on-the-fly da seed e configurazioni JSON tracciate su Git.
- `text_normalized` è il testo di condizionamento/valutazione; `text_original` resta nei manifest per audit.
- Gli shard audio e i checkpoint restano su Kaggle e sono esclusi da Git (`.gitignore`).
