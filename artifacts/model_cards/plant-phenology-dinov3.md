---
license: other
license_name: cc-by-nc-4.0-and-dinov3
library_name: pytorch
pipeline_tag: image-classification
base_model:
  - facebook/dinov3-vitb16-pretrain-lvd1689m
datasets:
  - etiennegodin/inat-plant-phenology-cc-by-nc-107k
tags:
  - plant-phenology
  - biology
  - ecology
  - inaturalist
  - multi-label-classification
  - multiple-instance-learning
  - cross-attention
  - dinov3
  - vision
---

# Plant Phenology Classifier — DINOv3 ViT-B/16 (Frozen) + Patch Cross-Attention

Compact multi-image, multi-label plant phenology classifier predicting **Flowering**, **Fruiting**, and **Flower Budding** from variable-length bags of field photographs (such as iNaturalist observations).

- **Live Demo:** [iNaturalist Plant Phenology Predictor (HF Space)](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology)
- **Code & Benchmarks:** [github.com/etiennegodin/plant-phenology](https://github.com/etiennegodin/plant-phenology)
- **Training Dataset:** [`etiennegodin/inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k)
- **Flagship Sibling Model:** [`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2)

---

## Model Details

- **Architecture:** Frozen **DINOv3 ViT-B/16** (`dinov3_vitb16_pretrain_lvd1689m`) patch-token encoder + multi-class **Patch Cross-Attention** pooling head across all photos in an observation bag.
- **Parameters:** 86.7M total (**3.5× smaller** than BioCLIP 2) / 1.07M trainable.
- **Inputs:** Variable-length bag of RGB plant photos per observation (e.g., 1–10+ photos).
- **Outputs:** Calibrated per-class probabilities, locked-threshold binary predictions (`Flowering`, `Fruiting`, `Flower_Budding`), and aggregated per-photo attention weights.
- **Release Provenance:** `plant_pheno_dinov3` v1 (`run_id`: `6b00e7f8cb8d4768a2c845f0f03e0c71`, primary seed `42`).

### Repository Files

| File | Description |
| :--- | :--- |
| `model.pth` | PyTorch checkpoint (state dict + model config) |
| `calibration.json` | Per-class Platt scaling `(scale, bias)` and `val`-locked thresholds |
| `metadata.json` | Release provenance (`model_name`, `model_version`, `run_id`, thresholds) |

---

## Post-Hoc Calibration & Locked Thresholds

Because the model was trained with `pos_weight` in `BCEWithLogitsLoss`, raw probabilities are skewed upward on rarer classes (`Fruiting`, `Flower_Budding`). Post-hoc **Platt scaling** ($\hat{p}_c = \sigma(a_c z_c + b_c)$) and **plateau-centered F1 thresholds** (`tol = 0.002`) were fit **strictly on `val`** (zero leakage from `test` or OOD splits) and stored in `calibration.json`:

| Class | Platt Scale ($a$) | Platt Bias ($b$) | Locked Threshold ($\tau$) |
| :--- | :---: | :---: | :---: |
| `Flowering` | `0.9456` | `+0.4045` | **`0.455`** |
| `Fruiting` | `0.8683` | `-1.3796` | **`0.535`** |
| `Flower_Budding` | `0.7946` | `-1.5381` | **`0.275`** |

---

## Evaluation Results

Evaluated on [`inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k) across strictly observer-disjoint core `test` (ID), four concentric geographic OOD rings (`test_geo_1`–`test_geo_4`), and 26 held-out plant genera (`test_species`, 87 unseen species, 0 shared species with `train`).

### Ranking Performance (3-seed mean ± std; Within-Species on `seed=42`)

| Metric | Pooled `test` | Pooled `geo_ood` (1–4) | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro PR-AUC Norm. Excess** | **0.795 ± 0.004** | **0.753 ± 0.003** | **0.699 ± 0.005** | **0.784** | **0.748** | **0.638** |
| Raw Macro PR-AUC | 0.832 ± 0.003 | 0.801 ± 0.003 | 0.768 ± 0.004 | 0.848 | 0.829 | 0.735 |

*Per-class PR-AUC Normalized Excess (`test` / `geo_ood` / `test_species`): `Flowering` 0.971 / 0.961 / 0.951; `Fruiting` 0.891 / 0.862 / 0.769; `Flower_Budding` 0.522 / 0.436 / 0.379. On frozen DINOv3, patch-token Cross-Attention outperforms CLS-token CLAM-MB by +0.092 macro PR-AUC (+0.188 on `Flower_Budding`).*

### Calibration & `val`-Locked Operating Point (`seed=42`)

| Split | Macro Brier (Raw → Cal) ↓ | Macro ECE-15 (Raw → Cal) ↓ | Macro F1 (Raw@0.5 → Locked) ↑ |
| :--- | :---: | :---: | :---: |
| `val` *(fit)* | `0.0814 → 0.0592` | `0.0828 → 0.0069` | `0.7696 → 0.7890` (+0.0194) |
| **`test`** | `0.0823 → 0.0607` | `0.0792 → 0.0120` | `0.7628 → 0.7853` (+0.0224) |
| `test_geo_1` | `0.0873 → 0.0637` | `0.0881 → 0.0097` | `0.7524 → 0.7692` (+0.0168) |
| `test_geo_2` | `0.0877 → 0.0631` | `0.0875 → 0.0133` | `0.7447 → 0.7620` (+0.0173) |
| `test_geo_3` | `0.0893 → 0.0654` | `0.0861 → 0.0145` | `0.7526 → 0.7650` (+0.0124) |
| `test_geo_4` | `0.1063 → 0.0923` | `0.0697 → 0.0378` | `0.7359 → 0.7249` (-0.0111)\* |
| `test_species` | `0.1155 → 0.0880` | `0.1045 → 0.0228` | `0.7186 → 0.7201` (+0.0015) |

*\*On `test_geo_4`, `Flower_Budding` prevalence jumps from 14.8% (`val`) to 19.9% (prior shift); calibrated Brier and ECE still improve substantially. Notably, on unseen species (`test_species`), DINOv3 maintains tighter pooled ECE (`0.0228`) than BioCLIP 2 (`0.0404`).*

---

## Quickstart Usage

```python
import pandas as pd
from plant_pheno.inference.calibration import CalibrationParams
from plant_pheno.inference.checkpoint_model import (
    CheckpointInferenceModel,
    resolve_checkpoint_and_calibration,
)

ckpt_path, cal_path, _ = resolve_checkpoint_and_calibration(
    hf_repo_id="etiennegodin/plant-phenology-dinov3",
    hf_filename="model.pth",
    hf_calibration_filename="calibration.json",
)
model = CheckpointInferenceModel(
    checkpoint_path=ckpt_path,
    calibration=CalibrationParams.from_json(cal_path),
)

df = pd.DataFrame(
    [{"observation_id": 1, "paths": ["photo_1.jpg", "photo_2.jpg"]}]
)
preds_bin, probs, attention_weights = model.predict(df)
```

See [github.com/etiennegodin/plant-phenology](https://github.com/etiennegodin/plant-phenology) for installation instructions and the iNaturalist URL CLI / FastAPI app.

---

## Limitations & Licensing

- **Geographic & Taxonomic Scope:** Trained on northeastern North America observations filtered to Québec plant species; out-of-region floristic generalization is untested.
- **Label Noise:** Ground-truth labels come from volunteer iNaturalist `reproductiveCondition` annotations via GBIF and carry human ambiguity, particularly for `Flower_Budding`.
- **Non-Commercial License (`CC-BY-NC-4.0` + DINOv3 License):** Trained on `106,634` observations (`91.6%` `CC-BY-NC-4.0`, `4.7%` `CC-BY-4.0`, `3.7%` `CC0-1.0`) comprising `173,675` photos (`89.90%` `CC BY-NC 4.0`, `5.18%` `CC BY 4.0`, `3.40%` `CC0 1.0`, `0.97%` `CC BY-NC-ND 4.0`, `0.25%` `CC BY-NC-SA 4.0`, `0.20%` `CC BY-SA 4.0`, `0.10%` `CC BY-ND 4.0`; attributed per photo in `photo_attribution.parquet`), and the bundled frozen backbone is subject to Meta's [DINOv3 License](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). Model weights are released for **non-commercial research and educational use only**.
