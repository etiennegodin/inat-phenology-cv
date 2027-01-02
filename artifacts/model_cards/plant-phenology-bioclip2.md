---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: image-classification
base_model:
  - imageomics/bioclip-2
datasets:
  - etiennegodin/inat-plant-phenology-cc-by-nc-107k
tags:
  - plant-phenology
  - biology
  - ecology
  - inaturalist
  - multi-label-classification
  - multiple-instance-learning
  - clam-mb
  - bioclip-2
  - vision
---

# Plant Phenology Classifier — BioCLIP 2 (Vision Tower) + CLAM-MB MIL

Multi-image, multi-label plant phenology classifier predicting **Flowering**, **Fruiting**, and **Flower Budding** from variable-length bags of field photographs (such as iNaturalist observations).

- **Live Demo:** [iNaturalist Plant Phenology Predictor (HF Space)](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology)
- **Code & Benchmarks:** [github.com/etiennegodin/plant-phenology](https://github.com/etiennegodin/plant-phenology)
- **Training Dataset:** [`etiennegodin/inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k)
- **Compact Sibling Model:** [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3)

---

## Model Details

- **Architecture:** **BioCLIP 2 ViT-L/14 vision encoder only** (text tower discarded; top **1** transformer block unfrozen, remaining prefix frozen) + class-specific **CLAM-MB** gated attention Multiple Instance Learning (MIL) head producing per-photo attention weights for each phenophase.
- **Parameters:** 305.1M total / 13.8M trainable.
- **Inputs:** Variable-length bag of RGB plant photos per observation (e.g., 1–10+ photos).
- **Outputs:** Calibrated per-class probabilities, locked-threshold binary predictions (`Flowering`, `Fruiting`, `Flower_Budding`), and per-photo attention weights.
- **Release Provenance:** `plant_pheno_bioclip2` v2 (`run_id`: `13a2c0e39013484599814efb261dcc52`, primary seed `42`).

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
| `Flowering` | `1.0932` | `+0.2201` | **`0.435`** |
| `Fruiting` | `1.0358` | `-1.0543` | **`0.510`** |
| `Flower_Budding` | `0.9598` | `-1.6029` | **`0.330`** |

---

## Evaluation Results

Evaluated on [`inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k) across strictly observer-disjoint core `test` (ID), four concentric geographic OOD rings (`test_geo_1`–`test_geo_4`), and 26 held-out plant genera (`test_species`, 87 unseen species, 0 shared species with `train`).

### Ranking Performance (3-seed mean ± std; Within-Species on `seed=42`)

| Metric | Pooled `test` | Pooled `geo_ood` (1–4) | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro PR-AUC Norm. Excess** | **0.828 ± 0.001** | **0.788 ± 0.001** | **0.705 ± 0.009** | **0.815** | **0.784** | **0.667** |
| Raw Macro PR-AUC | 0.858 ± 0.001 | 0.829 ± 0.000 | 0.773 ± 0.007 | 0.870 | 0.852 | 0.758 |

*Per-class PR-AUC Normalized Excess (`test` / `geo_ood` / `test_species`): `Flowering` 0.979 / 0.969 / 0.948; `Fruiting` 0.923 / 0.896 / 0.785; `Flower_Budding` 0.581 / 0.500 / 0.382.*

### Calibration & `val`-Locked Operating Point (`seed=42`)

| Split | Macro Brier (Raw → Cal) ↓ | Macro ECE-15 (Raw → Cal) ↓ | Macro F1 (Raw@0.5 → Locked) ↑ |
| :--- | :---: | :---: | :---: |
| `val` *(fit)* | `0.0666 → 0.0498` | `0.0735 → 0.0095` | `0.8057 → 0.8167` (+0.0110) |
| **`test`** | `0.0663 → 0.0511` | `0.0694 → 0.0106` | `0.8034 → 0.8144` (+0.0110) |
| `test_geo_1` | `0.0722 → 0.0533` | `0.0801 → 0.0117` | `0.7888 → 0.8063` (+0.0175) |
| `test_geo_2` | `0.0717 → 0.0536` | `0.0763 → 0.0120` | `0.7818 → 0.7905` (+0.0087) |
| `test_geo_3` | `0.0756 → 0.0565` | `0.0790 → 0.0142` | `0.7842 → 0.7925` (+0.0083) |
| `test_geo_4` | `0.0905 → 0.0830` | `0.0572 → 0.0404` | `0.7663 → 0.7540` (-0.0123)\* |
| `test_species` | `0.1106 → 0.0900` | `0.0869 → 0.0404` | `0.7197 → 0.7225` (+0.0028) |

*\*On `test_geo_4`, `Flower_Budding` prevalence jumps from 14.8% (`val`) to 19.9% (prior shift); calibrated Brier and ECE still improve substantially, while the `val`-locked threshold does not adapt to the higher base rate.*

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
    hf_repo_id="etiennegodin/plant-phenology-bioclip2",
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
- **Non-Commercial License (`CC-BY-NC-4.0`):** Trained on `106,634` observations (`91.6%` `CC-BY-NC-4.0`, `4.7%` `CC-BY-4.0`, `3.7%` `CC0-1.0`) comprising `173,675` photos (`89.90%` `CC BY-NC 4.0`, `5.18%` `CC BY 4.0`, `3.40%` `CC0 1.0`, `0.97%` `CC BY-NC-ND 4.0`, `0.25%` `CC BY-NC-SA 4.0`, `0.20%` `CC BY-SA 4.0`, `0.10%` `CC BY-ND 4.0`; attributed per photo in `photo_attribution.parquet`). Model weights are therefore released for **non-commercial research and educational use only**. Upstream backbone weights follow [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) MIT licensing.
