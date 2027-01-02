# plant-phenology

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-107k%20Obs%20%2F%20174k%20Photos-FFD21E)](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k)
[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-HF%20Space-FFD21E)](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology)

Multi-image, multi-label plant phenology classification (**Flowering**, **Fruiting**, **Flower Budding**) from variable-length iNaturalist observation bags.

This repository brings together **two standalone contributions** built as one reproducible stack:

1. **[An OOD Benchmark, Released Models & Empirical Study](#part-i---benchmark-models--empirical-study):**

- A leak-free **106,634-observation / 173,675-photo** benchmark curated from raw GBIF exports across observer-disjoint core splits, four geographic OOD rings, and 26 held-out plant genera.
- Two calibrated foundation-model classifiers evaluated against a 3-rung no-pixel baseline ladder, within-species ranking diagnostics, and paired observer-cluster bootstrapping.

2. **[A Modular ML Engineering & Serving System (`plant_pheno`)](#part-ii---ml-engineering--system-architecture):**

- An end-to-end Python platform covering DuckDB/SQL data staging ([`inat_dataset_tools`](external/inat_dataset_tools/README.md)).
- Crash-resumable sharded 16-bit intermediate-token cache (`cache_to_layer=k`) for single-GPU sweeps.
- Vectorized variable-bag training (`Hydra` / `MLflow` / `Optuna`).
- Decoupled lightweight CLI / FastAPI / serverless GPU inference.

**Quick links:** [Live Web Demo](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology) · [Full Benchmark Report](docs/results.md) · [Dataset Design](docs/dataset.md) · [System Architecture](docs/architecture.md) · [Lessons Learned](docs/lessons-learned.md)

![Multi-Photo Bag & Class-Specific MIL Attention Examples](docs/figs/mil_bag_attention_example.png)

_Held-out `CC0` examples from BioCLIP 2 v2 (`1-block + CLAM-MB`): sparse close-up selection on an unseen genus (`test_species`, Panel A) and class-specific routing for co-occurring phenophases (`test_geo_1`, Panel B), with Platt-calibrated probabilities vs. `val`-locked thresholds ($\tau$)._

![In-Distribution & OOD Generalization with Paired Bootstrap Deltas](docs/figs/ood_generalization_and_delta.png)

_Macro PR-AUC Normalized Excess across in-distribution (`test`), four geographic OOD rings (`Geo 1–4`), and 26 held-out genera (`Unseen Species`) vs. no-pixel baselines (Panel A), with paired observer-cluster bootstrap $\Delta$ (`BioCLIP 2 − DINOv3`, $B = 1{,}000$, Panel B)._

---

## Released Artifacts (Hugging Face Hub)

| Artifact              | Architecture / Scope                                                                                             | Params (Total / Trainable) |                        License                        | Hub Link                                                                                                                             |
| :-------------------- | :--------------------------------------------------------------------------------------------------------------- | :------------------------: | :---------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------- |
| **Flagship Model**    | BioCLIP 2 ViT-L/14 (top 1 block unfrozen) + CLAM-MB MIL + Platt calibration                                      |       305.1M / 13.8M       |                    `CC-BY-NC-4.0`                     | [`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2)                              |
| **Compact Model**     | DINOv3 ViT-B/16 (frozen) + Patch Cross-Attention + Platt calibration                                             |       86.7M / 1.07M        | `CC-BY-NC-4.0` + [DINOv3](external/dinov3/LICENSE.md) | [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3)                                  |
| **Benchmark Dataset** | 106,634 observations / 173,675 photos across 8 leak-free ID & OOD splits                                         |             -              |                    `CC-BY-NC-4.0`                     | [`etiennegodin/inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k) |
| **Live Web App**      | AI-assisted web UI and Modal/HF to score any iNaturalist URL with calibrated probabilities & per-photo attention |             -              |                      MIT (code)                       | [`spaces/etiennegodin/inat-plant-phenology`](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology)                        |

---

## Part I - Benchmark, Models & Empirical Study

### The Problem

- On iNaturalist, an **observation** is a variable-length bag of field photos (1–32 images) where the decisive cue - such as a small flower bud - may appear in only one close-up.
- Phenophases co-occur (**multi-label**: `Flowering`, `Fruiting`, `Flower Budding`)
- Volunteer `reproductiveCondition` labels carry real-world ambiguity and power-user clustering.

### Dataset Design

Built from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) via GBIF ([`0000707-261110092616502`](https://www.gbif.org/occurrence/download/0000707-261110092616502)) across northeastern North America filtered to plant species observed in Québec.

`inat-plant-phenology-cc-by-nc-107k` enforces strict evaluation hygiene:

- **Zero observer leakage (`0` shared `recordedBy` with `train`):** Enforced across `val`, `test`, and four concentric geographic OOD rings (`test_geo_1`: 500–600 km to `test_geo_4`: > 1,350 km from Montréal).
- **Zero species leakage on taxonomic OOD (`test_species`):** Holds out **26 plant genera** from phenology supervision (97 excluded species; **87 unseen species** in the 7,300-row split, **0 shared `speciesKey` with `train`**).
- **Kish `DEFF` cluster control:** Capping core observers at 50 cuts unequal-cluster design effect `DEFF` by **14.5× (`26.88 → 1.85`)** and top-1% observer share from `38.0%` to `4.6%`; light caps (400–1,000) keep all 7,300-row OOD challenge splits at `DEFF < 3.2` and cluster-adjusted `Flower_Budding` SE `< 0.85%`.

Full details in [docs/dataset.md](docs/dataset.md)

<details>
<summary><strong>Dataset Split Card & Overlap Verification</strong></summary>

| Split          |    Obs | Photos | Photos/Obs | Observers | Species | Flowering % | Fruiting % | Budding % | Shared Obs. w/ `train` | Shared Sp. w/ `train` |
| -------------- | -----: | -----: | ---------: | --------: | ------: | ----------: | ---------: | --------: | ---------------------: | --------------------: |
| `train`        | 50,886 | 82,138 |       1.61 |     4,800 |   1,139 |       60.4% |      22.7% |     14.4% |                      - |                     - |
| `val`          | 11,947 | 19,464 |       1.63 |     1,203 |     835 |       60.4% |      22.2% |     14.8% |                  **0** |                   786 |
| `test`         |  7,301 | 11,564 |       1.58 |       670 |     719 |       60.2% |      23.1% |     14.6% |                  **0** |                   692 |
| `test_geo_1`   |  7,300 | 10,661 |       1.46 |     1,855 |     679 |       54.3% |      25.1% |     13.9% |                  **0** |                   637 |
| `test_geo_2`   |  7,300 | 12,429 |       1.70 |     1,736 |     685 |       56.0% |      22.9% |     13.2% |                  **0** |                   640 |
| `test_geo_3`   |  7,300 | 12,780 |       1.75 |     1,465 |     678 |       59.0% |      21.0% |     15.6% |                  **0** |                   610 |
| `test_geo_4`   |  7,300 | 12,276 |       1.68 |     1,694 |     638 |       57.8% |      26.5% |     19.9% |                  **0** |                   562 |
| `test_species` |  7,300 | 12,397 |       1.70 |     2,354 |      87 |       69.0% |      18.4% |     20.6% |                  1,379 |                 **0** |

_Pre-reconciliation DuckDB counts (106,634 observations, 173,709 photo links); 31 unavailable photos across all 8 splits were dropped during download reconciliation (173,675 unique reconciled photos)._

</details>

### Headline Results

- Because class prevalence $p$ shifts across splits (`Flower_Budding`: 13.2%–20.6%; `Flowering`: 54.3%–69.0%), raw PR-AUC shifts its no-skill floor.

- Results lead with **Macro PR-AUC Normalized Excess** $\frac{\text{PR-AUC} - p}{1 - p}$ (`0.0` = prevalence prior, `1.0` = perfect recovery).

- **Within-Species** scores isolate visual ranking skill inside individual species, where any constant species prior scores `0.0`.

| Model                               | Pooled `test` (ID)\*\* | Pooled `geo_ood` (1–4)\*\* | Pooled `test_species`\*\* | Within-Sp. `test`\*\*\* | Within-Sp. `geo_ood`\*\*\* | Within-Sp. `test_species`\*\*\* |
| ----------------------------------- | ---------------------: | -------------------------: | ------------------------: | ----------------------: | -------------------------: | ------------------------------: |
| Global Prior (no pixels)            |                  0.000 |                      0.000 |                     0.000 |                 0.000\* |                    0.000\* |                         0.000\* |
| Species Prior (taxonomic backoff)   |                  0.482 |                      0.449 |                     0.125 |                 0.000\* |                    0.000\* |                         0.000\* |
| Metadata GBM (DOY + coords + taxon) |                  0.706 |                      0.606 |                     0.226 |                   0.662 |                      0.533 |                           0.257 |
| DINOv3 (frozen, Patch Cross-Attn)   |          0.795 ± 0.004 |              0.753 ± 0.003 |             0.699 ± 0.005 |                   0.784 |                      0.748 |                           0.638 |
| **BioCLIP 2 (1-block, CLAM-MB)**    |      **0.828 ± 0.001** |          **0.788 ± 0.001** |         **0.705 ± 0.009** |               **0.815** |                  **0.784** |                       **0.667** |

_\*Constant-per-species baselines have zero within-species ranking skill by construction._

_\*\*Pooled vision scores report **3-seed means ± std**; no-pixel baselines are deterministic fits on `train`._

_\*\*\*Within-species scores use primary `seed=42` across taxa with $\ge 5$ positives and $\ge 5$ negatives in that split._

**Key empirical takeaways**:

- **Pixels beat metadata shortcuts:** Vision finalists outperform the Metadata LightGBM by **+0.09 to +0.18** on seen species and **+0.47 to +0.48** on unseen genera (`test_species`), where seasonal/taxonomic shortcuts collapse (`0.226`).
- **Paired observer-cluster bootstrap ($B = 1{,}000$, `seed=42`) & within-species diagnostics:** BioCLIP 2 (`0.858` raw ID PR-AUC) significantly beats DINOv3 on **5 of 6 splits** (`+0.035 [+0.026, +0.046]` on `test`; `+0.028` to `+0.035` across `test_geo_1`–`4`) and ties when pooled on `test_species` (`-0.005 [-0.021, +0.013]`). Retaining a **+0.029 within-species margin** on unseen species (`0.667` vs. `0.638`) shows BioCLIP 2 is not winning by memorizing training-set species priors; its pooled tie reflects cross-species score-offset shifts across held-out taxa.
- **Spatial tokens matter for `Flower_Budding`:** On frozen DINOv3 (`val`, 50% train, 3 seeds), patch-token **Cross-Attention** beats `[CLS]`-token **CLAM-MB** by **+0.092** macro PR-AUC (**+0.188** on `Flower_Budding`), preserving fine-grained bud cues discarded by the global `[CLS]` token.
- **Post-hoc Platt calibration under `pos_weight` & prior shift:** Fitting per-class Platt scaling and plateau-centered F1 thresholds strictly on `val` removes the additive `pos_weight` logit shift (which 1-parameter temperature scaling cannot fix), cutting ID macro ECE by **6–8×** (`0.0694 → 0.0106` on BioCLIP 2 `test`; Macro F1 `0.8034 → 0.8144`).

Full tables, raw PR-AUC, per-class breakdowns, and notebooks in [docs/results.md](docs/results.md)

---

## Part II - ML Engineering & System Architecture

The `plant_pheno` package separates data staging, feature caching, training orchestration, statistical evaluation, and production serving into five decoupled layers:

1. **Data curation & leak-free split engine (`plant_pheno.data`, [`inat_dataset_tools`](external/inat_dataset_tools/README.md)):** Ordered DuckDB SQL staging over 8.65M raw GBIF rows, deterministic `StratifiedGroupKFold` observer-disjoint manifests, multi-directory photo ingestion/reconciliation, and versioned Parquet + HF Hub `.tar` packaging.
2. **Sharded 16-bit embedding & intermediate-token cache (`plant_pheno.cache`):** Crash-resumable 2-byte (`bfloat16`/`float16`) memmap shards (`memmap_v1`) keyed by SHA-256 over backbone, weights hash, preprocessing signature, `cache_to_layer=k`, and split hashes - supporting both frozen head sweeps and partial top-$k$ transformer block fine-tuning on a single GPU.
3. **Vectorized variable-bag training engine (`plant_pheno.core`, `plant_pheno.train`, `plant_pheno.tune`):** Swappable **BioCLIP**, **BioCLIP 2**, and **DINOv3** backbones paired with vectorized multi-branch **CLAM-MB** MIL or **Patch Cross-Attention**, fed by a photo-budgeted `MaxImagesBatchSampler` and orchestrated via Hydra (`env=local|colab`), MLflow, and Optuna.
4. **Statistical evaluation & calibration store (`plant_pheno.evaluation`, `plant_pheno.calibration`):** Single-split and OOD CLI logging scalar metrics to DuckDB, per-observation logits/probabilities to Parquet, and `val`-locked Platt parameters + thresholds to versioned JSON artifacts (`artifacts/calibration/`).
5. **Decoupled inference & web serving (`plant_pheno.inference`, `plant_pheno.web`):** Lean base install (`pip install -e .`) that resolves registered/HF checkpoints and stem-matched calibration sidecars, syncs iNaturalist photos locally, and serves calibrated predictions + attention maps via CLI or an AI-assisted FastAPI web UI (`inat-plant-phenology-app`).

### Installation

The codebase separates lightweight inference from the full training and web-app stacks (Python 3.11+; see [`environment.yaml`](environment.yaml) for the `inat_cv` conda setup):

```bash
git clone --recurse-submodules https://github.com/etiennegodin/plant-phenology.git
cd plant-phenology

# iNaturalist API/photo sync [client] and DuckDB/SQL pipeline [sql]
pip install -e "external/inat_dataset_tools[client,sql]"

# 1. Inference only (default)  -  load a checkpoint and score observations
pip install -e .

# 2. Local browser UI & FastAPI server
pip install -e ".[app]"

# 3. Full training, tuning, and evaluation stack ( or ".[dev]" for pytest/ruff/cleanlab )
pip install -e ".[train]"
```

### Usage

`torch_pipe` is driven by composable [Hydra configs](configs/README.md) (`env=local` / `env=colab`):

```bash
# Score any live iNaturalist observation URL
torch_pipe command=predict \
  predict.model_name=plant_pheno_bioclip2 \
  predict.urls=["https://www.inaturalist.ca/observations/303786110"]

# Launch the local web UI & FastAPI server
inat-plant-phenology-app
```

```bash
# Cache tokens, train, tune, and run OOD evaluation
torch_pipe command=cache model.backbone=bioclip2 dataset.cache.enable=true
torch_pipe command=train model.backbone=bioclip2 dataset.cache.enable=true
torch_pipe -m command=train architecture=mil_pooling,cross_attention
torch_pipe command=eval eval.model_name=plant_pheno_bioclip2 eval.split=test_species
torch_pipe command=tune tune.search_space=coarse
```

<details>
<summary><strong>Rebuilding the GBIF v1 Dataset from Scratch</strong></summary>

See [docs/gbif-dataset-pipeline.md](docs/gbif-dataset-pipeline.md) for full staging, ingestion, reconciliation, and smoke-test commands:

```bash
inat-tools sql raw --config configs/gbif_dataset_prepare.yaml
inat-tools sql stage --config configs/gbif_dataset_prepare.yaml
python -m plant_pheno.data.gbif_dataset generate \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --source-id gbif-cv-pheno-v1
```

</details>

---

## Documentation

- **[Benchmark Results](docs/results.md):** baseline ladder, observer-cluster bootstrap CIs, per-class tables, ablations, and Platt calibration audit
- **[Dataset](docs/dataset.md) & [GBIF Dataset Pipeline](docs/gbif-dataset-pipeline.md):** filtering, Kish `DEFF` split sizing, manifests, and Parquet/HF exports
- **[Architecture](docs/architecture.md):** package layout, MIL / cross-attention design, and sharded memmap token cache
- **[Training & Tuning](docs/training-and-tuning.md) & [Inference & Deployment](docs/inference-and-deployment.md):** stopping rules, unfreezing, Optuna search, and serving
- **[Lessons Learned](docs/lessons-learned.md) & [Project History](docs/project-history.md):** GPU loop profiling, cache vs. RAM trade-offs, and `v0.1 → v1` evolution

---

## Background & Roadmap

### About This Project

I spent 8+ years in VFX as a lookdev and lighting TD before transitioning into computer science with a focus on machine learning and computer vision. What started as a 736-photo ResNet-50 prototype for [inat-obs-scorer](https://github.com/etiennegodin/inat-obs-scorer) grew into both an end-to-end ML systems build and a formal OOD evaluation study - covering leak-free dataset design, GPU/I/O bottleneck profiling, metric and calibration debugging, and public model deployment.

### Status & Next Steps

- **Completed (`v1` release):**
  - Frozen `106,634`-obs / `173,675`-photo GBIF v1 dataset (`inat-plant-phenology-cc-by-nc-107k`), DuckDB/SQL pipeline, and per-photo attribution packaging
  - Sharded 16-bit memmap token cache (`plant_pheno.cache`) and controlled `BioCLIP` / `BioCLIP 2` / `DINOv3` × `CLAM-MB` / `Cross-Attention` ablations
  - No-pixel baseline ladder, within-species PR-AUC diagnostic, paired observer-cluster bootstrap 95% CIs, and `val`-locked Platt calibration (Issue `#5`)
  - Public model weights (`plant-phenology-bioclip2`, `plant-phenology-dinov3`) and live HF Spaces / Modal GPU web app (Issue `#6`)
- **Next (`v1` empirical study completion):**
  - **Qualitative error taxonomy, `Flower_Budding` label-noise audit & MIL attention gallery (Issue `#7`):** disentangling citizen-science omission/ambiguity from small-object visual errors on the hardest class (`Flower_Budding`), plus multi-photo attention visualizations.
- **`v2` Backlog:**
  - Commercial-safe `CC0`/`CC-BY` dataset without the Québec species filter (Issue `#9`)
  - Non-North-America floristic OOD stress test (Issue `#10`)
  - Knowledge distillation from BioCLIP 2 to a compact student backbone (Issue `#11`)

---

## Limitations

- **Citizen-science label noise:** Ground-truth targets come from volunteer iNaturalist `reproductiveCondition` annotations via GBIF and carry human-level ambiguity and omission noise, especially on `Flower_Budding`.
- **Geographic scope:** `v1` is scoped to northeastern North America (filtered to plant taxa observed in Québec); generalization to unfamiliar non-North-American plant families is untested (tracked in Issue `#10`).
- **OOD prior & threshold shift:** `val`-locked Platt scaling reduces Brier score and ECE across all 7 splits, but under strong base-rate shift (`test_geo_4`, `test_species`), ECE rises to `0.02–0.04` and fixed `val` F1 thresholds do not adapt to shifted class prevalence.

## Licensing

Original source code in this repository is licensed under the [MIT License](LICENSE); no raw photographs or `.pth` model checkpoints are redistributed in Git.

Third-party materials and companion Hugging Face Hub releases retain their own terms:

- **Source observations & photographs:** `91.6%` [CC-BY-NC-4.0](https://spdx.org/licenses/CC-BY-NC-4.0.html), `4.7%` [CC-BY-4.0](https://spdx.org/licenses/CC-BY-4.0.html), and `3.7%` [CC0-1.0](https://spdx.org/licenses/CC0-1.0.html) across `106,634` GBIF observations (`89.9%` `CC BY-NC 4.0`, `5.2%` `CC BY 4.0`, `3.4%` `CC0 1.0`, and `1.5%` `CC BY-NC-ND` / `BY-NC-SA` / `BY-SA` / `BY-ND` across `173,675` individual photos in `photo_attribution.parquet`).
- **Pretrained backbones:** BioCLIP 2 is released under the [MIT License](https://huggingface.co/imageomics/bioclip-2); DINOv3 code and weights are governed by Meta's [DINOv3 License](external/dinov3/LICENSE.md).

Released `v1` dataset shards and trained model weights on Hugging Face Hub are therefore restricted to **non-commercial research and educational use**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full details.

## Related Work

Recent large-scale plant phenology systems tackle complementary problems on citizen-science imagery:

- **[PhenoVision](https://github.com/Phenobase/phenovision)** ([Phenobase](https://huggingface.co/phenobase/phenovision)) trains domain-pretrained `ViT-Large` models on 1.5M+ annotated iNaturalist images for global reproductive and leaf phenology annotation.
- **[PhenoMap](https://github.com/mvrl/phenomap)** (_Phenological Neural Fields for Ecological Mapping_, ICLR) fuses plant imagery with location, date, climate, and species metadata across 3M VLM-labeled records (`Pheno3M`) to learn spatiotemporal phenology fields.

In contrast, this repository isolates **pixel-only multi-photo bag aggregation** (`CLAM-MB` vs. `Patch Cross-Attention`, including `Flower_Budding`) under **single-GPU compute budgets** and benchmarks visual generalization directly against **no-pixel metadata baselines** (`Species Prior`, `Metadata LightGBM`) across observer-, geographic-, and genus-disjoint OOD splits.

## Acknowledgments & References

**Stack:** PyTorch, `timm`, `open_clip`, Hydra, MLflow, Optuna, LightGBM, Cleanlab, DuckDB, FastAPI, Pydantic, [`inat_dataset_tools`](external/inat_dataset_tools/README.md).

- **Data & Community Contributors:** Thank you to the thousands of iNaturalist observers and annotators whose observations make biodiversity ML possible — sourced via [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) on GBIF ([`0000707-261110092616502`](https://www.gbif.org/occurrence/download/0000707-261110092616502)), with per-photo creator attribution preserved in `photo_attribution.parquet`.
- **BioCLIP 2:** Gu et al., _BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning_ (NeurIPS 2025); Stevens et al., _BioCLIP: A Vision Foundation Model for the Tree of Life_ (CVPR 2024).
- **DINOv3:** Meta AI Research, [`dinov3`](external/dinov3/LICENSE.md) self-supervised vision transformer backbones.
- **CLAM & Attention MIL:** Lu et al., _Data-efficient and weakly supervised computational pathology on whole-slide images_ (Nature BME 2021); Ilse et al., _Attention-based Deep Multiple Instance Learning_ (ICML 2018).

## Author

Étienne Godin, Montréal - [GitHub](https://github.com/etiennegodin)
