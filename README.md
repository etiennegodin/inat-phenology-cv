# plant-phenology

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-HF%20Space-FFD21E)](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology)

End-to-end computer vision pipeline for classifying plant phenology (**Flowering**, **Fruiting**, **Flower Budding**) from multi-photo iNaturalist observations, built on a custom **106,634-observation / 173,675-photo** benchmark I curated from raw GBIF records.

Covers the full ML lifecycle in a modular Python system: a DuckDB/SQL curation and photo-ingestion pipeline with leak-free splits, a custom 16-bit embedding cache for fast single-GPU experiments, Hydra/MLflow/Optuna training orchestration, out-of-distribution (OOD) statistical evaluation.

**Try the live demo:** [Plant Phenology Predictor on Hugging Face Spaces](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology) — an AI-assisted web UI and Modal/HF Spaces hosting wrapper around the core inference pipeline so anyone can score an iNaturalist observation with BioCLIP 2 or DINOv3.

**Hugging Face Hub releases:**
- **Models:** [`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2) (flagship, BioCLIP 2 vision tower + CLAM-MB) · [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3) (compact, DINOv3 ViT-B/16 + Patch Cross-Attention)
- **Dataset:** [`etiennegodin/inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k) (106,634 observations / 173,675 photos + per-photo attribution)

<!-- TODO (Issue #7): add observation-bag example above plot, e.g. docs/figs/attention_example.png -->

![In-Distribution & OOD Generalization with Paired Bootstrap Deltas](docs/figs/ood_generalization_and_delta.png)

## Highlights

- **Custom-curated multi-photo benchmark ([`inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k)):** Built from raw GBIF exports into **106,634 variable-length photo bags** (~1.6 photos/obs, **173,675 reconciled photos**) across observer-disjoint core splits, four geographic OOD rings, and 26 held-out plant genera (`test_species`).
- **End-to-end ML pipeline & FastAPI serving:** Modular package (`plant_pheno` + [`inat_dataset_tools`](external/inat_dataset_tools/README.md)) covering DuckDB/SQL data staging, variable-bag batch sampling, Hydra/MLflow tracking, `pytest` coverage, and lightweight CLI / FastAPI inference (`pip install -e .` vs. `.[app]` / `.[train]`).
- **Fast single-GPU ablations via 16-bit token caching:** Crash-resumable sharded `bfloat16`/`float16` memmap cache (`plant_pheno.cache`) stores frozen or intermediate transformer tokens (`cache_to_layer=k`), making 173k-photo multi-seed sweeps practical on a single GPU.
- **Strong OOD generalization:** **BioCLIP 2** (top 1 block unfrozen + CLAM-MB) reaches **0.828** macro PR-AUC normalized excess (**0.858** raw PR-AUC) on held-out observers, beats **DINOv3** (frozen + patch Cross-Attention, 3.5× smaller) on **5 of 6 test splits**, and outperforms a metadata-only LightGBM baseline by **+0.09 to +0.18** on seen species and **+0.48** on unseen species.

---

## Results

I report **Macro PR-AUC Normalized Excess** — $\frac{\text{PR-AUC} - p}{1 - p}$, where 0.0 equals class-prevalence performance and 1.0 is perfect — because positive rates shift across splits (`Flower_Budding`: 13.2%–20.6%; `Flowering`: 54.3%–69.0%). Pooled vision scores are **3-seed means ± std**; **Within-Species** scores (`seed=42`, species with $\ge 5$ positives and $\ge 5$ negatives) measure ranking skill inside individual species, where any constant species prior scores 0.0.

| Model                             | Pooled `test` (ID) | Pooled `geo_ood` (1–4) | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --------------------------------- | -----------------: | ---------------------: | --------------------: | ----------------: | -------------------: | ------------------------: |
| Global Prior (no pixels)          |              0.000 |                  0.000 |                 0.000 |           0.000\* |              0.000\* |                   0.000\* |
| Species Prior (taxonomic backoff) |              0.482 |                  0.449 |                 0.125 |           0.000\* |              0.000\* |                   0.000\* |
| Metadata GBM (no pixels)          |              0.706 |                  0.606 |                 0.226 |             0.662 |                0.533 |                     0.257 |
| DINOv3 (frozen, Cross-Attn)       |      0.795 ± 0.004 |          0.753 ± 0.003 |         0.699 ± 0.005 |             0.784 |                0.748 |                     0.638 |
| **BioCLIP 2 (1-block, CLAM-MB)**  |  **0.828 ± 0.001** |      **0.788 ± 0.001** |     **0.705 ± 0.009** |         **0.815** |            **0.784** |                 **0.667** |

_\*Constant-per-species baselines have zero within-species ranking skill by construction._

- **Paired observer-cluster bootstrap ($B = 1{,}000$, single training seed `seed=42`):** BioCLIP 2 beats DINOv3 significantly on `test` (+0.035 [+0.026, +0.046]) and all four geographic OOD rings (+0.028 to +0.035, all 95% CIs > 0), and ties on pooled `test_species` (-0.005 [-0.021, +0.013]). Holding a +0.029 within-species lead on `test_species` (genera held out from phenology supervision) shows BioCLIP 2 is not winning by memorizing training-set species–phenology priors; its pooled tie is consistent with cross-species score-offset shifts across held-out taxa.
- **Aggregator × backbone ablation (`val`, 50% train, 3 seeds):** On frozen DINOv3, patch-token Cross-Attention beats CLS-token CLAM-MB by **+0.092** macro PR-AUC (+0.188 on `Flower_Budding`).
- **Full report & reproducibility:** Per-split 95% CIs, per-class tables, raw PR-AUC, and ablations are in [docs/results.md](docs/results.md); tables and figures are regenerated by the notebooks in [`notebooks/metrics/`](notebooks/metrics/).

---

## The Problem

Plant phenology tracks life-cycle events such as flowering and fruiting. On iNaturalist:

- An **observation** contains a variable-length bag of photos, and the decisive cue (e.g., a small flower bud) may appear in only one close-up.
- Phenophases co-occur, making the task **multi-label** (**Flowering**, **Fruiting**, **Flower Budding**).
- Labels are volunteer-contributed (`reproductiveCondition` via GBIF), introducing real-world label noise and annotator selection bias.

## Motivation

I come from VFX, where I spent 8+ years as a lookdev and lighting TD, and I'm transitioning into computer science with a focus on machine learning and computer vision. I built this project end to end to learn how real vision systems come together—not just training a model, but designing leak-free splits, debugging metrics, managing compute budgets, and shipping inference.

It started as a frozen ResNet-50 binary classifier on 736 photos to enrich [inat-obs-scorer](https://github.com/etiennegodin/inat-obs-scorer), and evolved through multi-photo bags, attention pooling, multi-label targets, sharded embedding caching, and OOD benchmarking. See [docs/project-history.md](docs/project-history.md) and [docs/lessons-learned.md](docs/lessons-learned.md) for the full arc.

---

## Dataset ([`inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k))

Built from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) via GBIF ([0000707-261110092616502](https://www.gbif.org/occurrence/download/0000707-261110092616502)) across northeastern North America, filtered to plant species observed in Québec. Core splits (`train`, `val`, `test`) and four concentric geographic OOD rings (`test_geo_1`–`test_geo_4`) are **strictly observer-disjoint (0 shared `recordedBy` with `train`)**, while `test_species` holds out 26 genera from phenology supervision (97 species excluded from all other splits; **87 held-out species** in the 7,300-row subsample, **0 shared `speciesKey` with `train`**). Per-observer caps (50 in core, cutting Kish `DEFF` from 26.88 to 1.85; 400–1,000 in challenge pools, keeping `DEFF` < 3.2) and 7,300-row test sizes bound cluster-adjusted standard error (see [docs/dataset.md](docs/dataset.md)).

<details>
<summary><strong>Dataset Split Card & Overlap Verification</strong></summary>

| Split          |    Obs | Photos | Photos/Obs | Observers | Species | Flowering % | Fruiting % | Budding % | Shared Obs. w/ `train` | Shared Sp. w/ `train` |
| -------------- | -----: | -----: | ---------: | --------: | ------: | ----------: | ---------: | --------: | ---------------------: | --------------------: |
| `train`        | 50,886 | 82,138 |       1.61 |     4,800 |   1,139 |       60.4% |      22.7% |     14.4% |                      — |                     — |
| `val`          | 11,947 | 19,464 |       1.63 |     1,203 |     835 |       60.4% |      22.2% |     14.8% |                  **0** |                   786 |
| `test`         |  7,301 | 11,564 |       1.58 |       670 |     719 |       60.2% |      23.1% |     14.6% |                  **0** |                   692 |
| `test_geo_1`   |  7,300 | 10,661 |       1.46 |     1,855 |     679 |       54.3% |      25.1% |     13.9% |                  **0** |                   637 |
| `test_geo_2`   |  7,300 | 12,429 |       1.70 |     1,736 |     685 |       56.0% |      22.9% |     13.2% |                  **0** |                   640 |
| `test_geo_3`   |  7,300 | 12,780 |       1.75 |     1,465 |     678 |       59.0% |      21.0% |     15.6% |                  **0** |                   610 |
| `test_geo_4`   |  7,300 | 12,276 |       1.68 |     1,694 |     638 |       57.8% |      26.5% |     19.9% |                  **0** |                   562 |
| `test_species` |  7,300 | 12,397 |       1.70 |     2,354 |      87 |       69.0% |      18.4% |     20.6% |                  1,379 |                 **0** |

_Pre-reconciliation DuckDB counts (106,634 observations, 173,709 photo links); 31 unavailable photos across all 8 splits were dropped during download reconciliation (173,675 unique reconciled photos). Full details in [docs/dataset.md](docs/dataset.md) and [docs/gbif-dataset-pipeline.md](docs/gbif-dataset-pipeline.md)._

</details>

---

## System & Pipeline Architecture

- **1. Data curation & leak-free split engine (`plant_pheno.data`, `inat_dataset_tools`):** DuckDB SQL staging over raw GBIF exports, deterministic `StratifiedGroupKFold` observer-disjoint partitioning, multi-directory photo ingestion/reconciliation, and versioned Parquet + Hugging Face Hub snapshot packaging.
- **2. Sharded embedding & intermediate-token cache (`plant_pheno.cache`):** Byte-bounded 2-byte (`bfloat16`/`float16`) memmap shards with a crash-resumable index keyed by backbone, weights hash, preprocessing signature, and manifest hash. Supports both frozen feature caching and partial transformer unfreezing from layer $k$ (`cache_to_layer=k`).
- **3. Variable-bag training & experiment engine (`plant_pheno.core`, `plant_pheno.train`, `plant_pheno.tune`):**
  - **Swappable backbones:** **BioCLIP**, **BioCLIP 2**, and **DINOv3** with selective top-$k$ block unfreezing and `.pth` checkpoint reloading.
  - **Multi-photo aggregation:** Class-specific **CLAM-MB** attention MIL (producing interpretable per-photo attention weights) and spatial **Patch Cross-Attention** across variable-length bags, fed by a deterministic photo-budgeted `MaxImagesBatchSampler`.
  - **Orchestration:** Composable Hydra configs (`local` / `colab`), `pos_weight` multi-label BCE with `pr_norm_excess` early stopping, MLflow tracking/registration, and Optuna hyperparameter search.
- **4. Statistical evaluation store (`plant_pheno.evaluation`):** Single-split and OOD evaluation pipeline logging scalar metrics to DuckDB and per-observation logits/probabilities to Parquet for hierarchical baseline comparisons, within-species diagnostics, and paired cluster bootstrapping.
- **5. Decoupled inference & web serving (`plant_pheno.inference`, `plant_pheno.web`):** Lightweight default install (`pip install -e .`) that fetches any iNaturalist observation URL, validates/caches photos locally, and serves predictions + attention weights via CLI or FastAPI (`inat-plant-phenology-app`).

Package layout and design trade-offs are documented in [docs/architecture.md](docs/architecture.md).

---

## Installation

The project depends on the [`inat_dataset_tools`](external/inat_dataset_tools/README.md) submodule and separates lightweight inference from the training stack:

```bash
git clone --recurse-submodules https://github.com/etiennegodin/plant-phenology.git
cd plant-phenology

# [client] provides iNaturalist API/photo access; [sql] provides the DuckDB/SQL pipeline
pip install -e "external/inat_dataset_tools[client,sql]"

# inference only (default): load a registered model and score observations
pip install -e .

# local browser app and API
pip install -e ".[app]"

# full training, tuning, and evaluation stack
pip install -e ".[train]"

# or full dev stack (adds pytest, ruff, cleanlab, jupyterlab)
pip install -e ".[dev]"
```

Requires Python 3.11+. An [environment.yaml](environment.yaml) is provided for the `inat_cv` conda environment.

## Usage

`torch_pipe` is configured with [Hydra](https://hydra.cc/) (`env=local` / `env=colab`) and tracked in MLflow. See [configs/README.md](configs/README.md).

**Inference** (score any iNaturalist observation URL):

```bash
torch_pipe command=predict \
  predict.model_name=plant_pheno_bioclip2 \
  predict.urls=["https://www.inaturalist.ca/observations/303786110"]
```

```bash
torch_pipe command=cache model.backbone=bioclip2 dataset.cache.enable=true
torch_pipe command=train model.backbone=bioclip2 dataset.cache.enable=true
torch_pipe command=eval eval.model_name=plant_pheno_bioclip2 eval.split=test_species
torch_pipe command=tune tune.search_space=coarse

# compare aggregation strategies in one sweep
torch_pipe -m command=train architecture=mil_pooling,cross_attention
```

**Dataset preparation** (see [docs/gbif-dataset-pipeline.md](docs/gbif-dataset-pipeline.md)):

```bash
inat-tools sql raw --config configs/gbif_dataset_prepare.yaml
inat-tools sql stage --config configs/gbif_dataset_prepare.yaml
python -m plant_pheno.data.gbif_dataset generate \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --source-id gbif-cv-pheno-v1
```

## Documentation

- **[Benchmark Results](docs/results.md):** full baseline ladder, observer-cluster bootstrap CIs, per-class breakdowns, ablations, and split card
- [Dataset](docs/dataset.md): GBIF v1 dataset source, filtering, Kish `DEFF` capping/split sizing, and licensing
- [Architecture](docs/architecture.md): package layout, model design, and sharded embedding cache
- [Training and tuning](docs/training-and-tuning.md): metrics, stopping, caching, unfreezing, hyperparameter search
- [Inference and deployment](docs/inference-and-deployment.md): scoring, validation, persistence
- [GBIF dataset pipeline](docs/gbif-dataset-pipeline.md): versioned manifests, DuckDB staging, photo ingest, and Parquet exports
- [Lessons learned](docs/lessons-learned.md) & [Project history](docs/project-history.md): engineering trade-offs and iterations

## Status & Roadmap

**Completed:**

- End-to-end GBIF v1 pipeline: DuckDB SQL staging, deterministic observer-disjoint splits + geographic/taxonomic OOD hold-outs, reconciled Parquet exports, and HF Hub dataset packaging
- Sharded 2-byte memmap embedding cache (`plant_pheno.cache`) with intermediate-layer token caching (`cache_to_layer`)
- Controlled backbone × aggregator benchmark (`BioCLIP`, `BioCLIP 2`, `DINOv3` × `CLAM-MB`, `Cross-Attention`)
- Three-rung no-pixel baseline ladder (`Global`, `Species Prior` taxonomic backoff, `Metadata GBM`) + within-species PR-AUC diagnostic
- Paired observer-level cluster bootstrap 95% CIs across all 6 test/OOD splits
- Live interactive demo on [Hugging Face Spaces](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology) — AI-assisted web UI and Modal hosting wrapper around the core inference pipeline (Issue `#6`)
- Post-hoc Platt calibration and `val`-locked plateau-centered per-class thresholds (`plant_pheno.calibration`, `scripts/fit_calibration.py`, `artifacts/calibration/`), with `fixed_thresholds` support in `eval` metrics (Issue `#5`)

**Next:**

- Future / `v2` backlog: qualitative error analysis & CLAM-MB attention gallery (Issue `#7`), commercial-safe `CC0`/`CC-BY` dataset without the Québec species filter (Issue `#9`), non-North-America floristic OOD stress test (Issue `#10`), and knowledge distillation to a compact student backbone (Issue `#11`)

## Limitations

- Labels are volunteer-contributed iNaturalist annotations via GBIF (`reproductiveCondition`) and carry human-level ambiguity, especially for `Flower_Budding`.
- Observations are scoped to northeastern North America (filtered to Québec plant species); generalization outside this floristic region is untested.
- **Data licensing:** 91.6% of v1 observations carry `CC-BY-NC-4.0` licenses (4.7% `CC-BY-4.0`, 3.7% `CC0-1.0`). The dataset (with per-photo creator/license metadata in `photo_attribution.parquet`) and model weights are therefore released under **non-commercial (`CC-BY-NC-4.0`) terms** for research and educational use; a commercial-safe `v2` filtering strictly to `CC0`/`CC-BY` across a broader geographic scope is tracked in Issue `#9`.
- **OOD prior & calibration shift:** Post-hoc Platt calibration and per-class thresholds are fit strictly on `val` (reducing in-distribution macro ECE by 6–8×); under strong geographic or taxonomic prior shift (`test_geo_4`, `test_species`), ECE rises to `0.02–0.04` and fixed `val` thresholds do not adapt to shifted class base rates (see [docs/results.md](docs/results.md)).

## Built With

PyTorch, `timm`, `open_clip`, Hydra, MLflow, Optuna, LightGBM, Cleanlab, DuckDB, Pydantic, [inat_dataset_tools](external/inat_dataset_tools/README.md).

## References

- Data: [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) via GBIF. Individual photos carry their own licenses.
- BioCLIP / BioCLIP 2: Stevens et al., _BioCLIP: A Vision Foundation Model for the Tree of Life_ (CVPR 2024).
- CLAM: Lu et al., _Data-efficient and weakly supervised computational pathology on whole-slide images_ (Nature BME 2021).
- Attention MIL: Ilse et al., _Attention-based Deep Multiple Instance Learning_ (ICML 2018).

## License

Code is released under the [MIT License](LICENSE). Source iNaturalist photos (91.6% `CC-BY-NC-4.0`, attributed per photo in `photo_attribution.parquet`) and pretrained backbones (BioCLIP 2, DINOv3) carry their own respective licenses; the published dataset and v1 model weights are restricted to non-commercial research and educational use.

## Author

Étienne Godin, Montreal — [GitHub](https://github.com/etiennegodin)
