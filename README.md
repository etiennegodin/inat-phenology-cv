# inat-phenology-cv

Multi-image, multi-label plant phenology classification from iNaturalist photos. Built end-to-end as a computer vision and ML engineering portfolio project—from leak-free GBIF dataset curation and hardware-aware embedding caching to OOD evaluation, statistical testing, and inference.

![In-Distribution & OOD Generalization with Paired Bootstrap Deltas](docs/figs/ood_generalization_and_delta.png)

## Highlights

- **Multi-photo observation modeling:** Predicts three independent phenology labels (**Flowering**, **Fruiting**, **Flower Budding**) from variable-length photo bags (`~1.6` photos/obs) across **106,334 observations / 173,675 reconciled photos**.
- **Strong OOD generalization over metadata:** Both vision finalists outperform a metadata-only LightGBM baseline (date, location, ecoregion, taxonomy) by **`+0.12` to `+0.18`** macro PR-AUC normalized excess on seen species and **`+0.47` to `+0.48`** on completely unseen species (`test_species`).
- **Statistically verified backbone winner:** **BioCLIP 2** (top 1 block unfrozen + CLAM-MB) significantly beats **DINOv3** (frozen + patch Cross-Attention) on **5 of 6 test splits** (`+0.028` to `+0.035`, 95% paired observer-cluster bootstrap CIs all `> 0`) and ties pooled on unseen species while keeping a **`+0.029`** lead strictly _within_ unseen species.
- **Architecture × pretraining insight:** Pairing frozen DINOv3 with patch-token Cross-Attention gains **`+0.092`** macro PR-AUC (`+0.188` on `Flower_Budding`) over CLS-token CLAM-MB, while using **3.5× fewer parameters** (`86.7M` vs `305.1M`) than BioCLIP 2.

---

## Results

We report **Macro PR-AUC Normalized Excess** — $\frac{\text{PR-AUC} - p}{1 - p}$, where `0.0` is a prevalence baseline and `1.0` is perfect — because class prevalences shift across splits (`Flower_Budding`: `13.2%`–`20.6%`; `Flowering`: `54.3%`–`69.0%`). Vision numbers are **3-seed means**; **Within-Species** columns measure ranking skill strictly inside each species (where any species-prior shortcut scores `0.0`).

| Model                             | Pooled `test` (ID) | Pooled `geo_ood` (1–4) | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --------------------------------- | -----------------: | ---------------------: | --------------------: | ----------------: | -------------------: | ------------------------: |
| Global Prior (no pixels)          |              0.000 |                  0.000 |                 0.000 |           0.000\* |              0.000\* |                   0.000\* |
| Species Prior (taxonomic backoff) |              0.482 |                  0.449 |                 0.125 |           0.000\* |              0.000\* |                   0.000\* |
| Metadata GBM (no pixels)          |              0.706 |                  0.606 |                 0.226 |             0.662 |                0.533 |                     0.257 |
| DINOv3 (frozen, Cross-Attn)       |              0.795 |                  0.753 |                 0.699 |             0.784 |                0.748 |                     0.638 |
| **BioCLIP 2 (1-block, CLAM-MB)**  |          **0.828** |              **0.788** |             **0.705** |         **0.815** |            **0.784** |                 **0.667** |

_\*Constant-per-species baselines have zero within-species discrimination by construction._

- **Paired observer-cluster bootstrap ($B = 1{,}000$):** BioCLIP 2 beats DINOv3 significantly on `test` (`+0.035 [+0.026, +0.046]`) and all four geographic OOD rings (`test_geo_1`–`test_geo_4`: `+0.028` to `+0.035`, all 95% CIs `> 0`), and ties pooled on `test_species` (`-0.005 [-0.021, +0.013]`).
- **Full benchmark report:** Per-split 95% CIs, per-class breakdowns, raw PR-AUC, and backbone/aggregator ablations are in [docs/results.md](docs/results.md).

---

## The Problem

Plant phenology tracks life-cycle events such as flowering and fruiting. On iNaturalist:

- An **observation** contains a variable-length bag of photos, and the decisive cue (e.g., a small flower bud) may appear in only one close-up.
- Phenophases co-occur, making the task **multi-label** (**Flowering**, **Fruiting**, **Flower Budding**).
- Labels are volunteer-contributed (`reproductiveCondition` via GBIF), introducing real-world label noise and annotator selection bias.

## Motivation

I come from VFX, where I spent 8+ years as a lookdev and lighting TD, and I'm transitioning into computer science with a focus on machine learning and computer vision. I built this project end to end to understand how real vision systems come together—not just training a model, but designing leak-free splits, debugging metrics, managing compute budgets, and shipping inference.

It started as a frozen ResNet-50 binary classifier on 736 photos to enrich [inat-obs-scorer](https://github.com/etiennegodin/inat-obs-scorer), and evolved through multi-photo bags, attention pooling, multi-label targets, sharded embedding caching, and OOD benchmarking. See [docs/project-history.md](docs/project-history.md) and [docs/lessons-learned.md](docs/lessons-learned.md) for the full arc.

---

## Dataset (`gbif_cv_pheno_v1`)

Built from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) via GBIF ([0000707-261110092616502](https://www.gbif.org/occurrence/download/0000707-261110092616502)) across northeastern North America, filtered to plant species observed in Québec. Core splits (`train`, `val`, `test`) and four geographic OOD rings (`test_geo_1`–`test_geo_4`) are **strictly observer-disjoint (`0` shared `recordedBy` with `train`)**, while `test_species` holds out **87 completely unseen species (`0` shared `speciesKey` with `train`)**. Observer caps and `7,300`-observation test split sizes were sized empirically using the Kish design effect (`DEFF`) to bound cluster-adjusted standard error (see [docs/dataset.md](docs/dataset.md)).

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

_Pre-reconciliation DuckDB counts; 31 unavailable photos across all 8 splits were dropped during download reconciliation (`173,675` reconciled photos). Full pipeline details in [docs/dataset.md](docs/dataset.md) and [docs/gbif-dataset-pipeline.md](docs/gbif-dataset-pipeline.md)._

</details>

---

## How It Works

- **Backbone:** Swappable pretrained vision encoders (**BioCLIP**, **BioCLIP 2**, **DINOv3**), with selective top-$k$ transformer block unfreezing and `.pth` checkpoint reloading.
- **Multi-photo aggregation:**
  - **CLAM-MB (MIL):** Class-specific attention branches and classifier heads sharing one backbone pass; attention weights highlight which photos in an observation drove each prediction.
  - **Patch Cross-Attention:** Combines spatial patch tokens across all photos in a bag—especially effective for frozen dense encoders like DINOv3.
- **Sharded embedding cache (`plant_pheno.cache`):** Stores full-depth CLS/patch embeddings or intermediate transformer tokens (`cache_to_layer=k`) in byte-bounded 2-byte (`bfloat16`/`float16`) memmap shards with a crash-resumable index keyed by backbone, weights, transforms, and manifest hash—making multi-seed ablations feasible on Colab L4 GPUs.
- **Outputs:** Three independent sigmoid heads trained with `pos_weight`, early-stopped on `pr_norm_excess`, with per-observation predictions logged to DuckDB + Parquet for bootstrap and calibration analysis.

More detail in [docs/architecture.md](docs/architecture.md).

---

## Installation

The project depends on the [`inat_dataset_tools`](external/inat_dataset_tools/README.md) submodule and separates lightweight inference from the training stack:

```bash
git clone --recurse-submodules https://github.com/etiennegodin/inat-phenology-cv.git
cd inat-phenology-cv

# [client] provides iNaturalist API/photo access; [sql] provides the DuckDB/SQL pipeline
pip install -e "external/inat_dataset_tools[client,sql]"

# inference only (default): load a registered model and score observations
pip install -e .

# full training, tuning, and evaluation stack
pip install -e ".[train]"

# or full dev stack (adds pytest, ruff, cleanlab, dvc, jupyterlab)
pip install -e ".[dev]"
```

Requires Python 3.11+. An [environment.yaml](environment.yaml) is provided for the `inat_cv` conda environment.

## Usage

`torch_pipe` is configured with [Hydra](https://hydra.cc/) (`env=local` / `env=colab`) and tracked in MLflow. See [configs/README.md](configs/README.md).

**Inference** (score any iNaturalist observation URL):

```bash
torch_pipe command=predict \
  predict.model_name=cv_pheno_bioclip2 \
  predict.urls=["https://www.inaturalist.ca/observations/303786110"]
```

**Caching, training, and evaluation** (`[train]`):

```bash
torch_pipe command=cache model.backbone=bioclip2 dataset.cache.enable=true
torch_pipe command=train model.backbone=bioclip2 dataset.cache.enable=true
torch_pipe command=eval eval.model_name=cv_pheno_bioclip2 eval.split=test_species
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

## Repository Layout

```text
src/plant_pheno/
├── cli.py            # torch_pipe Hydra entry point
├── cache/            # sharded 2-byte memmap embedding cache, schema, writer, re-keying
├── config/           # Hydra composition, registry, search spaces, runtime resolution
├── core/             # backbones, CLAM-MB & cross-attention models, MLflow pyfunc wrapper
├── train/            # uncached & CachedEmbeddingDataset, batch sampler, workflow, metrics
├── tune/             # Optuna objective and study resume helpers
├── inference/        # iNaturalist sync, record validation, predictor, scoring pipeline
├── data/             # DuckDB/Parquet helpers, evaluation DB, checkpoint I/O, GBIF CLI
├── infra/            # logging, seeding, MLflow helpers
├── utils/            # shared tensor, path, and git utilities
├── evaluation.py     # single-split & OOD evaluation + per-observation prediction export
├── cleanlab.py       # label-quality audit
├── register.py       # MLflow model registration
└── review.py         # label review utilities
configs/              # Hydra config groups (env, command, architecture, experiment) & GBIF YAMLs
queries/              # DuckDB SQL scripts for GBIF staging, splits, and taxonomic baselines
manifests/            # frozen split manifests (gbif_cv_pheno_v1_splits.parquet + .json)
notebooks/metrics/    # backbone comparisons, within-species PR-AUC, cluster bootstrap, Figures
results/              # exported CSV/Markdown benchmark tables, split card, and bootstrap CIs
scripts/              # HF Hub packaging, Cleanlab CV, cache re-keying, Colab setup
external/             # submodules: inat_dataset_tools and dinov3
tests/                # pytest suite (cache, checkpoints, metrics, sampler, unfreezing, GBIF, Hydra)
docs/                 # full results report, architecture, dataset, and engineering notes
```

## Documentation

- **[Benchmark Results](docs/results.md):** full baseline ladder, observer-cluster bootstrap CIs, per-class breakdowns, ablations, and split card
- [Overview](docs/overview.md): problem framing, goals, scope
- [Dataset](docs/dataset.md): GBIF v1 dataset source, filtering, splits, and statistics
- [Architecture](docs/architecture.md): model design, caching, and package organization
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

**Next:**

- Post-hoc probability calibration (Platt scaling) and locked `val` per-class operating thresholds (Issue `#5`)
- Live interactive FastAPI demo on Hugging Face Spaces (WIP on `webapp` branch, Issue `#6`)
- Future / `v2` directions: commercial-safe `CC0`/`CC-BY` dataset without the Québec species filter, non-North-America floristic OOD stress test, qualitative attention-map gallery, and distillation to a smaller inference backbone

## Limitations

- Labels are volunteer-contributed iNaturalist annotations via GBIF (`reproductiveCondition`) and carry human-level ambiguity, especially for `Flower_Budding`.
- Observations are scoped to northeastern North America (filtered to Québec plant species); generalization outside this floristic region is untested.
- **Data licensing:** `91.6%` of v1 observations carry `CC-BY-NC-4.0` licenses (`4.7%` `CC-BY-4.0`, `3.7%` `CC0-1.0`). Raw photos and v1 weights are therefore restricted to non-commercial research/portfolio use and are not redistributed publicly; a commercial-safe `v2` would filter to `CC0`/`CC-BY` only across a broader geographic scope.
- Raw probabilities are currently uncalibrated (trained with `pos_weight`); post-hoc calibration and locked `val` thresholds are queued in Issue `#5`.

## Built With

PyTorch, `timm`, `open_clip`, Hydra, MLflow, Optuna, LightGBM, Cleanlab, DuckDB, Pydantic, [inat_dataset_tools](external/inat_dataset_tools/README.md).

## References

- Data: [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) via GBIF. Individual photos carry their own licenses.
- BioCLIP / BioCLIP 2: Stevens et al., _BioCLIP: A Vision Foundation Model for the Tree of Life_ (CVPR 2024).
- CLAM: Lu et al., _Data-efficient and weakly supervised computational pathology on whole-slide images_ (Nature BME 2021).
- Attention MIL: Ilse et al., _Attention-based Deep Multiple Instance Learning_ (ICML 2018).

## License

Code is released under the [MIT License](LICENSE). Source iNaturalist photos (`91.6%` `CC-BY-NC-4.0`) and pretrained backbones (BioCLIP 2, DINOv3) carry their own respective licenses; raw photos and v1 weights are not redistributed publicly and are intended for non-commercial research and portfolio demonstration only.

## Author

Étienne Godin, Montreal — [GitHub](https://github.com/etiennegodin)
