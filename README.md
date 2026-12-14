# inat-phenology-cv

Multi-image, multi-label plant phenology classification from iNaturalist photos. This is a portfolio and learning project: I built it end to end to understand how deep learning systems actually come together, from data and modeling to experiment tracking and inference.

<!-- TODO: add the attention heatmap figure, e.g. docs/img/attention_example.png -->
<!-- ![Attention weights over the photos of one observation](docs/img/attention_example.png) -->

## Motivation

I wanted a project where I could learn the full stack of a vision system, not just train one model. I come from VFX, where I spent 8+ years as a lookdev and lighting TD, and I'm moving into computer science with a focus on machine learning and computer vision.

It started small: a frozen ResNet-50 and a binary flowering / not-flowering classifier trained on 736 photos, at roughly 80% validation accuracy. It was meant to enrich a companion project, [inat-obs-scorer](https://github.com/etiennegodin/inat-obs-scorer).

Each version since then has been driven by something that broke or didn't make sense in the previous one: multiple photos per observation, attention-based pooling, multi-label targets, better metrics, hardware-aware caching, new backbones and aggregation strategies, a registered model for inference, and now a label audit before the next round of tuning.

The [project history](docs/project-history.md) and [lessons learned](docs/lessons-learned.md) cover that path, including the mistakes.

## The problem

Plant phenology is the timing of life-cycle events such as flowering and fruiting. iNaturalist holds a huge number of dated, geolocated plant photos, but data some challenges include:

- An **observation** usually has several photos, and the informative one may be a single close-up.
- An observation can carry **several labels at once**, for example flowering and fruiting.
- Labels come from volunteers, so some classes are genuinely ambiguous.

So the unit of prediction here is the observation, not the image. The model reads a variable-length bag of photos and predicts three independent labels: **Flowering**, **Fruiting** and **Flower Budding**.

The dataset is built from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) accessed via GBIF (download [0000707-261110092616502](https://www.gbif.org/occurrence/download/0000707-261110092616502)) across northeastern North America, filtered to 2,896 plant species observed in Québec. After quality filtering and observer capping, the frozen v1 manifest assigns **295,722 observations** across observer-disjoint core splits (**50,886** train, **11,947** validation, **7,301** test; reconciled core photo exports contain **69,981** observations and **113,151** photos) plus five challenge hold-outs: four geographic distance bands (`test_geo_1`–`test_geo_4`) and a taxonomic hold-out (`test_species`, 26 genera / 97 species). See [docs/dataset.md](docs/dataset.md) for the full breakdown.

## How it works

- **Backbone:** a pretrained vision encoder embeds every photo in the bag. I've tested BioCLIP, BioCLIP 2, DINOv3, and EfficientNet. The backbone is swappable through config, and tuned `.pth` checkpoints can also be reloaded via `model.backbone_checkpoint_path` (with optional head warm-starting).
- **Aggregation:** two strategies, also swappable.
  - **MIL (CLAM-MB):** attention-based multiple-instance learning with a separate attention branch and classifier head per class, all sharing one backbone pass. This started as plain MIL and grew into CLAM-MB.
  - **Cross-attention:** a newer alternative for combining patch tokens across the photos in a bag.
- **Embedding cache:** `plant_pheno.cache` stores full-depth CLS/patch embeddings or intermediate transformer tokens (`cache_to_layer=k`) in byte-bounded 2-byte (`bfloat16`/`float16`) memmap shards with a crash-resumable index, keyed by backbone, weights hash, preprocessing signature, and dataset manifest hash.
- **Outputs:** independent sigmoid outputs per class, with per-class thresholds computed after training.
- **Attention as an explanation:** the attention weights show which photos in an observation drove each prediction.

More detail is in [docs/architecture.md](docs/architecture.md).

## Results

**Status: in progress.** I have numbers from earlier exploratory runs, but they weren't produced on the frozen v1 GBIF splits under a controlled, comparable protocol, and I'd rather not present them as a benchmark. The comparison I'm running now is a backbone × aggregation grid on the v1 splits, with three seeds where I can afford them.

| Backbone | Aggregation | Macro PR-AUC | Flowering | Fruiting | Flower Budding |
|---|---|---|---|---|---|
| BioCLIP | MIL (CLAM-MB) | – | – | – | – |
| BioCLIP 2 | MIL (CLAM-MB) | – | – | – | – |
| DINOv3 | Cross-attention | – | – | – | – |

<!-- TODO: trim or reorder the grid to the combinations you actually run, and fill in numbers when the runs are final. -->

What I've observed from earlier runs and protocol design:

- Metric choice matters a lot. Early stopping on a calibration-sensitive metric (BCE loss) gave misleading signals, so training stops on discrimination metrics (`pr_norm_excess`).
- To separate phenological skill from species priors, evaluation is planned to replace full-group `pr_norm_excess` with **per-taxon `pr_auc_excess` using a Bayesian taxonomic hierarchy fallback** (backing off along species → genus → family → order → class → global prior when taxon support is sparse).
- Flower Budding is the hardest and rarest class (~14–15% positives in core splits), and some of its ambiguity is human-level, so I treat its metrics with caution.


## Installation

The project depends on the [`inat_dataset_tools`](external/inat_dataset_tools/README.md) submodule (providing the `inat_client` API/photo downloaders, generic DuckDB `sql_pipeline` runner, and `inat-tools` CLI) and has two install profiles for `plant_pheno`, because inference needs far less than training:

```bash
git clone --recurse-submodules https://github.com/etiennegodin/inat-phenology-cv.git
cd inat-phenology-cv

# [client] provides iNaturalist API/photo access; [sql] provides the DuckDB/SQL pipeline
pip install -e "external/inat_dataset_tools[client,sql]"

# inference only (the default): load a registered model and score observations
pip install -e .

# local browser app and API
pip install -e ".[app]"

# full stack: training, tuning, label audits
pip install -e ".[train]"

# or full dev stack (adds pytest, ruff, cleanlab, dvc, jupyterlab)
pip install -e ".[dev]"
```

Requires Python 3.11 or newer. An [environment.yaml](environment.yaml) is also provided for creating the `inat_cv` conda environment.
<!-- TODO: add any required env vars / MLflow server setup. -->

## Usage

The package installs a `torch_pipe` command, composed with [Hydra](https://hydra.cc/). Runs are tracked in MLflow, and the `env` config switches between local and Colab setups. See the [configuration guide](configs/README.md) for how the config groups compose.

**Inference** (default install): give the registered model an iNaturalist observation URL and get a prediction back.

```bash
torch_pipe command=predict

# Example
torch_pipe command=predict \
  predict.model_name=cv_pheno_bioclip \
  predict.urls=["https://www.inaturalist.ca/observations/303786110"]
```

By default, `predict` uses the latest registered version for the specified
`predict.model_name`. Set `predict.model_version=<number>` to pin a specific
version.

<!-- TODO: replace with the exact predict example, including the URL argument. -->

**Local browser app** (needs `[app]`): the app serves a small browser UI and JSON API
around the same inference pipeline. It accepts one iNaturalist observation URL at
a time and does not post annotations.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
inat-phenology-app
# Open http://127.0.0.1:8000
```

The app binds to `127.0.0.1` by default and keeps model artifacts and the inference
DuckDB on local disk. See [inference and deployment](docs/inference-and-deployment.md)
for path overrides, photo-cache limits, and hosting considerations.

**Training, caching, and experiments** (needs `[train]`):

```bash
torch_pipe command=cache model.backbone=bioclip dataset.cache.enable=true
torch_pipe command=train
torch_pipe command=tune tune.search_space=coarse
torch_pipe command=val val.model_name=cv_inat val.model_version=1
torch_pipe command=options

# compare aggregation strategies in one sweep
torch_pipe -m command=train architecture=mil_pooling,cross_attention

# named experiment preset
torch_pipe experiment=unfreeze
torch_pipe experiment=cache_test
```

**Dataset preparation & utilities** (uses `inat_dataset_tools` + `plant_pheno.data.gbif_dataset`; see [docs/gbif-dataset-pipeline.md](docs/gbif-dataset-pipeline.md)):

```bash
inat-tools sql raw --config configs/gbif_dataset_prepare.yaml
inat-tools sql stage --config configs/gbif_dataset_prepare.yaml
python -m plant_pheno.data.gbif_dataset generate \
  --db datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb \
  --manifest manifests/gbif_cv_pheno_v1_splits.parquet \
  --source-id gbif-cv-pheno-v1
```

Training expects the prepared GBIF Parquet splits and downloaded photos (or Hugging Face archive via `scripts/package_and_upload_hf.py`).

## Repository layout

```text
src/plant_pheno/
├── cli.py            # torch_pipe entry point
├── app.py            # local browser app and prediction API
├── web/              # browser UI served by the app
├── cache/            # sharded 2-byte memmap embedding cache, schema, writer, re-keying helpers
├── config/           # Hydra composition, registry, search spaces, runtime & hardware resolution
├── core/             # backbone integration, MIL & cross-attention models, device, MLflow pyfunc wrapper
├── train/            # uncached & CachedEmbeddingDataset, batch sampler, workflow, metrics, flow control, profiling
├── tune/             # Optuna objective and study resume helpers
├── inference/        # sync (via inat_dataset_tools), record validation, predictor, scoring pipeline
├── data/             # DuckDB/Parquet helpers, evaluation DB, checkpoint persistence, GBIF split/export CLI
├── infra/            # logging, seeding, MLflow helpers
├── utils/            # shared tensor, path, and git utilities
├── cleanlab.py       # label-quality audit
├── register.py       # model registration
├── review.py         # label review utilities
└── val.py            # registered-model validation evaluation
configs/              # Hydra config groups (env, command, architecture, experiment) & GBIF pipeline YAMLs
queries/              # DuckDB SQL scripts for GBIF raw/staging/splits/smoke/ingest and iNaturalist sync
manifests/            # frozen split manifests (gbif_cv_pheno_v1_splits.parquet + .json)
scripts/              # cleanlab_cv.py, package_and_upload_hf.py, rekey_cached_embeddings.py, colab network setup
external/             # submodules: inat_dataset_tools (inat_client, sql_pipeline, ingest) and dinov3
tests/                # pytest suite for cache pipeline, checkpoints, metrics, sampling, unfreezing, GBIF dataset, Hydra
docs/                 # design notes and pipeline documentation (see below)
```

## Documentation

- [Overview](docs/overview.md): problem framing, goals, scope
- [Dataset](docs/dataset.md): GBIF v1 dataset source, filtering, splits, and statistics
- [Architecture](docs/architecture.md): model design, caching, and package organization
- [Training and tuning](docs/training-and-tuning.md): metrics, stopping, caching, unfreezing, hyperparameter search, label audits
- [Inference and deployment](docs/inference-and-deployment.md): scoring, validation, persistence
- [GBIF dataset pipeline](docs/gbif-dataset-pipeline.md): versioned GBIF split manifests, DuckDB staging, photo ingest, and Parquet exports
- [Lessons learned](docs/lessons-learned.md): what went wrong and what I changed
- [Project history](docs/project-history.md): how the project got here

## Status and roadmap

Done:

- Training pipeline with CLAM-MB and cross-attention aggregation, and BioCLIP, BioCLIP 2, DINOv3, and EfficientNet backbones
- Decoupled `inat_dataset_tools` submodule (`inat_client`, `sql_pipeline`, `inat-tools` CLI)
- Versioned GBIF v1 dataset pipeline: DuckDB SQL staging, deterministic observer-disjoint `StratifiedGroupKFold` manifest, reconciled Parquet exports, and Hugging Face Hub packaging
- Sharded 2-byte memmap embedding cache (`plant_pheno.cache`) with crash-resumable indexing, split-aware multi-view caching, and tuned backbone checkpoint reloading
- A registered model that turns an iNaturalist URL into a prediction

In progress:

- Backbone × aggregation comparison on the frozen v1 splits (`train`/`val`/`test` plus geographic and taxonomic challenge sets)
- Group-aware Cleanlab label audit on the v1 pool

Planned / Next:

- Per-taxon `pr_auc_excess` evaluation metric with Bayesian taxonomic hierarchy fallback (replacing full-group baseline prevalence)
- Two-stage Optuna search on the v1 dataset
- Per-observation prediction agreement across seeds and model calibration
- Hosting inference, possibly as a small API server (undecided)
- Possibly publishing model weights on Hugging Face

On pause:

- Progressive backbone unfreezing (built, awaiting clean-label validation on v1)

## Limitations

- Labels are volunteer-contributed iNaturalist annotations via GBIF (`reproductiveCondition`) and are noisy, with annotator selection bias (only observations with an explicit reproductive condition are included).
- Observations come from northeastern North America (filtered to Québec plant species), so I make no claims beyond that geographic and taxonomic scope.
- Inference runs as a command today. It isn't a hosted service yet.
- Compute is modest (Colab L4/T4 GPUs), so training subsets and tuning budgets are designed around that.

## Built with

PyTorch, timm, open_clip, Hydra, MLflow, Optuna, Cleanlab, DuckDB, Pydantic, [inat_dataset_tools](external/inat_dataset_tools/README.md).

## Credit and references

- Photos and observations come from [iNaturalist](https://www.inaturalist.org/) open data. Individual photos carry their own licenses.
- BioCLIP: Stevens et al., *BioCLIP: A Vision Foundation Model for the Tree of Life* (CVPR 2024).
- CLAM: Lu et al., *Data-efficient and weakly supervised computational pathology on whole-slide images* (2021). This is where the multi-branch attention MIL design comes from.
- Attention-based MIL: Ilse et al., *Attention-based Deep Multiple Instance Learning* (2018).

## License

The code is released under the [MIT License](LICENSE). Datasets and pretrained weights are separate: iNaturalist photos carry their own licenses, and each backbone (BioCLIP, BioCLIP 2, DINOv3) comes with its own terms, so check those before reusing or redistributing anything.

## Author

Étienne Godin, Montreal. [GitHub](https://github.com/etiennegodin)
