# Architecture

The system keeps model construction, experiment control and data operations apart, so I can swap a backbone or an attention variant without rewriting the training loop.

## Package layout

Everything in the main package lives under `src/plant_pheno/`, paired with the [`inat_dataset_tools`](../external/inat_dataset_tools/README.md) submodule (iNaturalist API/photo acquisition, DuckDB SQL pipelines, and generic split-manifest/snapshot helpers) and the [`ml_eval_tools`](../external/ml_eval_tools/README.md) submodule (calibration, threshold selection, classification metrics, and diagnostic plots):

| Module                                                                  | Responsibility                                                                                                                 |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `cli.py`                                                                | `torch_pipe` entry point                                                                                                       |
| `cache/`                                                                | Sharded 2-byte memmap embedding cache (`schema.py`, `writer.py`, `main.py`, `helpers.py`, `utils.py`, `constants.py`)          |
| `config/`                                                               | Hydra composition, registry-backed choices, search spaces, runtime and system resolution                                       |
| `core/`                                                                 | Backbone integration, MIL & cross-attention models, device handling, checkpoint reloading, MLflow pyfunc wrapper               |
| `train/`                                                                | Uncached & `CachedEmbeddingDataset` datasets, batch sampler, dataloader, workflow and runner, metrics, flow control, profiling |
| `tune/`                                                                 | Optuna objective and study resume utilities                                                                                    |
| `inference/`                                                            | Photo sync (via `inat_dataset_tools`), record validation, predictor, scoring pipeline                                          |
| `data/`                                                                 | DuckDB/Parquet access, evaluation DB, checkpoint persistence, GBIF split manifest/export/reconciliation (`gbif_dataset.py`)    |
| `infra/`                                                                | Logging, seeding, MLflow helpers & SOCKS patch                                                                                 |
| `utils/`                                                                | Shared tensor, path, and git utilities                                                                                         |
| `evaluation.py`, `cleanlab.py`, `review.py`, `register.py`, `status.py` | Command implementations behind the CLI                                                                                         |

Top-level repository directories outside `src/plant_pheno/`:

- `configs/` — Hydra config groups (`env`, `command`, `architecture`, `experiment`) and GBIF pipeline YAMLs
- `queries/` — DuckDB SQL scripts split into `common/` (shared Kish `DEFF` & empirical-Bayes macros, DwC-A & photo-ingest templates), `datasets/inat_pheno_107k/` (benchmark staging, splits, baselines, reporting), and `serving/` (inference schema)
- `manifests/` — Frozen split manifests (`gbif_cv_pheno_v1_splits.parquet` + `.json`)
- `notebooks/metrics/` & `results/` — Evaluation notebooks, exported benchmark CSV/Markdown tables, and bootstrap CIs
- `scripts/`, `external/`, `tests/`, `docs/` — Utility scripts, `inat_dataset_tools` + `ml_eval_tools` + `dinov3` submodules, pytest suite, and design docs

## Two install profiles

This codebase holds both the training pipeline and the inference pipeline, but they don't need the same dependencies. Both rely on `external/inat_dataset_tools` (`[client,sql]`) and `external/ml_eval_tools`. The inference side installs only the base NumPy-only `external/ml_eval_tools` package alongside `pip install -e .` (or `.[app]`) so Modal and serving deployments stay lean (no `scipy`, `scikit-learn`, or `matplotlib` required). The full training stack (training, calibration fitting, evaluation plots, tuning, label audits) installs `external/ml_eval_tools[all]` with `.[train]` (or `.[dev]`). Keeping them apart means someone who only wants predictions doesn't have to install the training dependencies.

## From config to a run

Hydra picks four things: the environment (`env`: local or Colab), the action (`command`), the model variant (`architecture`) and optional presets (`experiment`). A run then goes through these steps:

1. Compose the config and resolve runtime settings and paths.
2. Detect hardware and decide on dataset caching.
3. Build the dataset and dataloaders.
4. Build the backbone and the attention head.
5. Train with the configured optimizer, metrics and stopping rules.
6. Log metrics and artifacts to MLflow, and save checkpoints.

Having one config path for everything is what lets me compare runs fairly. Fewer one-off scripts means fewer hidden differences between experiments.

## The model

Each photo goes through a pretrained backbone. I've used BioCLIP ViT-B/16, BioCLIP 2 and DINOv3, and the backbone is swappable through config. The photo embeddings are then combined into one prediction per class by one of two aggregation strategies:

- **MIL (CLAM-MB):** the `mil_pooling` architecture. It started as plain attention-based MIL and grew into the multi-branch design below.
- **Cross-attention:** the `cross_attention` architecture, a newer alternative added alongside the DINOv3 backbone.

The details below describe the MIL (CLAM-MB) model.

- **Multi-branch attention (CLAM-MB style):** every class gets its own attention network and classifier head, so each class can focus on different photos. All branches reuse one backbone forward pass.
- **Per-class sigmoid outputs** handle the multi-label setup.
- **Gated attention** and **attention dropout** are configurable.
- **L2 normalization** of the embeddings happens before attention pooling. CLIP-style pretraining only ever trains on normalized vectors, so the raw output magnitude is unconstrained and unreliable.
- **Variable-length bags:** the model takes a list of per-observation tensors. Photos are stacked within an observation, never across observations.
- **Memory:** `max_images`, the total number of photos per forward pass, is what actually drives VRAM, not the observation batch size.

Because both aggregation strategies and several backbones sit behind config, the backbone × aggregation grid is something I can run as a controlled comparison instead of a pile of one-off scripts.

## Hardware and caching

A `HardwareProfile` reads the machine's resources for image-RAM preloading (`UncachedPhenologyDataset` vs `CachedPhenologyDataset`), while `plant_pheno.cache` handles precomputed backbone embedding caching (`CachedEmbeddingDataset`):

- **Sharded 2-byte memmap layout (`memmap_v1`):** embeddings or intermediate tokens are stored as raw `uint16` (`bfloat16`/`float16`) in byte-bounded binary shards (`shard_00000.bin`, rolling over at `dataset.cache.shard_max_bytes`, default 2 GB) rather than per-batch `.pt` files, decoupling disk layout from training batch size and enabling random-access shuffling across shards.
- **Crash-resumable indexing & deterministic cache keys:** `ShardedMemmapWriter` appends `(obs_id, view_idx, shard_id, row_offset, n_images)` to `index.jsonl`, compacts to `index.parquet`, and writes `manifest.json` keyed by a 16-char SHA-256 over schema version, backbone, weights hash, preprocessing signature, `cache_to_layer`, `cache_views`, `model_kind`, `dtype_name`, `dataset_name`, and split Parquet hashes.

## Data layer

Dataset preparation uses `inat_dataset_tools` (`sql_pipeline`, `sql_pipeline.manifest`, and `ingest`) with shared macros (`queries/common/`) and ordered DuckDB SQL scripts (`queries/datasets/inat_pheno_107k/`) in a raw → staged → features pattern, followed by deterministic split-manifest freezing and reconciled Parquet exports (`plant_pheno.data.gbif_dataset`, delegating generic manifest validation, atomic snapshot export, `EXCEPT ALL` parity checks, and SHA-256 verification to `inat_dataset_tools.sql_pipeline.manifest`). Training and evaluation read the exported Parquet splits (`train`, `val`, `test_geo_1`–`test_geo_4`, `test_species`), while `evaluation.py` logs aggregate metrics to `data/model_evaluations.duckdb` and per-observation logits/probabilities to `data/eval_predictions/` for downstream bootstrap and calibration analysis. Serving databases remain separate from training data. Label corrections are stored as an overlay keyed by observation ID rather than in-place edits.

## Separation of concerns

- Architecture lives in the model classes.
- Training strategy (freezing, optimizer parameter groups) lives in the training workflow.
- Config knows about environments, and nothing else needs to.
- Inference is a separate layer, so data sync never gets tangled into the training loop. See [inference and deployment](inference-and-deployment.md).
