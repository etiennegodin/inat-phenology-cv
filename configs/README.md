# Hydra configs

Composition, not flags: pick an `env`, `command`, and `architecture`, then override any leaf.

```bash
torch_pipe --cfg job
torch_pipe command=cache model.backbone=bioclip dataset.cache.enable=true
torch_pipe command=train model.backbone=dinov3_vitb16 train.epochs=20
torch_pipe command=tune tune.search_space=coarse tune.n_trials=20
torch_pipe command=val val.model_name=cv_inat val.model_version=1
torch_pipe command=cleanlab env=colab
torch_pipe command=options
torch_pipe -m command=train architecture=mil_pooling,cross_attention
torch_pipe experiment=unfreeze
torch_pipe experiment=cache_test
torch_pipe train.progressive_unfreezing.enabled=true train.progressive_unfreezing.patience=5
```

`command=options` lists Hydra groups and registry-backed choices, including
backbones (`bioclip`, `bioclip2`, `dinov3`, `dinov3_vitb16`, `efficientnet`),
architectures (`mil_pooling`, `cross_attention`), commands (`cache`, `cleanlab`,
`list`, `options`, `predict`, `status`, `test`, `train`, `tune`, `val`),
experiments (`baseline`, `cache_test`, `smoke_test`, `unfreeze`), Optuna search
spaces, samplers, and pruners. Registry choices are validated before command
dispatch, so unsupported values fail early. Hydra group choices such as `env`,
`command`, and `experiment` are also validated by Hydra during composition.

Progressive-only training controls are grouped under
`train.progressive_unfreezing`. They default to disabled; select
`experiment=unfreeze` or set `train.progressive_unfreezing.enabled=true` to turn
them on, and use `train.progressive_unfreezing.starting_block` (default `0`) to
control how many tail blocks start trainable.

Dataset inputs default to Parquet splits (`train.parquet`, `val.parquet`,
`test.parquet`) indexed by `dataset.idx_col=gbifID` and `dataset.photo_idx_col=photo_id`.

Embedding caching is controlled by `dataset.cache.enable`. The `cache` module
writes byte-bounded 2-byte (`bfloat16`/`float16`) binary shards (`dataset.cache.shard_max_bytes`,
default 2 GB) with a crash-resumable `index.jsonl` -> `index.parquet` index and
`manifest.json` keyed by backbone, weights hash, preprocessing signature,
`cache_to_layer`, `cache_views`, `dataset.name`, and split manifest hashes. With
`dataset.cache.cache_to_layer=k`, the cache stores intermediate tokens after the
first `N-k` transformer blocks, and non-progressive cached training runs and
unfreezes all `k` tail blocks before the head (with progressive unfreezing,
`train.progressive_unfreezing.starting_block` must be no greater than `k`).
`cache_to_layer=0` caches full-depth outputs (`cls` or `patches`) for head-only
training. Setting `dataset.cache.cache_views > 1` caches multiple augmented
views for `train` while keeping `val` and `test` deterministic (1 view).

To reuse a tuned backbone from a training `.pth` checkpoint (e.g., after
partial-unfreezing with `cache_to_layer=1`) and re-cache full-depth CLS
embeddings for head-only training or tuning:

```bash
torch_pipe command=cache model.backbone=<backbone> model.backbone_checkpoint_path=/path/to/ckpt.pth dataset.cache.enable=true dataset.cache.cache_to_layer=0
torch_pipe command=train model.backbone=<backbone> model.backbone_checkpoint_path=/path/to/ckpt.pth dataset.cache.enable=true dataset.cache.cache_to_layer=0
```

`model.backbone_checkpoint_path` works for any backbone and initializes a fresh
head by default (set `model.warm_start_head=true` to also restore head weights
from the checkpoint). Cache keying is **prefix-aware**: it compares the
checkpoint's cached prefix weights (all blocks before the final `cache_to_layer`
blocks, or the full encoder when `cache_to_layer=0`) against the base backbone.
If the prefix is unchanged—for example, warm-starting a `cache_to_layer=2` run
from a `cache_to_layer=1` checkpoint, or a `cache_to_layer=0` run from a
head-only checkpoint—it automatically reuses the existing base cache without
recaching; otherwise it hashes only the modified prefix tensors so changes to
tail blocks, head weights, or optimizer state do not bust the prefix cache.

Non-DINOv3 caches created with older weights-hash keys can be migrated in place
without recomputing embeddings via `scripts/rekey_cached_embeddings.py`.

Standalone GBIF dataset preparation and photo-ingestion configs (`configs/gbif_*.yaml`,
`configs/ingest_photos_*.yaml`) are consumed by `inat-tools` (`inat_dataset_tools`),
not `torch_pipe`; see [docs/gbif-dataset-pipeline.md](../docs/gbif-dataset-pipeline.md).

On Colab, `COLAB_GPU` selects `env=colab` unless you pass `env=` yourself.

`hydra.job.chdir` is false so relative data paths stay at the repo CWD. Resolved YAML is written under `outputs/<command>/...`.
