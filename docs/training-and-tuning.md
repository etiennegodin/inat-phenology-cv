# Training and tuning

Training is a repeatable experiment loop: compose a run from config, train and evaluate, then compare the tracked outputs against other runs.

## Commands

```bash
torch_pipe command=cache
torch_pipe command=train
torch_pipe -m command=train architecture=mil_pooling,cross_attention   # multi-run comparison

torch_pipe command=tune
torch_pipe command=tune tune.search_space=coarse
torch_pipe command=tune tune.resume=True resume_name=mlflow_experiment_name

torch_pipe experiment=unfreeze                                         # named preset
torch_pipe experiment=cache_test
```

Other commands (`cleanlab`, `eval`, `list`, `options`, `predict`, `status`, `test`) are listed in `configs/command/`. Experiment presets (`baseline`, `cache_test`, `smoke_test`, `unfreeze`) live in `configs/experiment/`.

## Training loop

- Multi-label objective with per-class loss and per-class metric logging
- Variable-size observation bags, batched by `max_images` rather than by observation count
- Checkpointing and resume
- Seeding for determinism, and three seeds as my standard for judging variance
- Mixed precision where the hardware allows
- Optional progressive unfreezing

## Cached embeddings

Set `dataset.cache.enable=true` to cache backbone features before training (or run `torch_pipe command=cache` ahead of time). The `plant_pheno.cache` package writes byte-bounded 2-byte (`bfloat16`/`float16`) binary memmap shards (`shard_00000.bin`, …, rolling over at `dataset.cache.shard_max_bytes`, default 2 GB) under `{paths.data_root}/cached_embeddings/{backbone}/{model_kind}/to_layer_{layer_tag}/{cache_key}/`, together with a crash-resumable `index.jsonl` compacted to `index.parquet` and a `manifest.json` (`schema_version="memmap_v1"`). `CachedEmbeddingDataset` maps shards lazily and supports global shuffling across shards every epoch.

- **Partial token caching (`dataset.cache.cache_to_layer=k`):** leaves the final `k` transformer blocks out of the cache so those blocks run on cached intermediate tokens during training (`model_kind="tokens"`). For a 12-block backbone, `cache_to_layer=1` caches the state after blocks 1–11 and runs block 12 followed by the configured MIL or cross-attention head. For non-progressive cached runs, `to_layer` from the cache manifest is the single source of truth and all `to_layer` uncached tail blocks are automatically unfrozen. When `train.progressive_unfreezing.enabled=true`, `train.progressive_unfreezing.starting_block` (default `0`, must be `<= cache_to_layer`) controls how many tail blocks start unfrozen before progressive stages kick in. Uncached runs (`dataset.cache.enable=false`) without progressive unfreezing start with the backbone frozen. With `cache_to_layer=0`, the full backbone output is cached (`"cls"` or `"patches"`) and training is head-only. Partial token caching is supported for BioCLIP, BioCLIP 2, and DINOv3 transformer backbones; EfficientNet supports only full-depth caching.
- **Split-aware multi-view caching (`dataset.cache.cache_views`):** `val` and `test` splits always use deterministic `val_transform` (1 view). When `cache_views > 1`, `train` caches multiple augmented views via `train_transform` and samples randomly among them during training.
- **Cache invalidation & re-keying:** `cache_key` hashes schema version, backbone, weights hash, preprocessing signature, `to_layer`, `views`, `model_kind`, `dtype_name`, `dataset.name`, and split Parquet hashes (independent of `test` subsampling). If a cache-format validation error is reported, set `dataset.cache.force_recache=true` and rerun. Non-DINOv3 caches built under older weights-hash schemes can be migrated in place without recomputing embeddings using `scripts/rekey_cached_embeddings.py`.

### Reusing a tuned backbone from a checkpoint

After fine-tuning tail blocks (for example with `cache_to_layer=1`), you can
extract and lock the tuned backbone from the resulting `.pth` checkpoint,
pre-cache its full-depth CLS embeddings (`cache_to_layer=0`), and continue
training or tuning only the head:

```bash
torch_pipe command=cache \
  model.backbone=<backbone> \
  model.architecture=mil_pooling \
  model.backbone_checkpoint_path=/path/to/checkpoint.pth \
  dataset.cache.enable=true \
  dataset.cache.cache_to_layer=0

torch_pipe command=train \
  model.backbone=<backbone> \
  model.architecture=mil_pooling \
  model.backbone_checkpoint_path=/path/to/checkpoint.pth \
  dataset.cache.enable=true \
  dataset.cache.cache_to_layer=0
```

- `model.backbone_checkpoint_path` accepts either a full training `.pth`
  checkpoint (extracting `backbone.encoder.*` weights and validating that the
  checkpoint backbone matches `model.backbone`) or a raw encoder `state_dict`.
  For DINOv3 backbones, it takes precedence over `model.dinov3.checkpoint_path`.
- **Prefix-aware cache keying:** when `model.backbone_checkpoint_path` is set,
  cache key resolution compares the checkpoint's cached prefix weights (all
  blocks before the final `cache_to_layer` blocks, or the full encoder when
  `cache_to_layer=0`) against the base backbone:
  - **Unchanged prefix → reuses base cache:** e.g., warm-starting a
    `cache_to_layer=2` run from a checkpoint trained with `cache_to_layer=1`
    automatically hits the existing vanilla `cache_to_layer=2` cache without
    recaching (and automatically unfreezes the 2 uncached tail blocks), because
    blocks `0 .. N-3` were frozen and remain identical to the base backbone.
    Likewise, a head-only checkpoint reuses the base `cache_to_layer=0` cache.
  - **Modified prefix → isolated prefix hash:** if any tensor in the cached
    prefix differs from the base backbone, only those prefix tensors are hashed
    (`prefix:<hash>`) into the cache key, keeping tuned caches isolated from
    pretrained caches while ignoring changes to tail blocks, head weights, or
    optimizer state.
- By default, `train` and `tune` initialize a fresh head on the newly cached
  embeddings; pass `model.warm_start_head=true` to also restore the
  attention/head weights from `model.backbone_checkpoint_path`.

## Metrics and stopping

This is where I made my most useful mistake. My early stopping watched BCE loss, which is sensitive to calibration. For Fruiting, the loss rose while the model was still ranking examples better, so the "divergence" was a metric artifact and not a training problem.

Now:

- Early stopping and the tuning objective use discrimination metrics: normalized excess PR-AUC (`pr_norm_excess`), which measures how far PR-AUC sits above the split positive rate for each class, making imbalanced classes comparable.
- **No-pixel baselines & within-species evaluation:** to separate true visual phenology skill from taxonomic/seasonal priors, held-out evaluation compares vision models against a 3-rung no-pixel ladder (Global Prior, empirical Bayes taxonomic-backoff Species Prior, and Metadata GBM), alongside **within-species `pr_norm_excess`** and **paired observer-cluster bootstrap 95% CIs**. See [results.md](results.md).
- Each class has its own staleness counter, and training stops only when every class has been stale for `patience` epochs. In other words, training continues as long as the worst-performing class is still improving.
- A `min_delta` guard ignores improvements that are just noise. Its default should come from the observed distribution of epoch-to-epoch deltas, not from a guess.
- The Optuna objective is `pr_norm_excess_macro`, the macro average across classes, computed at the reloaded best checkpoint. The pruner gets the same metric per epoch. This is separate from the per-trial patience logic on purpose.

## Progressive unfreezing

Instead of keeping the backbone frozen or fully trainable from the start, I unlock backbone blocks stage by stage when the head's training stalls. Warmup learning rates apply to newly unlocked stages, and unfreezing state is saved in checkpoints. There is regression test coverage for the pathway (`tests/test_unfreeze_pathway.py`).

**Status:** the mechanism is built and regression-tested (`tests/test_unfreeze_pathway.py`). For v1, direct top-1 block unfreezing (`cache_to_layer=1`) outperformed deeper unfreezing (`cache_to_layer=2`) on BioCLIP 2 without needing progressive schedules, so progressive unfreezing remains an optional path for future datasets.

- The unfreeze trigger rule is an open question. "All three classes stale" is risky because Flower Budding's label noise may stall it forever. A majority rule could fire early because of a saturated class. I plan to settle this with a controlled experiment.
- The stop condition and the unfreeze condition currently share one staleness array. They need independent counters.
- My first unfreezing experiment changed two things at once (`T_max` and `max_images`), which made it uninterpretable against the baseline. The next one will vary only the unfreeze toggle, with equal epochs and equal `max_images`.

## Hyperparameter search

Trials take about an hour on full data, so the budget shapes the design. Optuna support is wired for a two-stage search:

1. **Coarse screening** on a ~20% subsample to rule out clearly bad regions.
2. **Refinement** on the full dataset for the survivors.

The coarse search space covers base learning rate (1e-5 to 1e-3, log scale), head dropout, backbone learning-rate decay, attention dropout, attention width, and gated vs. ungated attention.

One thing I found while testing is that the subsample isn't a faithful, cheap proxy. A 20% run takes about half the time of a full run, not a fifth, because it needs more epochs to converge (it hit the 30-epoch cap, which full runs never do). So I treat stage 1 as a filter for bad configurations, not as a source of final values.

Runs are logged as a parent MLflow run per study with a child run per trial.
Each trial uses `seed + trial number`; the full-data retraining of the best
trial reuses that trial's derived seed.

Resuming a study uses the parent run's logged `configs.json` and
`tune_params.json` as the source of truth; the other Hydra settings supplied on
the resume command are ignored. This restores the original backbone,
architecture, initial unfreezing, training/data configuration, search space,
sampler, and trial budget. The saved experiment signature and current
search-space definition are validated before adding trials. Trial suggestions
remain per-trial Optuna values. Each resume adds up to the original `n_trials`
budget again. The `resume_name` must uniquely identify a parent run across
MLflow experiments.

## Label quality (Cleanlab)

Cleanlab's confident-learning approach flags labels that look wrong, and it needs predictions that were not trained on the example. That leads to a few rules:

- Out-of-fold predictions only. In-sample predictions are invalid because the model memorizes wrong labels.
- Audit the validation set first. My checkpoint predictions on it are already out-of-sample, so it costs nothing.
- For the training set, k-fold proxy auditing (`scripts/cleanlab_cv.py`, frozen embeddings + lightweight fold classifier) is available when curating cleaner label overlays; v1 benchmarks were evaluated on the unmodified frozen GBIF splits to keep comparisons reproducible.
- Flower Budding deserves caution, since some of the "errors" are real ambiguity. Cleanlab suggests candidates, and I decide.

Corrections are stored as an overlay keyed by observation ID.
