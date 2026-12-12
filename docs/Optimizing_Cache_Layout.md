Here is a self-contained summary you can paste into another conversation:

---

### Context: Embedding Cache Redesign (`inat-phenology-cv`)

We replaced the batch-coupled `.pt` embedding cache with a **sharded 2-byte memmap + index** layout to decouple disk storage from caching batch size, avoid loading full token caches into RAM, support crash-resumable caching, and invalidate automatically on any config/data/weight change.

#### 1. Config & Dataset Provenance
- **[src/plant_pheno/config/params.py](file:///home/etienne/projects/inat-phenology-cv/src/plant_pheno/config/params.py#L340-L360)** & **[configs/config.yaml](file:///home/etienne/projects/inat-phenology-cv/configs/config.yaml#L23-L37)**:
  - Added `CacheParams.shard_max_bytes: int = 2 * 1024**3` (2 GB default shard rollover limit).
  - Added `DatasetParams.name: str | None = None` (optional override; otherwise `infer_dataset_name()` infers the name from `paths.data_root`, e.g. `"gbif_cv_pheno"` from `.../datasets/gbif_cv_pheno/exports`).
  - `configs/env/colab.yaml` was left unchanged (`data_root` still points to `/content/data` until updated).

#### 2. Cache Key, `manifest.json`, and `ShardedMemmapWriter`
- **[src/plant_pheno/cache.py](file:///home/etienne/projects/inat-phenology-cv/src/plant_pheno/cache.py)**:
  - **Directory layout:** `{paths.data_root}/cached_embeddings/{backbone}/{model_kind}/to_layer_{layer_tag}/{cache_key}/`
    - `model_kind` is `"tokens"` whenever `cache_to_layer > 0` (shared across `mil_pooling` and `cross_attention`), else `"cls"` or `"patches"`.
    - `cache_key` is a 16-char SHA-256 over `schema_version` (`"memmap_v1"`), `model_backbone`, `weights_hash` (DINOv3 checkpoint SHA-256 or missing-path marker; `"pretrained"` when unset; `"not_applicable"` for other backbones), `preprocessing_sig` (`repr` of `(train_transform, val_transform)`), `to_layer`, `model_kind`, `dtype_name` (`"bfloat16"` or `"float16"`), `views` (`cache_views`), `dataset_name`, and `dataset_manifest_hash` (SHA-256 of split `.parquet` files).
  - **`ShardedMemmapWriter`:**
    - Stores `bfloat16` or `float16` tensors as raw 2-byte `uint16` arrays (`tensor.view(torch.uint16).numpy()`) in `shard_00000.bin`, `shard_00001.bin`, … rolling over at `shard_max_bytes`.
    - Appends `(obs_id, view_idx, shard_id, row_offset, n_images)` to `index.jsonl` for crash-resumable caching (`existing_keys` skips already-cached `(obs_id, view_idx)` pairs on restart).
    - `finalize()` compacts `index.jsonl` → `index.parquet` and atomically writes `manifest.json` with `complete: true`, `token_shape`, `dtype_name`, `num_shards`, `total_observations`, and `total_images`.
  - `ensure_cached_embeddings()` checks `manifest.json` (`complete == True`, matching `cache_key` and `schema_version == "memmap_v1"`) and `index.parquet` before skipping `execute()`.

#### 3. Split-Aware Transforms & `cache_views`
- **[src/plant_pheno/train/dataset.py](file:///home/etienne/projects/inat-phenology-cv/src/plant_pheno/train/dataset.py#L238-L282)**:
  - `build_full_dataset()` now returns `list[tuple[int, UncachedPhenologyDataset]]` (`[(view_idx, dataset), ...]`) and passes `cache_images=False` to `_prepare_build_dataset()`.
  - `val` and `test` splits always use deterministic `val_transform` (1 view, `view_idx=0`).
  - `train` uses `val_transform` (`view_idx=0`) when `cache_views <= 1`, or `cache_views` passes of `train_transform` (`view_idx=0..cache_views-1`) when `cache_views > 1`.

#### 4. Random-Access `CachedEmbeddingDataset`
- **[src/plant_pheno/train/dataset.py](file:///home/etienne/projects/inat-phenology-cv/src/plant_pheno/train/dataset.py#L345-L530)**:
  - Replaced full-RAM `.pt` loading with `CachedEmbeddingDataset`, which validates `manifest.json`, loads `index.parquet` once (shared across `train_set`/`val_set`/`test_set` via `shared_cache`), and opens shard files lazily as read-only `np.memmap(..., dtype=np.uint16, mode="r")`.
  - `__getitem__` slices `[row_offset : row_offset + n_images]`, copies only that bag's slice, and views it as `torch.bfloat16`/`torch.float16`.
  - `build_cached_datasets()` sets `random_view=True` on `train_set` (samples among cached views when `cache_views > 1`) and `random_view=False` on `val_set`/`test_set` (always `view_idx=0`).
  - `self.bag_sizes` is populated from `index.parquet`, so `MaxImagesBatchSampler` continues to shuffle observations globally across all shards every epoch.

#### 5. Verification
- Updated [tests/test_cached_embedding_pipeline.py](file:///home/etienne/projects/inat-phenology-cv/tests/test_cached_embedding_pipeline.py) and ran `/home/etienne/miniconda3/envs/inat_cv/bin/pytest tests/test_cached_embedding_pipeline.py tests/test_hydra_config.py` → **30 passed** (18 cache pipeline tests + 12 Hydra config tests).
