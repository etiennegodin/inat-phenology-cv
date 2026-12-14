from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.amp import autocast_mode, grad_scaler
from tqdm import tqdm

from ..config import Config, ModelParams
from ..core.backbone import (
    Backbone,
    build_backbone,
    load_backbone_weights_from_checkpoint,
    resolve_truncation_depth,
)
from ..core.device import get_device
from ..train.dataloader import build_single_dataloader
from ..train.dataset import build_full_dataset
from ..utils import cuda_cleanup
from .constants import CACHE_SCHEMA_VERSION
from .schema import CachedEmbeddingSchema
from .utils import (
    collect_dataset_split_metadata,
    compute_backbone_weights_hash,
    compute_dataset_manifest_hash,
    compute_preprocessing_signature,
)
from .writer import ShardedMemmapWriter

logger = logging.getLogger(__name__)

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = None
if dtype == torch.float16:
    scaler = grad_scaler.GradScaler()


def _encode_batch(
    backbone,
    stacked: torch.Tensor,
    device: torch.device,
    *,
    n_blocks: int | None,
    cache_to_layer: int,
    use_patches: bool,
) -> torch.Tensor:
    def _run() -> torch.Tensor:
        if cache_to_layer > 0:
            assert n_blocks is not None
            return backbone.encode_intermediate_tokens(stacked, n_blocks=n_blocks)
        if use_patches:
            return backbone.encode_patches(stacked, n_blocks=n_blocks)
        return backbone.encode(stacked, n_blocks=n_blocks)

    if device.type == "cuda":
        with autocast_mode.autocast(device_type=device.type, dtype=dtype):
            embeddings = _run()
            torch.cuda.synchronize()
            return embeddings
    return _run()


def _resolve_schema(
    configs: Config,
    model_params: ModelParams,
    seed: int,
    transforms: tuple[Any, Any] | None = None,
    torch_dtype: torch.dtype = dtype,
    base_backbone: Backbone | None = None,
) -> CachedEmbeddingSchema:
    cache_params = configs.dataset_params.cache
    return CachedEmbeddingSchema.from_params(
        cache_params,
        model_params=model_params,
        paths=configs.paths_params,
        dataset_name=getattr(configs.dataset_params, "name", None),
        weights_hash=compute_backbone_weights_hash(
            model_params.backbone,
            model_params.dinov3.checkpoint_path,
            backbone_checkpoint_path=model_params.backbone_checkpoint_path,
            to_layer=cache_params.cache_to_layer,
            base_backbone=base_backbone,
        ),
        preprocessing_sig=compute_preprocessing_signature(transforms),
        dataset_manifest_hash=compute_dataset_manifest_hash(configs, seed),
        dataset_splits=collect_dataset_split_metadata(configs),
        torch_dtype=torch_dtype,
    )


def execute(
    configs: Config,
    model_params: ModelParams,
    seed: int,
    force_recache: bool = False,
) -> Path:
    device = get_device()
    cache_params = configs.dataset_params.cache

    backbone = build_backbone(
        model_params.backbone,
        model_params.dinov3.checkpoint_path,
        device=device,
    )
    transforms = backbone.get_transforms()

    cache_schema = _resolve_schema(
        configs,
        model_params,
        seed,
        transforms=transforms,
        base_backbone=backbone,
    )
    if model_params.backbone_checkpoint_path is not None:
        load_backbone_weights_from_checkpoint(
            backbone, model_params.backbone, model_params.backbone_checkpoint_path
        )
        backbone = backbone.to(device)
    base_path = cache_schema.resolve_cache_dir(configs.paths_params)

    if force_recache and base_path.exists():
        shutil.rmtree(base_path)
        base_path.mkdir(parents=True, exist_ok=True)
        logger.info("Removed existing cache directory %s before recaching", base_path)

    total_blocks = backbone.trainable_block_count
    n_blocks = resolve_truncation_depth(
        total_blocks=total_blocks,
        to_layer=cache_params.cache_to_layer,
        backbone_name=model_params.backbone,
    )
    if cache_params.cache_to_layer > 0 and not backbone.supports_token_continuation:
        raise ValueError(
            f"Backbone '{model_params.backbone}' does not support partial token "
            "caching. Set cache_to_layer=0 or use a transformer backbone that "
            "supports token continuation."
        )

    use_patches = model_params.architecture == "cross_attention"
    if use_patches and not backbone.has_patch_support:
        raise ValueError(
            f"Architecture 'cross_attention' requires patch support, "
            f"but backbone '{model_params.backbone}' does not support it."
        )

    dataset_or_views = build_full_dataset(configs, transforms, seed=seed)
    view_datasets = (
        dataset_or_views
        if isinstance(dataset_or_views, list)
        else [(0, dataset_or_views)]
    )

    logger.info(
        f"Caching '{cache_schema.model_kind}' embeddings for "
        f"'{cache_schema.model_backbone}' "
        f"(n_blocks={n_blocks if n_blocks is not None else 'full'}, "
        f"views={cache_schema.views}, key={cache_schema.cache_key}) → {base_path}"
    )

    shard_max_bytes = getattr(cache_params, "shard_max_bytes", 2 * 1024**3)
    with ShardedMemmapWriter(
        base_path,
        schema=cache_schema,
        shard_max_bytes=shard_max_bytes,
    ) as writer:
        with torch.no_grad():
            for view_idx, ds in view_datasets:
                generator = torch.Generator().manual_seed(seed + view_idx)
                dataloader = build_single_dataloader(
                    params=configs.dataloaders_params,
                    dataset=ds,
                    generator=generator,
                    shuffle=False,
                    seed=seed + view_idx,
                )
                pbar = tqdm(
                    dataloader,
                    desc=f"Caching v{view_idx}",
                    leave=False,
                    dynamic_ncols=True,
                )
                for images, _, obs_ids in pbar:
                    pending_indices = [
                        i
                        for i, obs_id in enumerate(obs_ids)
                        if (int(obs_id), view_idx) not in writer.existing_keys
                    ]
                    if not pending_indices:
                        continue

                    pending_images = [images[i] for i in pending_indices]
                    pending_obs_ids = [int(obs_ids[i]) for i in pending_indices]

                    with cuda_cleanup():
                        device_images = [t.to(device) for t in pending_images]
                        stacked = torch.cat(device_images)
                        t0 = time.perf_counter()

                        embeddings = _encode_batch(
                            backbone,
                            stacked,
                            device,
                            n_blocks=n_blocks,
                            cache_to_layer=cache_params.cache_to_layer,
                            use_patches=use_patches,
                        )
                        t1 = time.perf_counter()

                        bag_sizes = [t.size(0) for t in device_images]
                        per_obs = torch.split(
                            embeddings.to(device="cpu", dtype=dtype), bag_sizes
                        )
                        for obs_id, emb in zip(pending_obs_ids, per_obs):
                            writer.append(obs_id=obs_id, view_idx=view_idx, tensor=emb)

                        t2 = time.perf_counter()
                        logger.debug(f"compute {t1 - t0:.1f}s  write {t2 - t1:.1f}s")
                        del device_images, stacked, embeddings, per_obs

        writer.finalize()

    return base_path


def ensure_cached_embeddings(configs: Config, model_params: ModelParams, seed) -> Path:
    """
    Checks for a complete sharded memmap cache matching the resolved cache key.
    If missing, incomplete, or force_recache=true, runs execute() to build/resume it.
    """
    cache_params = configs.dataset_params.cache

    if not cache_params.force_recache:
        device = get_device()
        backbone = build_backbone(
            model_params.backbone, model_params.dinov3.checkpoint_path, device=device
        )
        transforms = backbone.get_transforms()
        cache_schema = _resolve_schema(
            configs,
            model_params,
            seed,
            transforms=transforms,
            base_backbone=backbone,
        )
        cache_dir = cache_schema.resolve_cache_dir(configs.paths_params)
        manifest_path = cache_dir / "manifest.json"
        index_path = cache_dir / "index.parquet"
        if manifest_path.is_file() and index_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            if (
                manifest.get("complete") is True
                and manifest.get("cache_key") == cache_schema.cache_key
                and manifest.get("schema_version") == CACHE_SCHEMA_VERSION
            ):
                logger.info(f"Found complete memmap cache under {cache_dir}")
                return cache_dir
        logger.info(f"Cache missing or incomplete in {cache_dir}. Launching caching")
    else:
        logger.info("Force recaching embeddings")

    return execute(
        configs=configs,
        model_params=model_params,
        seed=seed,
        force_recache=cache_params.force_recache,
    )
