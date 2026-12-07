from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.amp import autocast_mode, grad_scaler
from tqdm import tqdm

from .config import CacheParams, Config, ModelParams, PathsParams
from .core.backbone import build_backbone, resolve_truncation_depth
from .core.device import get_device
from .train.dataloader import build_single_dataloader
from .train.dataset import build_full_dataset
from .utils import cuda_cleanup

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "memmap_v1"

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = None
if dtype == torch.float16:
    scaler = grad_scaler.GradScaler()


def dtype_to_str(t_dtype: torch.dtype) -> str:
    """Convert a supported 2-byte torch dtype to its canonical string name."""
    if t_dtype == torch.bfloat16:
        return "bfloat16"
    if t_dtype == torch.float16:
        return "float16"
    raise ValueError(f"Unsupported cache dtype: {t_dtype}")


def infer_dataset_name(data_root: str | Path, explicit_name: str | None = None) -> str:
    """Infer a human-readable dataset name from data_root unless explicitly provided."""
    if explicit_name:
        return explicit_name
    path = Path(data_root)
    if path.name == "exports" and path.parent.name:
        return path.parent.name
    return path.name or "dataset"


def compute_weights_hash(checkpoint_path: str | None) -> str:
    """Compute a SHA-256 fingerprint for local checkpoint weights, or 'pretrained'."""
    if not checkpoint_path:
        return "pretrained"
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        return (
            f"missing:{hashlib.sha256(str(checkpoint_path).encode()).hexdigest()[:16]}"
        )
    h = hashlib.sha256()
    with ckpt.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:16]


def compute_preprocessing_signature(transforms: tuple[Any, Any] | None) -> str:
    """Build a deterministic digest of the backbone preprocessing transforms."""
    if transforms is None:
        return "none"
    train_t, val_t = transforms
    payload = f"train={repr(train_t)}\nval={repr(val_t)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_dataset_manifest_hash(configs: Config, seed: int) -> str:
    """Hash split file contents (if present)
    and subset flags to detect dataset changes."""
    dataset_params = configs.dataset_params
    data_root = Path(configs.paths_params.data_root)
    is_test = bool(getattr(configs, "test", False))
    test_frac = float(getattr(configs, "test_frac", 1.0)) if is_test else 1.0

    h = hashlib.sha256()
    h.update(
        f"test={is_test}|test_frac={test_frac}|seed={seed if is_test else 0}\n".encode()
    )
    for split_attr in ("train_split", "val_split", "test_split"):
        split_name = getattr(dataset_params, split_attr, None)
        if not split_name:
            continue
        split_path = data_root / split_name
        h.update(f"{split_attr}={split_name}:".encode())
        if split_path.is_file():
            with split_path.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
        else:
            h.update(b"missing")
        h.update(b"\n")
    return h.hexdigest()[:16]


@dataclass
class CachedEmbeddingSchema:
    model_backbone: str
    to_layer: int
    views: int
    layer_tag: str
    model_kind: str
    dtype_name: str
    dataset_name: str
    data_root: str
    weights_hash: str
    preprocessing_sig: str
    dataset_manifest_hash: str
    schema_version: str = CACHE_SCHEMA_VERSION
    cache_key: str = field(init=False)
    cache_dir: Path | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        key_payload = {
            "schema_version": self.schema_version,
            "model_backbone": self.model_backbone,
            "to_layer": self.to_layer,
            "views": self.views,
            "model_kind": self.model_kind,
            "dtype_name": self.dtype_name,
            "dataset_name": self.dataset_name,
            "weights_hash": self.weights_hash,
            "preprocessing_sig": self.preprocessing_sig,
            "dataset_manifest_hash": self.dataset_manifest_hash,
        }
        canonical = json.dumps(key_payload, sort_keys=True, separators=(",", ":"))
        self.cache_key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_params(
        cls,
        cache_params: CacheParams,
        model_params: ModelParams,
        *,
        paths: PathsParams | None = None,
        dataset_name: str | None = None,
        weights_hash: str = "pretrained",
        preprocessing_sig: str = "none",
        dataset_manifest_hash: str = "unknown",
        torch_dtype: torch.dtype = dtype,
    ) -> CachedEmbeddingSchema:
        to_layer = cache_params.cache_to_layer
        views = cache_params.cache_views
        if to_layer > 0:
            model_kind = "tokens"
        elif model_params.architecture == "cross_attention":
            model_kind = "patches"
        else:
            model_kind = "cls"

        data_root_str = str(paths.data_root) if paths is not None else ""
        resolved_dataset = infer_dataset_name(data_root_str, explicit_name=dataset_name)
        return cls(
            model_backbone=model_params.backbone,
            to_layer=to_layer,
            views=views,
            layer_tag=str(to_layer) if to_layer > 0 else "full",
            model_kind=model_kind,
            dtype_name=dtype_to_str(torch_dtype),
            dataset_name=resolved_dataset,
            data_root=data_root_str,
            weights_hash=weights_hash,
            preprocessing_sig=preprocessing_sig,
            dataset_manifest_hash=dataset_manifest_hash,
        )

    def resolve_cache_dir(self, paths: PathsParams) -> Path:
        base_path = (
            Path(paths.data_root)
            / "cached_embeddings"
            / self.model_backbone
            / self.model_kind
            / f"to_layer_{self.layer_tag}"
            / self.cache_key
        )
        base_path.mkdir(parents=True, exist_ok=True)
        self.cache_dir = base_path
        return base_path

    def to_manifest_dict(
        self,
        *,
        token_shape: list[int],
        shard_max_bytes: int,
        num_shards: int,
        total_observations: int,
        total_images: int,
        complete: bool,
    ) -> dict[str, Any]:
        return {
            **asdict(self),
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
            "token_shape": token_shape,
            "shard_max_bytes": shard_max_bytes,
            "num_shards": num_shards,
            "total_observations": total_observations,
            "total_images": total_images,
            "complete": complete,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


class ShardedMemmapWriter:
    """Appends 2-byte (bfloat16/float16) tensors to byte-bounded binary shards
    and maintains a crash-resumable index."""

    def __init__(
        self,
        cache_dir: Path,
        schema: CachedEmbeddingSchema,
        shard_max_bytes: int = 2 * 1024**3,
        flush_every: int = 64,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.schema = schema
        self.torch_dtype = DTYPE_MAP[schema.dtype_name]
        self.shard_max_bytes = max(1, int(shard_max_bytes))
        self.flush_every = max(1, int(flush_every))

        self.manifest_path = self.cache_dir / "manifest.json"
        self.jsonl_path = self.cache_dir / "index.jsonl"
        self.parquet_path = self.cache_dir / "index.parquet"

        self.existing_keys: set[tuple[int, int]] = set()
        self.token_shape: list[int] | None = None
        self.shard_id: int = 0
        self.row_offset: int = 0
        self.current_shard_bytes: int = 0
        self.total_images: int = 0
        self._pending_records: list[str] = []
        self._shard_file = None

        self._recover_existing_state()
        _atomic_write_json(
            self.manifest_path,
            self.schema.to_manifest_dict(
                token_shape=self.token_shape or [],
                shard_max_bytes=self.shard_max_bytes,
                num_shards=self.shard_id + 1,
                total_observations=len(self.existing_keys),
                total_images=self.total_images,
                complete=False,
            ),
        )

    def _shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{shard_id:05d}.bin"

    def _recover_existing_state(self) -> None:
        if self.manifest_path.is_file():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("token_shape"):
                self.token_shape = list(prev["token_shape"])

        records: list[dict[str, Any]] = []
        if self.jsonl_path.is_file():
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        break
        elif self.parquet_path.is_file():
            df = pd.read_parquet(self.parquet_path)
            records = df.to_dict(orient="records")
            with self.jsonl_path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")

        if records:
            for rec in records:
                self.existing_keys.add((int(rec["obs_id"]), int(rec["view_idx"])))
                self.total_images += int(rec["n_images"])
            last = records[-1]
            self.shard_id = int(last["shard_id"])
            self.row_offset = int(last["row_offset"]) + int(last["n_images"])
            shard_p = self._shard_path(self.shard_id)
            if shard_p.is_file():
                self.current_shard_bytes = shard_p.stat().st_size

    def _open_shard(self) -> None:
        if self._shard_file is None:
            shard_p = self._shard_path(self.shard_id)
            self._shard_file = shard_p.open("ab")

    def _close_shard(self) -> None:
        if self._shard_file is not None:
            self._shard_file.flush()
            self._shard_file.close()
            self._shard_file = None

    def flush(self) -> None:
        if self._shard_file is not None:
            self._shard_file.flush()
        if self._pending_records:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.writelines(self._pending_records)
            self._pending_records.clear()

    def append(self, obs_id: int, view_idx: int, tensor: torch.Tensor) -> None:
        key = (int(obs_id), int(view_idx))
        if key in self.existing_keys:
            return

        if tensor.ndim < 2:
            raise ValueError(
                f"Expected tensor with >=2 dims, got shape {tuple(tensor.shape)}"
            )
        t_shape = list(tensor.shape[1:])
        if self.token_shape is None:
            self.token_shape = t_shape
        elif self.token_shape != t_shape:
            raise ValueError(
                f"Inconsistent token shape {t_shape}; expected {self.token_shape}"
            )

        arr = (
            tensor.detach()
            .to(device="cpu", dtype=self.torch_dtype)
            .contiguous()
            .view(torch.uint16)
            .numpy()
        )
        raw_bytes = arr.tobytes()
        nbytes = len(raw_bytes)
        n_images = int(arr.shape[0])

        if (
            self.current_shard_bytes > 0
            and self.current_shard_bytes + nbytes > self.shard_max_bytes
        ):
            self.flush()
            self._close_shard()
            self.shard_id += 1
            self.row_offset = 0
            self.current_shard_bytes = 0

        self._open_shard()
        assert self._shard_file is not None
        self._shard_file.write(raw_bytes)

        record = {
            "obs_id": int(obs_id),
            "view_idx": int(view_idx),
            "shard_id": self.shard_id,
            "row_offset": self.row_offset,
            "n_images": n_images,
        }
        self._pending_records.append(json.dumps(record) + "\n")
        self.existing_keys.add(key)
        self.row_offset += n_images
        self.current_shard_bytes += nbytes
        self.total_images += n_images

        if len(self._pending_records) >= self.flush_every:
            self.flush()

    def finalize(self) -> None:
        self.flush()
        self._close_shard()

        records: list[dict[str, Any]] = []
        if self.jsonl_path.is_file():
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

        df = pd.DataFrame(
            records,
            columns=["obs_id", "view_idx", "shard_id", "row_offset", "n_images"],
        )
        if not df.empty:
            df = df.astype(
                {
                    "obs_id": "int64",
                    "view_idx": "int32",
                    "shard_id": "int32",
                    "row_offset": "int64",
                    "n_images": "int32",
                }
            )
        tmp_pq = self.parquet_path.with_name(f"{self.parquet_path.name}.tmp")
        df.to_parquet(tmp_pq, index=False)
        os.replace(tmp_pq, self.parquet_path)

        num_shards = self.shard_id + 1 if records else 0
        _atomic_write_json(
            self.manifest_path,
            self.schema.to_manifest_dict(
                token_shape=self.token_shape or [],
                shard_max_bytes=self.shard_max_bytes,
                num_shards=num_shards,
                total_observations=len(self.existing_keys),
                total_images=self.total_images,
                complete=True,
            ),
        )

    def __enter__(self) -> ShardedMemmapWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.flush()
        self._close_shard()


def _resolve_schema(
    configs: Config,
    model_params: ModelParams,
    seed: int,
    transforms: tuple[Any, Any] | None = None,
) -> CachedEmbeddingSchema:
    cache_params = configs.dataset_params.cache
    return CachedEmbeddingSchema.from_params(
        cache_params,
        model_params=model_params,
        paths=configs.paths_params,
        dataset_name=getattr(configs.dataset_params, "name", None),
        weights_hash=compute_weights_hash(model_params.dinov3.checkpoint_path),
        preprocessing_sig=compute_preprocessing_signature(transforms),
        dataset_manifest_hash=compute_dataset_manifest_hash(configs, seed),
        torch_dtype=dtype,
    )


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


def execute(
    configs: Config,
    model_params: ModelParams,
    seed: int,
    force_recache: bool = False,
) -> Path:
    device = get_device()
    cache_params = configs.dataset_params.cache

    backbone = build_backbone(
        model_params.backbone, model_params.dinov3.checkpoint_path, device=device
    )
    transforms = backbone.get_transforms()

    cache_schema = _resolve_schema(configs, model_params, seed, transforms=transforms)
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

    dataloader_params = replace(
        configs.dataloaders_params,
        num_workers=0,
        persistent_workers=False,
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
                    params=dataloader_params,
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
            configs, model_params, seed, transforms=transforms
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
