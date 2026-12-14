from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..config import CacheParams, ModelParams, PathsParams
from ..utils import dtype_to_str
from .constants import CACHE_SCHEMA_VERSION
from .utils import infer_dataset_name

logger = logging.getLogger(__name__)

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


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
    dataset_splits: dict[str, dict[str, Any]] = field(default_factory=dict)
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
        dataset_splits: dict[str, dict[str, Any]] | None = None,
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
            dataset_splits=dataset_splits or {},
        )

    def cache_path(self, paths: PathsParams) -> Path:
        return (
            Path(paths.data_root)
            / "cached_embeddings"
            / self.model_backbone
            / self.model_kind
            / f"to_layer_{self.layer_tag}"
            / self.cache_key
        )

    def resolve_cache_dir(self, paths: PathsParams) -> Path:
        base_path = self.cache_path(paths)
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
