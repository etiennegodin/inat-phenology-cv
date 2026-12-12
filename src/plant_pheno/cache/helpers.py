from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from plant_pheno.core.backbone import LOCAL_CHECKPOINT_BACKBONES

from ..config import (  # noqa: E402
    DTYPE_MAP,
    Config,
    ModelParams,
)
from ..utils import atomic_write_json
from .schema import CachedEmbeddingSchema
from .utils import BACKBONE_WEIGHTS_NOT_APPLICABLE, compute_dataset_manifest_hash


def rekey_cached_embeddings(
    configs: Config,
    model_params: ModelParams,
    seed: int,
    source_dir: str | Path,
    *,
    dry_run: bool = True,
) -> Path:
    """Move a complete non-DINOv3 cache to its checkpoint-independent key."""
    if model_params.backbone in LOCAL_CHECKPOINT_BACKBONES:
        raise ValueError(
            "Cache re-keying is only supported for backbones that do not use "
            "the DINOv3 checkpoint."
        )

    source_path = Path(source_dir)
    if source_path.is_symlink():
        raise ValueError(
            f"Refusing to re-key a symlinked cache directory: {source_path}"
        )
    if not source_path.is_dir():
        raise FileNotFoundError(f"Cache directory does not exist: {source_path}")

    manifest_path = source_path / "manifest.json"
    index_path = source_path / "index.parquet"
    if not manifest_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(
            f"Missing manifest.json or index.parquet in '{source_path}'."
        )

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise ValueError(f"Cache manifest must be a JSON object: {manifest_path}")
    if manifest.get("complete") is not True:
        raise ValueError(f"Cache in '{source_path}' is incomplete.")

    dtype_name = manifest.get("dtype_name")
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"Unsupported cache dtype_name={dtype_name!r}.")

    dataset_params = configs.dataset_params
    manifest_weights_hash = manifest.get("weights_hash")
    preprocessing_sig = manifest.get("preprocessing_sig")
    if not isinstance(manifest_weights_hash, str) or not isinstance(
        preprocessing_sig, str
    ):
        raise ValueError(
            "Cache manifest must include string weights_hash and preprocessing_sig."
        )

    source_schema = CachedEmbeddingSchema.from_params(
        dataset_params.cache,
        model_params=model_params,
        paths=configs.paths_params,
        dataset_name=getattr(dataset_params, "name", None),
        weights_hash=manifest_weights_hash,
        preprocessing_sig=preprocessing_sig,
        dataset_manifest_hash=compute_dataset_manifest_hash(configs, seed),
        torch_dtype=DTYPE_MAP[dtype_name],
    )
    expected_fields = (
        "model_backbone",
        "to_layer",
        "views",
        "layer_tag",
        "model_kind",
        "dtype_name",
        "dataset_name",
        "data_root",
        "weights_hash",
        "preprocessing_sig",
        "dataset_manifest_hash",
        "schema_version",
        "cache_key",
    )
    for field_name in expected_fields:
        expected = getattr(source_schema, field_name)
        if manifest.get(field_name) != expected:
            raise ValueError(
                f"Cache manifest field {field_name!r} is "
                f"{manifest.get(field_name)!r}; expected {expected!r}."
            )

    paths = configs.paths_params
    expected_source = source_schema.cache_path(paths)
    if source_path.resolve() != expected_source.resolve():
        raise ValueError(
            f"Source cache must be at its canonical path '{expected_source}', "
            f"not '{source_path}'."
        )

    target_schema = replace(source_schema, weights_hash=BACKBONE_WEIGHTS_NOT_APPLICABLE)
    target_path = target_schema.cache_path(paths)
    if target_path.resolve() == source_path.resolve():
        return target_path
    if target_path.exists():
        raise FileExistsError(
            f"Target cache directory already exists: '{target_path}'. "
            "Refusing to overwrite it."
        )

    updated_manifest = {
        **manifest,
        "weights_hash": target_schema.weights_hash,
        "cache_key": target_schema.cache_key,
        "cache_dir": str(target_path),
    }

    if dry_run:
        print(
            "Cache re-key preview: %s → %s (embedding data will not be rewritten)",
            source_path,
            target_path,
        )
        return target_path

    source_path.rename(target_path)
    try:
        atomic_write_json(target_path / "manifest.json", updated_manifest)
    except OSError:
        target_path.rename(source_path)
        raise

    print("Re-keyed cache directory %s → %s", source_path, target_path)
    return target_path
