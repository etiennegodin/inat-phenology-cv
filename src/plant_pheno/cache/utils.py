from __future__ import annotations

import hashlib
import logging
from itertools import chain
from pathlib import Path
from typing import Any

import torch

from ..config import Config
from ..core.backbone import (
    LOCAL_CHECKPOINT_BACKBONES,
    Backbone,
    resolve_checkpoint_backbone_state_dict,
)
from .constants import BACKBONE_WEIGHTS_NOT_APPLICABLE

logger = logging.getLogger(__name__)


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


def get_prefix_param_keys(backbone: Backbone, to_layer: int) -> list[str]:
    """Return sorted state_dict keys belonging to the cached prefix for ``to_layer``."""
    if to_layer < 0:
        raise ValueError(f"to_layer must be >= 0; got {to_layer}.")
    if to_layer == 0:
        return sorted(backbone.state_dict().keys())

    blocks = backbone.get_trainable_blocks()
    tail_blocks = blocks[-to_layer:] if to_layer < len(blocks) else blocks
    excluded_ids = {
        id(t) for blk in tail_blocks for t in chain(blk.parameters(), blk.buffers())
    }
    return sorted(
        name
        for name, tensor in chain(backbone.named_parameters(), backbone.named_buffers())
        if id(tensor) not in excluded_ids
    )


def _compute_prefix_weights_hash(
    base_backbone: Backbone,
    backbone_name: str,
    checkpoint_path: str,
    to_layer: int,
    base_hash: str,
) -> str:
    """Reuse ``base_hash`` when cached prefix weights match
    ``base_backbone``, else hash prefix tensors."""
    ckpt_sd = resolve_checkpoint_backbone_state_dict(backbone_name, checkpoint_path)
    prefix_keys = get_prefix_param_keys(base_backbone, to_layer)
    base_sd = base_backbone.state_dict()

    matches_base = True
    for key in prefix_keys:
        if key not in ckpt_sd:
            matches_base = False
            break
        base_t = base_sd[key].detach().cpu()
        ckpt_t = ckpt_sd[key].detach().cpu()
        if base_t.shape != ckpt_t.shape or base_t.dtype != ckpt_t.dtype:
            matches_base = False
            break
        if not torch.equal(base_t, ckpt_t):
            matches_base = False
            break

    if matches_base:
        return base_hash

    h = hashlib.sha256()
    for key in prefix_keys:
        if key not in ckpt_sd:
            continue
        h.update(key.encode("utf-8"))
        tensor = ckpt_sd[key].detach().cpu().contiguous()
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return f"prefix:{h.hexdigest()[:16]}"


def compute_backbone_weights_hash(
    backbone_name: str,
    checkpoint_path: str | None,
    backbone_checkpoint_path: str | None = None,
    *,
    to_layer: int = 0,
    base_backbone: Backbone | None = None,
) -> str:
    """Fingerprint local weights for tuned checkpoints or local-checkpoint backbones."""
    base_hash = (
        BACKBONE_WEIGHTS_NOT_APPLICABLE
        if backbone_name not in LOCAL_CHECKPOINT_BACKBONES
        else compute_weights_hash(checkpoint_path)
    )
    if not backbone_checkpoint_path:
        return base_hash
    if base_backbone is None or not Path(backbone_checkpoint_path).is_file():
        return compute_weights_hash(backbone_checkpoint_path)
    return _compute_prefix_weights_hash(
        base_backbone=base_backbone,
        backbone_name=backbone_name,
        checkpoint_path=backbone_checkpoint_path,
        to_layer=to_layer,
        base_hash=base_hash,
    )


def compute_preprocessing_signature(transforms: tuple[Any, Any] | None) -> str:
    """Build a deterministic digest of the backbone preprocessing transforms."""
    if transforms is None:
        return "none"
    train_t, val_t = transforms
    payload = f"train={repr(train_t)}\nval={repr(val_t)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _split_filename(split_name: str) -> str:
    """Normalize a split name or filename to its `.parquet` filename."""
    return split_name if split_name.endswith(".parquet") else f"{split_name}.parquet"


def compute_dataset_manifest_hash(configs: Config, seed: int) -> str:
    """Hash split files, independent of test-only subsampling and its seed."""
    del (
        seed
    )  # Retain the parameter for callers; sampling does not affect cache identity.
    dataset_params = configs.dataset_params
    data_root = Path(configs.paths_params.data_root)

    h = hashlib.sha256()
    # Keep the canonical full-dataset identity used by existing non-test caches.
    h.update(b"test=False|test_frac=1.0|seed=0\n")
    for split_attr in ("train_split", "val_split", "test_split"):
        split_name = getattr(dataset_params, split_attr, None)
        if not split_name:
            continue
        split_file = _split_filename(split_name)
        split_path = data_root / split_file
        h.update(f"{split_attr}={split_file}:".encode())
        if split_path.is_file():
            with split_path.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
        else:
            h.update(b"missing")
        h.update(b"\n")
    return h.hexdigest()[:16]


def collect_dataset_split_metadata(configs: Config) -> dict[str, dict[str, Any]]:
    """Collect split filenames, sizes, and SHA-256 digests for manifest traceability."""
    dataset_params = configs.dataset_params
    data_root = Path(configs.paths_params.data_root)
    splits: dict[str, dict[str, Any]] = {}

    for split_attr in ("train_split", "val_split", "test_split"):
        split_name = getattr(dataset_params, split_attr, None)
        if not split_name:
            continue
        split_file = _split_filename(split_name)
        split_path = data_root / split_file
        if split_path.is_file():
            h = hashlib.sha256()
            with split_path.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
            splits[split_attr] = {
                "path": split_file,
                "sha256": h.hexdigest()[:16],
                "size_bytes": split_path.stat().st_size,
            }
        else:
            splits[split_attr] = {
                "path": split_file,
                "sha256": "missing",
                "size_bytes": None,
            }
    return splits
