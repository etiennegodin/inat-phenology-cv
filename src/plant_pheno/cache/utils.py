from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from ..config import Config
from ..core.backbone import (
    LOCAL_CHECKPOINT_BACKBONES,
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


def compute_backbone_weights_hash(
    backbone_name: str,
    checkpoint_path: str | None,
    backbone_checkpoint_path: str | None = None,
) -> str:
    """Fingerprint local weights for tuned checkpoints or local-checkpoint backbones."""
    if backbone_checkpoint_path:
        return compute_weights_hash(backbone_checkpoint_path)
    if backbone_name not in LOCAL_CHECKPOINT_BACKBONES:
        return BACKBONE_WEIGHTS_NOT_APPLICABLE
    return compute_weights_hash(checkpoint_path)


def compute_preprocessing_signature(transforms: tuple[Any, Any] | None) -> str:
    """Build a deterministic digest of the backbone preprocessing transforms."""
    if transforms is None:
        return "none"
    train_t, val_t = transforms
    payload = f"train={repr(train_t)}\nval={repr(val_t)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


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
