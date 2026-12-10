from __future__ import annotations

import gc
import importlib
import json
import pprint
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd
import torch
from torch import Tensor, cuda, device, nn

if TYPE_CHECKING:
    from ..train.dataset import CacheDataset, DatasetParams, PhenologyDataset


import logging
import os
import subprocess

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def dtype_to_str(t_dtype: torch.dtype) -> str:
    """Convert a supported 2-byte torch dtype to its canonical string name."""
    if t_dtype == torch.bfloat16:
        return "bfloat16"
    if t_dtype == torch.float16:
        return "float16"
    raise ValueError(f"Unsupported cache dtype: {t_dtype}")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


@contextmanager
def cuda_cleanup(verbose=False):
    """Context manager with optional memory monitoring."""
    if verbose and cuda.is_available():
        before = cuda.memory_allocated() / 1e9

    try:
        yield
    finally:
        if cuda.is_available():
            cuda.empty_cache()
        gc.collect()

        if verbose and cuda.is_available():
            after = cuda.memory_allocated() / 1e9
            print(f"GPU memory: {before:.2f}GB → {after:.2f}GB")


def df_img_to_path(
    df: pd.DataFrame,
    img_dir: str,
    id_column: str = "observation_id",
    photo_id_column: str = "photo_id",
    column_name: str = "path",
) -> pd.DataFrame:
    """Formats photo_paths and groups per observation id"""
    df[column_name] = img_dir + "/" + df[photo_id_column].astype(str) + ".jpg"
    df_out = df.sort_values(by=[id_column, photo_id_column]).reset_index(drop=True)
    logger.debug(df_out)
    return df_out


def save_log():
    import mlflow

    if mlflow.active_run():
        mlflow.log_artifact(str(Path.cwd() / "log.log"))


def get_current_git_branch():
    try:
        # Runs the git command and decodes the byte output to a string
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
        return branch
    except subprocess.CalledProcessError:
        return "Not a git repository or Git is not installed."


def get_git_hash(short=False):
    """
    Retrieves the current Git commit hash using subprocess.

    Args:
        short (bool): If True, returns the shortened 7-character hash.

    Returns:
        str: The Git commit hash.
    """
    command = (
        ["git", "rev-parse", "--short", "HEAD"]
        if short
        else ["git", "rev-parse", "HEAD"]
    )
    try:
        # Use check_output for simple command execution and error checking
        result = subprocess.check_output(command, stderr=subprocess.PIPE, text=True)
        return result.strip()
    except subprocess.CalledProcessError as e:
        print(f"Error getting git hash: {e.stderr}")
        return "UNKNOWN"
    except FileNotFoundError:
        print("Git executable not found. Make sure Git is installed and in your PATH.")
        return "UNKNOWN"


def format_dict(d: dict) -> str:
    return pprint.pformat(d, indent=4)


def unfreeze(block: nn.Module):
    count = 0
    for p in block.parameters(recurse=True):
        p.requires_grad = True
        count += p.numel()
    logger.debug(f"Unfreezed {count}")


def get_pos_weights(
    train: PhenologyDataset | CacheDataset, params: DatasetParams, device: device
) -> Tensor:
    df = train.df
    total = np.array([df.shape[0], df.shape[0], df.shape[0]])
    label_pos = np.sum(df[params.label_col].tolist(), axis=0)
    label_neg = np.subtract(total, label_pos)
    return Tensor(np.divide(label_neg, label_pos)).to(device)


def get_pos_ratios(dataset):
    ratios = []
    if not hasattr(dataset, "df") or dataset.df is None:
        return []

    df = dataset.df
    labels_list = df["label"].tolist() if "label" in df.columns else []
    if not labels_list:
        return []
    labels_arr = np.array(labels_list)
    total_obs = len(labels_arr)
    pos_counts = np.sum(labels_arr, axis=0)

    for i, pos_c in enumerate(pos_counts):
        ratios.append(round(float(pos_c / total_obs), 4))
    return ratios


def clean_data(image_dir: str):
    for image_dir, dirs, files in os.walk(image_dir):
        for file in files:
            path = os.path.join(image_dir, file)
            try:
                with Image.open(path) as img:
                    img.verify()
            except Exception:
                logger.info(f"Deleting corrupted image: {path}")
                os.remove(path)


# ── HELPER: instantiate a class from the registry ──────────────────────────────


def _instantiate(registry: dict, key: str, override_params: Optional[dict] = None):
    """
    Looks up `key` in `registry`, imports the class, and returns an instance.

    WHY DYNAMIC IMPORT?
      We don't want to import xgboost, lightgbm, umap, etc. at module load time —
      users may not have all of them installed. Import only what's actually needed.

    Args:
        registry:        One of the *_REGISTRY dicts from config.py
        key:             The string key (e.g. "median", "random_forest")
        override_params: Extra params that Optuna may inject at trial time

    Returns:
        An instantiated class.
        Returns None if the registry entry is None (i.e. step is disabled).
    """
    entry = registry.get(key)
    if entry is None:
        return None  # step is disabled (e.g. reducer = "none")

    module_path, class_name, default_params = entry
    params = {**default_params, **(override_params or {})}

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**params)
