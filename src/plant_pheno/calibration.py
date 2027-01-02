"""Post-hoc probability calibration fitting and threshold locking.

Delegates core calibration fitting, diagnostics, and threshold selection to
``ml_eval_tools`` while keeping thin ``CLASS_ORDER``-bound Parquet helpers here.

Keeping fitting here (which uses SciPy and scikit-learn via
``ml_eval_tools[fit]``) keeps ``plant_pheno.inference.calibration`` strictly
NumPy-only for lightweight inference deployments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ml_eval_tools.calibration.fitting import (
    CalibrationMethod,
    CalibrationMetrics,
    bce_from_logits,
    compute_calibration_metrics,
    compute_ece,
    evaluate_calibration,
    fit_platt_scaling,
    fit_temperature_scaling,
)
from ml_eval_tools.calibration.fitting import (
    fit_calibration_params as _fit_calibration_params,
)
from ml_eval_tools.thresholds import find_plateau_threshold

from .config import CLASS_ORDER
from .inference.calibration import CalibrationParams

__all__ = [
    "CalibrationMethod",
    "CalibrationMetrics",
    "bce_from_logits",
    "compute_calibration_metrics",
    "compute_ece",
    "evaluate_calibration",
    "evaluate_calibration_on_parquet",
    "extract_arrays_from_parquet",
    "find_plateau_threshold",
    "fit_calibration_from_parquet",
    "fit_calibration_params",
    "fit_platt_scaling",
    "fit_temperature_scaling",
]


def extract_arrays_from_parquet(
    parquet_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(logits, labels)`` arrays in ``CLASS_ORDER`` from an eval parquet.

    Args:
        parquet_path: Path to a saved ``eval_predictions`` parquet file.

    Returns:
        Tuple ``(logits, labels)`` each of shape ``(N, len(CLASS_ORDER))``.
    """
    df = pd.read_parquet(parquet_path)
    missing = [
        col
        for c in CLASS_ORDER
        for col in (f"y_logit_{c}", f"y_true_{c}")
        if col not in df.columns
    ]
    if missing:
        raise ValueError(
            f"Parquet '{parquet_path}' is missing required columns: {missing}"
        )

    logits = np.column_stack(
        [df[f"y_logit_{c}"].to_numpy(dtype=np.float64) for c in CLASS_ORDER]
    )
    labels = np.column_stack(
        [df[f"y_true_{c}"].to_numpy(dtype=np.float64) for c in CLASS_ORDER]
    )
    if not np.all(np.isfinite(logits)):
        raise ValueError(f"Non-finite logits found in '{parquet_path}'.")
    return logits, labels


def fit_calibration_params(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    method: CalibrationMethod = "platt",
    plateau_tol: float = 0.002,
) -> CalibrationParams:
    """Fit per-class calibration parameters and locked thresholds on validation data.

    Args:
        logits: Raw validation logits of shape ``(N, len(CLASS_ORDER))``.
        labels: Binary validation labels of shape ``(N, len(CLASS_ORDER))``.
        method: ``"platt"`` (default) or ``"temperature"``.
        plateau_tol: F1 plateau tolerance for threshold selection.

    Returns:
        Fitted ``CalibrationParams`` aligned with ``CLASS_ORDER``.
    """
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.float64)
    if (
        logits_arr.ndim != 2
        or logits_arr.shape != labels_arr.shape
        or logits_arr.shape[1] != len(CLASS_ORDER)
    ):
        raise ValueError(
            f"Expected logits and labels of shape (N, {len(CLASS_ORDER)}), "
            f"got {logits_arr.shape} and {labels_arr.shape}."
        )

    base = _fit_calibration_params(
        logits_arr,
        labels_arr,
        class_names=CLASS_ORDER,
        method=method,
        plateau_tol=plateau_tol,
    )
    return CalibrationParams(
        scales=base.scales,
        biases=base.biases,
        thresholds=base.thresholds,
        method=base.method,
        class_names=base.class_names,
    )


def fit_calibration_from_parquet(
    val_parquet_path: str | Path,
    *,
    method: CalibrationMethod = "platt",
    plateau_tol: float = 0.002,
) -> CalibrationParams:
    """Fit ``CalibrationParams`` directly from a validation predictions parquet."""
    logits, labels = extract_arrays_from_parquet(val_parquet_path)
    return fit_calibration_params(
        logits,
        labels,
        method=method,
        plateau_tol=plateau_tol,
    )


def evaluate_calibration_on_parquet(
    parquet_path: str | Path,
    calibration: CalibrationParams,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Evaluate raw vs. calibrated probabilities and locked thresholds on a parquet.

    Args:
        parquet_path: Path to an evaluation predictions parquet file.
        calibration: Pre-fit ``CalibrationParams`` (fit strictly on ``val``).
        n_bins: Number of bins for ECE calculation.

    Returns:
        Dictionary containing macro and per-class raw vs. calibrated metrics.
    """
    logits, labels = extract_arrays_from_parquet(parquet_path)
    report = evaluate_calibration(logits, labels, calibration, n_bins=n_bins)
    return {"parquet": str(parquet_path), **report}
