"""Post-hoc probability calibration fitting and threshold locking.

This module contains the training/evaluation-side calibration fitting utilities
(Platt scaling, temperature scaling, plateau-centered F1 threshold selection,
and calibration diagnostics such as NLL, Brier score, and ECE).

Keeping fitting here (which uses SciPy and scikit-learn) keeps
``plant_pheno.inference.calibration`` strictly NumPy-only for lightweight
inference deployments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score, precision_score, recall_score

from .config import CLASS_ORDER
from .inference.calibration import CalibrationParams, _stable_sigmoid

CalibrationMethod = Literal["platt", "temperature"]


@dataclass(frozen=True)
class CalibrationMetrics:
    """Scalar probability calibration metrics for a single binary target."""

    nll: float
    brier: float
    ece: float
    mean_prob: float
    prevalence: float


def bce_from_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Compute numerically stable mean binary cross-entropy from raw logits.

    Args:
        logits: 1D array of pre-sigmoid logits.
        y_true: 1D array of binary ground-truth labels in ``{0, 1}``.

    Returns:
        Mean negative log-likelihood (NLL).
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins.

    Args:
        y_true: 1D array of binary ground-truth labels in ``{0, 1}``.
        y_prob: 1D array of predicted probabilities in ``[0, 1]``.
        n_bins: Number of uniform bins partitioning ``[0, 1]``.

    Returns:
        Sample-weighted average absolute gap between bin accuracy and confidence.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p, bin_edges[1:-1], right=False)
    n = len(y)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(y[mask])) - float(np.mean(p[mask]))
            )
    return float(ece)


def compute_calibration_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """Compute NLL, Brier score, ECE, and mean probability vs prevalence.

    Args:
        y_true: 1D binary ground-truth labels.
        logits: 1D logits (raw or post-calibration) corresponding to ``y_true``.
        n_bins: Number of uniform bins for ECE.

    Returns:
        ``CalibrationMetrics`` snapshot.
    """
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    p = _stable_sigmoid(z)
    return CalibrationMetrics(
        nll=bce_from_logits(z, y),
        brier=float(np.mean((p - y) ** 2)),
        ece=compute_ece(y, p, n_bins=n_bins),
        mean_prob=float(np.mean(p)),
        prevalence=float(np.mean(y)),
    )


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float]:
    """Fit 1-parameter temperature scaling ``sigmoid(logit / T)`` via NLL.

    Args:
        logits: 1D raw validation logits.
        y_true: 1D binary validation labels.

    Returns:
        Tuple ``(scale, bias)`` where ``scale = 1 / T > 0`` and ``bias = 0.0``.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    res = minimize(
        lambda params: bce_from_logits(z / params[0], y),
        x0=[1.0],
        bounds=[(1e-3, 100.0)],
        method="L-BFGS-B",
    )
    temperature = float(res.x[0])
    return 1.0 / temperature, 0.0


def fit_platt_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float]:
    """Fit 2-parameter Platt scaling ``sigmoid(scale * logit + bias)`` via NLL.

    Constrains ``scale > 0`` so the transformation is strictly monotonic and
    preserves ranking metrics (ROC-AUC and PR-AUC).

    Args:
        logits: 1D raw validation logits.
        y_true: 1D binary validation labels.

    Returns:
        Tuple ``(scale, bias)``.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    res = minimize(
        lambda params: bce_from_logits(params[0] * z + params[1], y),
        x0=[1.0, 0.0],
        bounds=[(1e-3, 100.0), (-20.0, 20.0)],
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1])


def find_plateau_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    plateau_tol: float = 0.002,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    grid_steps: int = 91,
) -> tuple[float, float, float, float, tuple[float, float]]:
    """Select an F1 decision threshold centered on the near-optimal plateau.

    Sweeps ``np.linspace(grid_min, grid_max, grid_steps)`` and takes the median
    threshold among all grid points within ``plateau_tol`` of the maximum F1.
    Setting ``plateau_tol = 0.0`` recovers exact argmax F1.

    Args:
        y_true: 1D binary ground-truth labels.
        probs: 1D calibrated probabilities.
        plateau_tol: F1 tolerance below the peak defining the plateau.
        grid_min: Minimum threshold in the sweep.
        grid_max: Maximum threshold in the sweep.
        grid_steps: Number of grid points.

    Returns:
        Tuple ``(threshold, f1, precision, recall, (plateau_lo, plateau_hi))``.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    thresholds = np.linspace(grid_min, grid_max, grid_steps)
    f1s = np.array(
        [f1_score(y, (p >= t).astype(int), zero_division=0) for t in thresholds],
        dtype=np.float64,
    )
    max_f1 = float(np.max(f1s))
    plateau = thresholds[f1s >= max_f1 - plateau_tol]
    selected = float(np.median(plateau))
    preds = (p >= selected).astype(int)
    return (
        selected,
        float(f1_score(y, preds, zero_division=0)),
        float(precision_score(y, preds, zero_division=0)),
        float(recall_score(y, preds, zero_division=0)),
        (float(plateau[0]), float(plateau[-1])),
    )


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
    if logits_arr.shape != labels_arr.shape or logits_arr.shape[1] != len(CLASS_ORDER):
        raise ValueError(
            f"Expected logits and labels of shape (N, {len(CLASS_ORDER)}), "
            f"got {logits_arr.shape} and {labels_arr.shape}."
        )

    scales: list[float] = []
    biases: list[float] = []
    thresholds: list[float] = []

    for idx in range(len(CLASS_ORDER)):
        z = logits_arr[:, idx]
        y = labels_arr[:, idx]
        if method == "platt":
            scale, bias = fit_platt_scaling(z, y)
        elif method == "temperature":
            scale, bias = fit_temperature_scaling(z, y)
        else:
            raise ValueError(f"Unsupported calibration method: '{method}'.")

        p_cal = _stable_sigmoid(scale * z + bias)
        thresh, *_ = find_plateau_threshold(y, p_cal, plateau_tol=plateau_tol)
        scales.append(scale)
        biases.append(bias)
        thresholds.append(thresh)

    return CalibrationParams(
        scales=np.asarray(scales, dtype=np.float64),
        biases=np.asarray(biases, dtype=np.float64),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        method=method,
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
    cal_probs, cal_preds = calibration.apply(logits)
    raw_probs = _stable_sigmoid(logits)
    raw_preds_05 = (raw_probs >= 0.5).astype(int)

    per_class: dict[str, dict[str, float]] = {}
    for idx, cls_name in enumerate(CLASS_ORDER):
        y = labels[:, idx]
        z_raw = logits[:, idx]
        z_cal = z_raw * calibration.scales[idx] + calibration.biases[idx]
        raw_m = compute_calibration_metrics(y, z_raw, n_bins=n_bins)
        cal_m = compute_calibration_metrics(y, z_cal, n_bins=n_bins)
        per_class[cls_name] = {
            "raw_nll": raw_m.nll,
            "cal_nll": cal_m.nll,
            "raw_brier": raw_m.brier,
            "cal_brier": cal_m.brier,
            "raw_ece": raw_m.ece,
            "cal_ece": cal_m.ece,
            "raw_f1_05": float(f1_score(y, raw_preds_05[:, idx], zero_division=0)),
            "cal_f1_locked": float(f1_score(y, cal_preds[:, idx], zero_division=0)),
            "cal_prec_locked": float(
                precision_score(y, cal_preds[:, idx], zero_division=0)
            ),
            "cal_recall_locked": float(
                recall_score(y, cal_preds[:, idx], zero_division=0)
            ),
            "prevalence": raw_m.prevalence,
            "raw_mean_prob": raw_m.mean_prob,
            "cal_mean_prob": float(np.mean(cal_probs[:, idx])),
        }

    def _macro(key: str) -> float:
        return float(np.mean([per_class[c][key] for c in CLASS_ORDER]))

    return {
        "parquet": str(parquet_path),
        "n_samples": int(len(labels)),
        "macro": {
            "raw_nll": _macro("raw_nll"),
            "cal_nll": _macro("cal_nll"),
            "raw_brier": _macro("raw_brier"),
            "cal_brier": _macro("cal_brier"),
            "raw_ece": _macro("raw_ece"),
            "cal_ece": _macro("cal_ece"),
            "raw_f1_05": _macro("raw_f1_05"),
            "cal_f1_locked": _macro("cal_f1_locked"),
        },
        "per_class": per_class,
    }
