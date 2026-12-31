from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plant_pheno.calibration import (
    compute_calibration_metrics,
    compute_ece,
    evaluate_calibration_on_parquet,
    fit_calibration_from_parquet,
    fit_calibration_params,
    fit_platt_scaling,
    fit_temperature_scaling,
)
from plant_pheno.config import CLASS_ORDER
from plant_pheno.inference.calibration import CalibrationParams, _stable_sigmoid


def _make_synthetic_dataset(
    n: int = 2000,
    seed: int = 0,
    logit_shifts: tuple[float, float, float] = (0.0, 1.2, 1.8),
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(loc=[-0.2, -1.2, -1.8], scale=1.5, size=(n, 3))
    true_probs = _stable_sigmoid(true_logits)
    labels = (rng.uniform(size=(n, 3)) < true_probs).astype(np.float64)
    shifted_logits = true_logits + np.asarray(logit_shifts, dtype=np.float64)
    return shifted_logits, labels


def _write_eval_parquet(path: Path, logits: np.ndarray, labels: np.ndarray) -> Path:
    probs = _stable_sigmoid(logits)
    data: dict[str, object] = {
        "eval_id": ["test-eval"] * len(labels),
        "gbifID": np.arange(len(labels)),
        "num_photos": np.ones(len(labels), dtype=int),
    }
    for idx, cls_name in enumerate(CLASS_ORDER):
        data[f"y_true_{cls_name}"] = labels[:, idx]
        data[f"y_logit_{cls_name}"] = logits[:, idx]
        data[f"y_prob_{cls_name}"] = probs[:, idx]
    pd.DataFrame(data).to_parquet(path, index=False)
    return path


def test_platt_scaling_undoes_pos_weight_shift():
    logits, labels = _make_synthetic_dataset(n=4000, seed=7)
    z_rare = logits[:, 2]
    y_rare = labels[:, 2]

    raw_metrics = compute_calibration_metrics(y_rare, z_rare)
    a_temp, b_temp = fit_temperature_scaling(z_rare, y_rare)
    temp_metrics = compute_calibration_metrics(y_rare, a_temp * z_rare + b_temp)
    a_platt, b_platt = fit_platt_scaling(z_rare, y_rare)
    platt_metrics = compute_calibration_metrics(y_rare, a_platt * z_rare + b_platt)

    assert a_temp > 0.0 and b_temp == 0.0
    assert a_platt > 0.0 and b_platt < -1.0
    assert platt_metrics.nll < temp_metrics.nll < raw_metrics.nll + 1e-6
    assert platt_metrics.brier < raw_metrics.brier
    assert platt_metrics.ece < raw_metrics.ece
    assert platt_metrics.mean_prob == pytest.approx(platt_metrics.prevalence, abs=1e-3)


def test_compute_ece_perfect_and_empty():
    assert compute_ece(np.array([]), np.array([])) == 0.0
    y = np.array([0, 0, 1, 1], dtype=np.float64)
    p = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    assert compute_ece(y, p) == pytest.approx(0.0)


def test_fit_calibration_from_parquet_and_evaluate(tmp_path: Path):
    val_logits, val_labels = _make_synthetic_dataset(n=1500, seed=1)
    test_logits, test_labels = _make_synthetic_dataset(n=1000, seed=2)
    val_path = _write_eval_parquet(tmp_path / "val.parquet", val_logits, val_labels)
    test_path = _write_eval_parquet(tmp_path / "test.parquet", test_logits, test_labels)

    cal = fit_calibration_from_parquet(val_path, method="platt", plateau_tol=0.002)
    assert cal.method == "platt"
    assert np.all(cal.scales > 0.0)
    assert np.all((cal.thresholds >= 0.05) & (cal.thresholds <= 0.95))

    report = evaluate_calibration_on_parquet(test_path, cal)
    assert report["n_samples"] == 1000
    assert report["macro"]["cal_brier"] < report["macro"]["raw_brier"]
    assert report["macro"]["cal_ece"] < report["macro"]["raw_ece"]


def test_fit_calibration_params_validates_shape():
    with pytest.raises(ValueError, match="Expected logits and labels"):
        fit_calibration_params(np.zeros((10, 2)), np.zeros((10, 2)))


def test_fit_calibration_cli_writes_artifacts(tmp_path: Path):
    val_logits, val_labels = _make_synthetic_dataset(n=600, seed=11)
    val_path = _write_eval_parquet(tmp_path / "val.parquet", val_logits, val_labels)
    out_path = tmp_path / "artifacts" / "run123.calibration.json"
    mirror_path = tmp_path / "checkpoints" / "run123.calibration.json"

    script = Path(__file__).resolve().parents[1] / "scripts" / "fit_calibration.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--val-parquet",
            str(val_path),
            "--output",
            str(out_path),
            "--also-write",
            str(mirror_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_path.is_file()
    assert mirror_path.is_file()
    assert "Fitted platt calibration" in proc.stdout

    loaded = CalibrationParams.from_json(out_path)
    assert loaded.method == "platt"
