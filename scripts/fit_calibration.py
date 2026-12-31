#!/usr/bin/env python3
"""Fit post-hoc calibration and locked thresholds on val logits.

Example:
    python scripts/fit_calibration.py \\
        --val-parquet data/eval_predictions/<val>.parquet \\
        --output artifacts/calibration/<run_id>.calibration.json \\
        --also-write data/checkpoints/<run_id>.calibration.json \\
        --eval-parquets data/eval_predictions/<test>*.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

from plant_pheno.calibration import (
    CalibrationMethod,
    evaluate_calibration_on_parquet,
    fit_calibration_from_parquet,
)
from plant_pheno.config import CLASS_ORDER


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Fit per-class post-hoc calibration and plateau-centered F1 thresholds "
            "strictly on a validation predictions parquet."
        )
    )
    parser.add_argument(
        "--val-parquet",
        type=Path,
        required=True,
        help="Path to the validation split eval_predictions parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the versioned calibration JSON artifact.",
    )
    parser.add_argument(
        "--also-write",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional additional destination(s) to mirror the calibration JSON "
            "(e.g., alongside a local checkpoint in data/checkpoints/)."
        ),
    )
    parser.add_argument(
        "--method",
        choices=("platt", "temperature"),
        default="platt",
        help="Calibration method to fit (default: platt).",
    )
    parser.add_argument(
        "--plateau-tol",
        type=float,
        default=0.002,
        help="F1 plateau tolerance for threshold selection (default: 0.002).",
    )
    parser.add_argument(
        "--eval-parquets",
        type=Path,
        nargs="*",
        default=[],
        help="Optional held-out/OOD parquets to evaluate with the val-locked params.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run calibration fitting, persist JSON artifact(s), and print summary."""
    args = parse_args(argv)
    method: CalibrationMethod = args.method

    calibration = fit_calibration_from_parquet(
        args.val_parquet,
        method=method,
        plateau_tol=args.plateau_tol,
    )

    destinations = [args.output, *args.also_write]
    for dest in destinations:
        calibration.to_json(dest)
        print(f"[Calibration] Wrote {dest}")

    print(
        f"\nFitted {calibration.method} calibration (plateau_tol={args.plateau_tol}):"
    )
    for idx, cls_name in enumerate(CLASS_ORDER):
        print(
            f"  {cls_name:15s} | scale={calibration.scales[idx]:.4f} | "
            f"bias={calibration.biases[idx]:+.4f} | "
            f"threshold={calibration.thresholds[idx]:.3f}"
        )

    eval_paths = [args.val_parquet, *args.eval_parquets]
    print(
        f"\n{'Split / File':48s} | {'Brier (raw->cal)':17s} | "
        f"{'ECE (raw->cal)':17s} | {'Macro F1 (0.5->lock)':22s}"
    )
    print("-" * 112)
    for path in eval_paths:
        report = evaluate_calibration_on_parquet(path, calibration)
        m = report["macro"]
        delta = m["cal_f1_locked"] - m["raw_f1_05"]
        print(
            f"{path.name[:48]:48s} | "
            f"{m['raw_brier']:.4f} -> {m['cal_brier']:.4f}  | "
            f"{m['raw_ece']:.4f} -> {m['cal_ece']:.4f}  | "
            f"{m['raw_f1_05']:.4f} -> {m['cal_f1_locked']:.4f} ({delta:+.4f})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
