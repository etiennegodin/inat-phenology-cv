"""Post-hoc probability calibration and operating thresholds for inference."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import CLASS_ORDER


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable elementwise sigmoid."""
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class CalibrationParams:
    """Per-class Platt scaling parameters and decision thresholds in ``CLASS_ORDER``.

    For each class ``c``, calibrated probabilities and binary decisions are:
        ``prob[c] = sigmoid(scales[c] * logit[c] + biases[c])``
        ``pred[c] = prob[c] >= thresholds[c]``

    Attributes:
        scales: Per-class multiplicative logit scales in ``CLASS_ORDER``.
        biases: Per-class additive logit intercepts in ``CLASS_ORDER``.
        thresholds: Per-class probability thresholds in ``CLASS_ORDER``.
        method: Name of the calibration method (default ``"platt"``).
    """

    scales: np.ndarray
    biases: np.ndarray
    thresholds: np.ndarray
    method: str = "platt"

    def __post_init__(self) -> None:
        expected = (len(CLASS_ORDER),)
        for field_name in ("scales", "biases", "thresholds"):
            arr = np.asarray(getattr(self, field_name), dtype=np.float64)
            if arr.shape != expected:
                raise ValueError(
                    f"Calibration '{field_name}' must have shape {expected}, "
                    f"got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"Calibration '{field_name}' contains non-finite values."
                )
            object.__setattr__(self, field_name, arr)

    @classmethod
    def from_json(cls, path: str | Path) -> CalibrationParams:
        """Load calibration parameters from a JSON file.

        Args:
            path: Path to a ``calibration.json`` file.

        Returns:
            Validated ``CalibrationParams`` instance aligned with ``CLASS_ORDER``.
        """
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        classes_payload = raw.get("classes")
        if not isinstance(classes_payload, dict):
            raise ValueError(
                "Invalid calibration.json: expected top-level 'classes' mapping."
            )

        scales: list[float] = []
        biases: list[float] = []
        thresholds: list[float] = []
        for class_name in CLASS_ORDER:
            if class_name not in classes_payload:
                raise ValueError(
                    f"Invalid calibration.json: missing class '{class_name}'."
                )
            entry = classes_payload[class_name]
            scale = float(entry.get("scale", 1.0))
            bias = float(entry.get("bias", 0.0))
            threshold = float(entry["threshold"])
            if not (
                math.isfinite(scale)
                and math.isfinite(bias)
                and math.isfinite(threshold)
            ):
                raise ValueError(
                    "Invalid calibration.json: non-finite parameter for "
                    f"'{class_name}'."
                )
            scales.append(scale)
            biases.append(bias)
            thresholds.append(threshold)

        return cls(
            scales=np.asarray(scales, dtype=np.float64),
            biases=np.asarray(biases, dtype=np.float64),
            thresholds=np.asarray(thresholds, dtype=np.float64),
            method=str(raw.get("method", "platt")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration parameters to a JSON-compatible dictionary."""
        return {
            "method": self.method,
            "classes": {
                class_name: {
                    "scale": float(self.scales[idx]),
                    "bias": float(self.biases[idx]),
                    "threshold": float(self.thresholds[idx]),
                }
                for idx, class_name in enumerate(CLASS_ORDER)
            },
        }

    def to_json(self, path: str | Path) -> Path:
        """Write calibration parameters to disk as formatted JSON.

        Args:
            path: Destination file path.

        Returns:
            The written ``Path``.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    def apply(self, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Transform raw logits into calibrated probabilities and binary predictions.

        Args:
            logits: Raw model logits with trailing dimension ``len(CLASS_ORDER)``.

        Returns:
            Tuple of ``(probs, binary_preds)`` as NumPy arrays.
        """
        logits_arr = np.asarray(logits, dtype=np.float64)
        scaled = logits_arr * self.scales + self.biases
        probs = _stable_sigmoid(scaled).astype(np.float32)
        binary_preds = (probs >= self.thresholds).astype(int)
        return probs, binary_preds
