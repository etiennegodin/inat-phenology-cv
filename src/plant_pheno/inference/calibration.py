"""Post-hoc probability calibration and operating thresholds for inference.

This module intentionally stays strictly NumPy-only by importing exclusively
from ``ml_eval_tools.calibration.params``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ml_eval_tools.calibration.params import (
    CalibrationParams as BaseCalibrationParams,
)
from ml_eval_tools.calibration.params import (
    stable_sigmoid,
)

from ..config import CLASS_ORDER

_stable_sigmoid = stable_sigmoid


class CalibrationParams(BaseCalibrationParams):
    """Per-class Platt scaling parameters and decision thresholds in ``CLASS_ORDER``.

    Wraps :class:`ml_eval_tools.calibration.params.CalibrationParams`, binding
    ``class_names`` to ``CLASS_ORDER`` by default for backward compatibility.
    """

    def __init__(
        self,
        scales: np.ndarray,
        biases: np.ndarray,
        thresholds: np.ndarray,
        method: str = "platt",
        class_names: Sequence[str] = CLASS_ORDER,
    ) -> None:
        super().__init__(
            class_names=tuple(class_names),
            scales=scales,
            biases=biases,
            thresholds=thresholds,
            method=method,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        class_names: Sequence[str] | None = None,
    ) -> CalibrationParams:
        """Load calibration parameters from a JSON file aligned with ``CLASS_ORDER``.

        Args:
            path: Path to a ``calibration.json`` file.
            class_names: Optional class ordering (defaults to ``CLASS_ORDER``).

        Returns:
            Validated ``CalibrationParams`` instance.
        """
        resolved_names = (
            tuple(CLASS_ORDER) if class_names is None else tuple(class_names)
        )
        return super().from_json(path, class_names=resolved_names)
