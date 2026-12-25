from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .profiling import StepProfiling

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


@dataclass
class EvalForwardOutput:
    obs_ids: list[int]
    num_photos: np.ndarray
    labels: npt.NDArray[np.float32]
    logits: npt.NDArray[np.float32]
    probs: np.ndarray
    val_loss: float
    classes_loss_vals: list[float]
    entropy_buffers: dict
    step_profiling: StepProfiling
