"""MLflow-free checkpoint & Hugging Face Hub inference model loader."""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image

from ..config import CLASS_ORDER, ModelParams
from ..core import build_pipeline_model
from .calibration import CalibrationParams

if TYPE_CHECKING:
    import pandas as pd
    from torchvision.transforms.v2 import Compose

    from ..core.model import PhenologyModel

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a model checkpoint or remote artifact cannot be loaded."""


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True when an exception indicates a CUDA out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _clear_cuda_cache() -> None:
    """Release unreferenced tensors and empty the CUDA caching allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _select_device() -> torch.device:
    """Resolve the inference device from ``MODEL_DEVICE`` env var."""
    requested = os.getenv("MODEL_DEVICE", "auto").lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ModelLoadError("MODEL_DEVICE=cuda, but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_checkpoint_thresholds(checkpoint_dict: dict[str, Any]) -> np.ndarray:
    """Extract per-class validation thresholds from a training checkpoint."""
    eval_metrics = checkpoint_dict.get("eval_metrics")
    best_thresh: dict[str, Any] | None = None
    if isinstance(eval_metrics, dict):
        candidate = eval_metrics.get("best_thresh")
        if isinstance(candidate, dict):
            best_thresh = candidate
    elif hasattr(eval_metrics, "best_thresh") and isinstance(
        eval_metrics.best_thresh, dict
    ):
        best_thresh = eval_metrics.best_thresh

    if best_thresh is None:
        return np.full(len(CLASS_ORDER), 0.5, dtype=np.float64)

    return np.asarray(
        [float(best_thresh.get(cls, 0.5)) for cls in CLASS_ORDER],
        dtype=np.float64,
    )


def resolve_checkpoint_and_calibration(
    checkpoint_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    hf_repo_id: str | None = None,
    hf_filename: str | None = None,
    hf_calibration_filename: str | None = "calibration.json",
    hf_revision: str | None = None,
    hf_token: str | None = None,
) -> tuple[Path, Path | None, str]:
    """Resolve checkpoint and optional calibration file (local first, HF fallback).

    Args:
        checkpoint_path: Optional local ``.pth`` checkpoint path checked first.
        calibration_path: Optional local ``calibration.json`` path checked first.
        hf_repo_id: Hugging Face Hub repository ID used when no local checkpoint exists.
        hf_filename: Checkpoint filename inside ``hf_repo_id``.
        hf_calibration_filename: Optional calibration JSON filename inside
            ``hf_repo_id``. Ignored cleanly if absent on the Hub.
        hf_revision: Optional Hugging Face Hub revision (branch, tag, or commit).
        hf_token: Optional Hugging Face Hub auth token (defaults to ``HF_TOKEN`` env).

    Returns:
        Tuple of ``(checkpoint_file, calibration_file_or_none, model_uri)``.

    Raises:
        ModelLoadError: If neither a local checkpoint nor a valid HF Hub source can be
            resolved.
    """
    resolved_cal: Path | None = None
    if calibration_path is not None:
        cal_candidate = Path(calibration_path)
        if cal_candidate.is_file():
            resolved_cal = cal_candidate

    if checkpoint_path is not None:
        local_ckpt = Path(checkpoint_path)
        if local_ckpt.is_file():
            if resolved_cal is None:
                stem_cal = local_ckpt.with_suffix(".calibration.json")
                sibling_cal = local_ckpt.parent / "calibration.json"
                if stem_cal.is_file():
                    resolved_cal = stem_cal
                elif sibling_cal.is_file():
                    resolved_cal = sibling_cal
            return local_ckpt, resolved_cal, f"file://{local_ckpt.resolve()}"
        logger.info(
            "Local checkpoint '%s' not found; checking Hugging Face Hub fallback.",
            local_ckpt,
        )

    if not hf_repo_id or not hf_filename:
        raise ModelLoadError(
            "Model checkpoint not found locally and Hugging Face Hub source "
            "(hf_repo_id + hf_filename) is not configured."
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ModelLoadError(
            "huggingface_hub is required to download checkpoints from Hugging Face."
        ) from exc

    token = hf_token if hf_token is not None else os.getenv("HF_TOKEN")
    try:
        downloaded_ckpt = Path(
            hf_hub_download(
                repo_id=hf_repo_id,
                filename=hf_filename,
                revision=hf_revision,
                token=token,
            )
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to download '{hf_filename}' from Hugging Face repo "
            f"'{hf_repo_id}': {exc}"
        ) from exc

    if resolved_cal is None and hf_calibration_filename:
        try:
            resolved_cal = Path(
                hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=hf_calibration_filename,
                    revision=hf_revision,
                    token=token,
                )
            )
            logger.info(
                "Loaded optional calibration artifact '%s' from '%s'.",
                hf_calibration_filename,
                hf_repo_id,
            )
        except Exception as exc:
            logger.info(
                "Optional calibration artifact '%s' unavailable in '%s' (%s); "
                "using checkpoint thresholds.",
                hf_calibration_filename,
                hf_repo_id,
                type(exc).__name__,
            )

    uri = f"hf://{hf_repo_id}/{hf_filename}"
    if hf_revision:
        uri = f"{uri}@{hf_revision}"
    return downloaded_ckpt, resolved_cal, uri


class CheckpointInferenceModel:
    """Standalone inference wrapper loaded from a ``.pth`` checkpoint without MLflow.

    Exposes the same ``predict(df)`` and ``class_thresholds`` interface as
    ``PhenologyPyfunc``, plus optional Platt scaling via ``CalibrationParams``.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        calibration: CalibrationParams | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.calibration = calibration
        self.device = _select_device() if device is None else device
        self.model: PhenologyModel
        self.transform: Compose
        self.class_thresholds: np.ndarray
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        requested_device = os.getenv("MODEL_DEVICE", "auto").lower()
        try:
            self._load_on_device(self.device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if (
                self.device.type == "cuda"
                and requested_device != "cuda"
                and _is_cuda_oom(exc)
            ):
                logger.warning(
                    "CUDA OOM while loading checkpoint '%s'; falling back to CPU.",
                    self.checkpoint_path,
                    exc_info=exc,
                )
                _clear_cuda_cache()
                self.device = torch.device("cpu")
                self._load_on_device(self.device)
            else:
                raise

    def _load_on_device(self, device: torch.device) -> None:
        try:
            checkpoint_dict = torch.load(
                self.checkpoint_path, map_location=device, weights_only=False
            )
        except TypeError:
            checkpoint_dict = torch.load(self.checkpoint_path, map_location=device)

        if (
            not isinstance(checkpoint_dict, dict)
            or "model_params" not in checkpoint_dict
        ):
            raise ModelLoadError(
                f"Checkpoint '{self.checkpoint_path}' is missing 'model_params'."
            )

        model_params = replace(
            ModelParams.from_dict(checkpoint_dict["model_params"]),
            backbone_checkpoint_path=None,
            warm_start_head=False,
        )
        model = build_pipeline_model(device, model_params)
        _, transform = model.backbone.get_transforms()
        model.load_state_dict(checkpoint_dict["model_state_dict"])
        model.to(device=device)
        model.eval()

        self.model = model
        self.transform = transform
        if self.calibration is not None:
            self.class_thresholds = self.calibration.thresholds.copy()
        else:
            self.class_thresholds = _extract_checkpoint_thresholds(checkpoint_dict)

    def to(self, device: torch.device | str) -> CheckpointInferenceModel:
        """Move the underlying PyTorch model to ``device``.

        Args:
            device: Target PyTorch device (e.g., ``"cuda"`` or ``"cpu"``).

        Returns:
            ``self`` for chaining.
        """
        target = torch.device(device)
        self.model.to(device=target)
        self.device = target
        return self

    def _load_image(self, path: str | Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        return self.transform(image)

    def predict(
        self, model_input: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, list[float]]]]:
        """Run inference on validated observation records.

        Args:
            model_input: DataFrame with ``observation_id`` and ``paths`` columns.

        Returns:
            Tuple of ``(preds_bin, preds_raw, attention_weights)`` matching
            ``PhenologyPyfunc.predict``.
        """
        try:
            return self._predict_on_device(model_input)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if (
                self.device.type == "cuda"
                and os.getenv("MODEL_DEVICE", "auto").lower() != "cuda"
                and _is_cuda_oom(exc)
            ):
                logger.warning(
                    "CUDA OOM during inference; moving checkpoint model to CPU.",
                    exc_info=exc,
                )
                self.device = torch.device("cpu")
                self.model.to(device=self.device)
                _clear_cuda_cache()
                return self._predict_on_device(model_input)
            raise

    def _predict_on_device(
        self, model_input: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, list[float]]]]:
        image_bags = []
        for _, row in model_input.iterrows():
            images = [self._load_image(p) for p in row["paths"]]
            image_bags.append(torch.stack(images).to(self.device))

        with torch.inference_mode():
            logits_tensor, class_weights = self.model.forward(image_bags)

        logits_np = logits_tensor.detach().float().cpu().numpy()
        if self.calibration is not None:
            preds_raw, preds_bin = self.calibration.apply(logits_np)
        else:
            preds_raw = torch.sigmoid(logits_tensor).detach().float().cpu().numpy()
            preds_bin = (preds_raw >= self.class_thresholds).astype(int)

        observations_attention_weights: list[dict[str, list[float]]] = []
        for obs_idx in range(preds_bin.shape[0]):
            n_photos = int(image_bags[obs_idx].shape[0])
            obs_dict: dict[str, list[float]] = {}
            for class_name, batch_weights in class_weights.items():
                flat = batch_weights[obs_idx].detach().float().cpu().reshape(-1)
                if (
                    n_photos > 0
                    and flat.numel() > n_photos
                    and flat.numel() % n_photos == 0
                ):
                    photo_weights = flat.reshape(n_photos, -1).sum(dim=1)
                else:
                    photo_weights = flat
                obs_dict[class_name] = photo_weights.tolist()
            observations_attention_weights.append(obs_dict)

        return preds_bin, preds_raw, observations_attention_weights
