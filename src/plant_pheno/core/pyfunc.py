from __future__ import annotations

import gc
import json
import logging
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import mlflow
import numpy as np
import torch
from PIL import Image

from ..config import ModelParams
from . import build_pipeline_model

if TYPE_CHECKING:
    import pandas as pd
    import torch
    from torchvision.transforms.v2 import Compose

    from .model import PhenologyModel


logger = logging.getLogger(__name__)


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


class PhenologyPyfunc(mlflow.pyfunc.PythonModel):
    model_params: ModelParams
    classes = list[str]
    class_thresholds: np.ndarray
    device: torch.device
    model: PhenologyModel
    transfrom: Compose

    def _load_model_on_device(self, state_dict_path: str, device: torch.device) -> None:
        self.model = build_pipeline_model(device, self.model_params)
        _, self.transform = self.model.backbone.get_transforms()
        state_dict = torch.load(state_dict_path, map_location=device, weights_only=True)
        self.model.load_state_dict(state_dict=state_dict)
        self.model.to(device=device)
        self.model.eval()

    def load_context(self, context):
        requested_device = os.getenv("MODEL_DEVICE", "auto").lower()
        self._set_device()

        with open(context.artifacts["model_params"]) as f:
            self.model_params = replace(
                ModelParams.from_dict(json.load(f)),
                backbone_checkpoint_path=None,
                warm_start_head=False,
            )

        with open(context.artifacts["class_thresholds"]) as f:
            threshold_dict = json.load(f)

        self.classes = [[v for v in threshold_dict.keys()]]
        self.class_thresholds = np.array([v for v in threshold_dict.values()])

        state_dict_path = context.artifacts["model_state_dict"]
        try:
            self._load_model_on_device(state_dict_path, self.device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if (
                self.device.type == "cuda"
                and requested_device != "cuda"
                and _is_cuda_oom(exc)
            ):
                logger.warning(
                    "CUDA out of memory while loading model; falling back to CPU.",
                    exc_info=exc,
                )
                self.model = None
                _clear_cuda_cache()
                self.device = torch.device("cpu")
                self._load_model_on_device(state_dict_path, self.device)
            else:
                raise

    def predict(
        self, context, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, list[float]]]]:
        try:
            return self._predict_on_device(model_input)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if (
                self.device.type == "cuda"
                and os.getenv("MODEL_DEVICE", "auto").lower() != "cuda"
                and _is_cuda_oom(exc)
            ):
                logger.warning(
                    "CUDA out of memory during inference; moving model to CPU.",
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
        # Load images
        observations_ids = []
        image_bags = []
        for _, row in model_input.iterrows():
            observations_ids.append(row["observation_id"])
            image_paths = row["paths"]
            images = [self._load_image(p) for p in image_paths]
            image_bags.append(torch.stack(images).to(self.device))

        # Inference
        with torch.inference_mode():
            predictions, class_weights = self.model.forward(image_bags)

        # Class predictions
        preds_raw = torch.sigmoid(predictions).detach().float().cpu().numpy()
        preds_bin = (preds_raw >= self.class_thresholds).astype(int)

        observations_attention_weights: list[dict[str, list[float]]] = []
        # Attention weights
        for o in range(preds_bin.shape[0]):
            obs_dict: dict[str, list] = {}
            for class_name, batch_weights in class_weights.items():
                obs_dict[class_name] = (
                    batch_weights[o].detach().cpu().squeeze(-1).tolist()
                )
            observations_attention_weights.append(obs_dict)

        return preds_bin, preds_raw, observations_attention_weights

    def _load_image(self, path):
        image = Image.open(path).convert("RGB")
        return self.transform(image)

    def _set_device(self):
        requested_device = os.getenv("MODEL_DEVICE", "auto").lower()

        if requested_device == "cpu":
            self.device = torch.device("cpu")
        elif requested_device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("MODEL_DEVICE=cuda, but CUDA is unavailable")
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
