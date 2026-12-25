from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mlflow
import torch

from ..config import CHECKPOINT_SHA256_TAG, ModelParams
from ..core import PhenologyModel, build_pipeline_model, get_device
from ..data import RemoteTorchSaver
from ..infra import get_mlflow_run_id
from .metrics import EpochMetrics, log_best_artifacts

if TYPE_CHECKING:
    from pathlib import Path

    from torch.optim import Optimizer

    from ..core.model import PhenologyModel

logger = logging.getLogger(__name__)


class CheckpointSaver(RemoteTorchSaver):
    """Manages robust, non-blocking asynchronous checkpoint saving."""

    def __init__(self) -> None:
        super().__init__()
        self._thread: threading.Thread | None = None

    def _prep_checkpoint(
        self,
    ):
        pass

    def save(
        self,
        checkpoint: Checkpoint,
        checkpoint_path: str,
        epoch: int,
        to_mlflow: bool = False,
        save_optimizer: bool = False,
        async_transfer: bool = True,
    ) -> None:
        """Saves checkpoint to fast local disk first,
        then copies to target path asynchronously."""

        run_id = get_mlflow_run_id()
        checkpoint_file = os.path.join(checkpoint_path, f"{run_id}.pth")

        checkpoint_dict = checkpoint.to_dict(save_optimizer=save_optimizer)
        checkpoint_dict.update(
            {
                "epoch": epoch,
                "run_id": run_id,
            }
        )

        sha256 = self.execute(
            payload=checkpoint_dict,
            save_path=checkpoint_path,
            save_file=checkpoint_file,
            to_mlflow=to_mlflow,
            async_transfer=async_transfer,
        )
        if sha256 and mlflow.active_run():
            mlflow.set_tag(CHECKPOINT_SHA256_TAG, sha256)


@dataclass
class Checkpoint:
    model: PhenologyModel
    optimizer: Optimizer | None
    eval_metrics: EpochMetrics | None
    run_id: str | None = None

    @classmethod
    def from_file(
        cls,
        checkpoint_path: str | Path,
        run_id: str | None = None,
        model: PhenologyModel | None = None,
        model_params: ModelParams | dict | None = None,
        optimizer: Optimizer | None = None,
        device: torch.device | None = None,
    ) -> Checkpoint:
        """Reinstates a full Checkpoint object from a raw checkpoint file

        Args:
            checkpoint_path (str): Checkpoint folder path
            run_id (str | None, optional): Mlflow run id. Defaults to None.
            model (PhenologyModel | None, optional): Optionnal model to reinstate.
            Defaults to None.
            model_params (ModelParams | None, optional): Model description.
              Mainly for legacy runs without model params in checkfpoint.
              Defaults to None.
            optimizer (Optimizer | None, optional): Optionnal optimizer to reinstate.
            Defaults to None.

        Raises:
            ValueError: If no model, model_params is provided and absent from checkpoint

        Returns:
            Checkpoint: Checkpoint dataclass instance
        """
        if run_id is None:
            run_id = get_mlflow_run_id()

        if device is None:
            device = get_device()

        checkpoint_file = f"{checkpoint_path}/{run_id}.pth"
        try:
            checkpoint_dict = torch.load(
                checkpoint_file, weights_only=False, map_location=device
            )

        except TypeError:
            # Fallback for PyTorch versions prior to weights_only parameter
            checkpoint_dict = torch.load(checkpoint_file, map_location=device)

        # Try to re-instanciate model if not provied
        if model is None:
            # If model params is not provided, read it back from checkpoint
            if model_params is None:
                if "model_params" in checkpoint_dict:
                    model_params = ModelParams.from_dict(
                        checkpoint_dict["model_params"]
                    )
                else:
                    raise ValueError(
                        "No model params provided and in checkpoint file - "
                        "Can't re-instanciate model to load state dict"
                    )
            elif isinstance(model_params, dict):
                model_params = ModelParams.from_dict(model_params)

            # Full checkpoints already contain the entire model_state_dict;
            # clear ancestor weight paths so loading doesn't require the
            # original training machine's local files (e.g. /content/...).
            model_params = replace(
                model_params,
                backbone_checkpoint_path=None,
                warm_start_head=False,
            )

            model = build_pipeline_model(device, model_params)

        model.load_state_dict(checkpoint_dict["model_state_dict"])
        model.to(device)
        run_id = checkpoint_dict.get("run_id", None)
        start_epoch = checkpoint_dict.get("epoch", 0)

        if optimizer is not None:
            if "optimizer_state_dict" in checkpoint_dict:
                optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])
            else:
                logger.warning(
                    "Warning, failed to load optimizer_state_dict in loaded checkpoint "
                    f"{checkpoint_file}"
                )

        eval_metrics: EpochMetrics | None = None
        if "eval_metrics" in checkpoint_dict:
            raw = checkpoint_dict["eval_metrics"]
            try:
                eval_metrics = EpochMetrics.from_dict(raw)
                logger.info(
                    f"Reloading checkpoint run_id={run_id}, epoch={start_epoch}, "
                    f"val_loss={eval_metrics.val_loss:.4f}"
                )
            except (TypeError, KeyError) as exc:
                if isinstance(raw, dict):
                    eval_metrics = raw
                else:
                    logger.warning(
                        f"Could not reconstruct EpochMetrics from checkpoint ({exc}). "
                        "eval_metrics will be None."
                    )

        return Checkpoint(model, optimizer, eval_metrics, run_id=run_id)

    def save(
        self,
        checkpoint_path: str,
        epoch: int,
        to_mlflow: bool = False,
        save_optimizer: bool = False,
        async_transfer: bool = False,
    ) -> None:
        """Save training checkpoint to disk and MLflow using CheckpointSaver."""
        saver = CheckpointSaver()
        saver.save(
            checkpoint=self,
            checkpoint_path=checkpoint_path,
            epoch=epoch,
            to_mlflow=to_mlflow,
            save_optimizer=save_optimizer,
            async_transfer=async_transfer,
        )
        if async_transfer:
            saver.wait()

    def to_dict(self, save_optimizer: bool = False) -> dict:
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "model_params": self.model.params.to_dict(),
        }

        if self.eval_metrics is not None:
            checkpoint["eval_metrics"] = (
                self.eval_metrics.to_dict()
                if hasattr(self.eval_metrics, "to_dict")
                else self.eval_metrics
            )
            if hasattr(self.eval_metrics, "to_dict"):
                log_best_artifacts(self.eval_metrics)

        if save_optimizer and self.optimizer is not None:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        return checkpoint
