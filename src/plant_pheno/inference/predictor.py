from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from inat_dataset_tools.sql_pipeline.db.adapters.duckdb_adapter import DuckDBAdapter

from ..config import CLASS_ORDER
from .calibration import CalibrationParams
from .checkpoint_model import (
    CheckpointInferenceModel,
    ModelLoadError,
    resolve_checkpoint_and_calibration,
)

logger = logging.getLogger(__name__)


class PhenologyPredictor:
    """Runs phenology inference from either a local/HF checkpoint or MLflow."""

    model_name: str
    model_version: int | None
    db_path: str

    model: Any
    model_uri: str

    def __init__(
        self,
        model_name: str,
        model_version: int | None,
        db_path: str,
        *,
        checkpoint_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        hf_repo_id: str | None = None,
        hf_filename: str | None = None,
        hf_calibration_filename: str | None = "calibration.json",
        hf_revision: str | None = None,
        hf_token: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.db_path = db_path
        self.checkpoint_path = checkpoint_path
        self.calibration_path = calibration_path
        self.hf_repo_id = hf_repo_id
        self.hf_filename = hf_filename
        self.hf_calibration_filename = hf_calibration_filename
        self.hf_revision = hf_revision
        self.hf_token = hf_token
        self.is_calibrated: bool = False
        self._loaded_model_uri: str | None = None

    @property
    def _uses_checkpoint_loader(self) -> bool:
        return self.checkpoint_path is not None or self.hf_repo_id is not None

    def predict(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, list[float]]]]:
        """Run prediction."""
        self._load_model()
        return self.model.predict(df)

    def predict_and_log(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, list[float]]]]:
        """Run prediction and persist to serving.predictions."""
        preds_bin, preds_raw, attention_weights = self.predict(df)
        self._log_predictions(
            df["observation_id"].to_list(),
            preds_raw=preds_raw,
            preds_bin=preds_bin,
            attention_weights_list=attention_weights,
        )
        return preds_raw, preds_bin, attention_weights

    def _load_model(self) -> None:
        if self._loaded_model_uri is not None:
            return
        if self._uses_checkpoint_loader:
            self._load_checkpoint_model()
        else:
            self._load_mlflow_model()

    def _load_checkpoint_model(self) -> None:
        ckpt_path, cal_path, model_uri = resolve_checkpoint_and_calibration(
            checkpoint_path=self.checkpoint_path,
            calibration_path=self.calibration_path,
            hf_repo_id=self.hf_repo_id,
            hf_filename=self.hf_filename,
            hf_calibration_filename=self.hf_calibration_filename,
            hf_revision=self.hf_revision,
            hf_token=self.hf_token,
        )
        calibration = (
            CalibrationParams.from_json(cal_path) if cal_path is not None else None
        )
        self.model = CheckpointInferenceModel(
            checkpoint_path=ckpt_path,
            calibration=calibration,
        )
        if self.model_version is None:
            self.model_version = 1
        self.is_calibrated = calibration is not None
        self.model_uri = model_uri
        self._loaded_model_uri = model_uri

    def _load_mlflow_model(self) -> None:
        try:
            import mlflow
            from mlflow import MlflowClient, MlflowException
        except ImportError as exc:
            raise ModelLoadError(
                "MLflow is not installed and no local/Hugging Face checkpoint "
                "was configured."
            ) from exc

        from ..infra import resolve_uri

        mlflow.set_tracking_uri(resolve_uri())
        if self.model_version is None:
            versions = MlflowClient().search_model_versions(
                f"name='{self.model_name}'",
                max_results=1,
                order_by=["version_number DESC"],
            )
            if not versions:
                raise ModelLoadError(
                    f"No registered versions found for model '{self.model_name}'"
                )
            self.model_version = int(versions[0].version)

        model_uri = f"models:/{self.model_name}/{self.model_version}"
        try:
            model = mlflow.pyfunc.load_model(model_uri)
        except MlflowException as exc:
            raise ModelLoadError(str(exc)) from exc
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            requested_device = os.getenv("MODEL_DEVICE", "auto").lower()
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
            )
            if requested_device == "cuda" or not is_oom:
                raise
            logger.warning(
                "CUDA out of memory loading %s; retrying on CPU.",
                model_uri,
                exc_info=exc,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            prev_device = os.environ.get("MODEL_DEVICE")
            os.environ["MODEL_DEVICE"] = "cpu"
            try:
                model = mlflow.pyfunc.load_model(model_uri)
            finally:
                if prev_device is None:
                    os.environ.pop("MODEL_DEVICE", None)
                else:
                    os.environ["MODEL_DEVICE"] = prev_device
        self.model_uri = model_uri
        self.model = model
        self._loaded_model_uri = model_uri

    @property
    def class_thresholds(self) -> np.ndarray:
        """Return the loaded model's per-class thresholds in ``CLASS_ORDER``."""
        self._load_model()
        if hasattr(self.model, "class_thresholds"):
            return np.asarray(self.model.class_thresholds)
        return np.asarray(self.model._model_impl.python_model.class_thresholds)

    def _log_predictions(
        self,
        observation_ids: list[int],
        preds_raw: np.ndarray,
        preds_bin: np.ndarray,
        attention_weights_list: list[dict[str, list]],
    ) -> None:
        model_id = self._resolve_model_id()

        prediction_rows = []
        attention_rows = []

        for i, obs_id in enumerate(observation_ids):
            prediction_rows.append(
                (
                    obs_id,
                    model_id,
                    preds_raw[i].tolist(),
                    preds_bin[i].tolist(),
                )
            )
            attention_weights = attention_weights_list[i]
            for class_name in CLASS_ORDER:
                w = attention_weights[class_name]
                attention_rows.append((obs_id, model_id, class_name, w))

        with DuckDBAdapter(self.db_path) as con:
            con.executemany(
                """
                INSERT INTO serving.predictions
                    (observation_id, model_id, raw_preds, bin_preds)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (observation_id, model_id) DO UPDATE SET
                    raw_preds = EXCLUDED.raw_preds,
                    bin_preds = EXCLUDED.bin_preds,
                    predicted_at = now()
                """,
                prediction_rows,
            )
            con.executemany(
                """
                INSERT INTO serving.prediction_attention_weights
                    (observation_id, model_id, class_name, weights)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (observation_id, model_id, class_name) DO UPDATE SET
                weights = EXCLUDED.weights,
                predicted_at = now()
                """,
                attention_rows,
            )

    def _resolve_model_id(self) -> int:
        """Map this client's loaded model to a row in serving.models.

        Keyed on ``model_uri``. Inserts one the first time this exact ``model_uri``
        is served from; cached on self so repeat calls don't re-query.
        """
        if getattr(self, "_model_id", None) is not None:
            return self._model_id

        thresholds_list = self.class_thresholds.reshape(-1).tolist()

        with DuckDBAdapter(self.db_path) as con:
            row = con.execute(
                "SELECT model_id FROM serving.models WHERE model_uri = ?",
                [self.model_uri],
            ).fetchone()

            if row is None:
                new_id = con.execute(
                    "SELECT COALESCE(MAX(model_id), 0) + 1 FROM serving.models"
                ).fetchone()[0]
                con.execute(
                    """
                    INSERT INTO serving.models
                        (model_id, model_name, model_version, model_uri, thresholds)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        new_id,
                        self.model_name,
                        self.model_version,
                        self.model_uri,
                        thresholds_list,
                    ],
                )
                row = (new_id,)

        self._model_id = row[0]
        return self._model_id
