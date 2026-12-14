from __future__ import annotations

import numpy as np

from ..config import InferenceParams, IngestPhotosParams
from .predictor import PhenologyPredictor
from .sync import InatDataSynchronizer
from .validator import records_to_dataframe, validate_records


class ObservationNotPredictableError(ValueError):
    """Raised when an observation cannot be converted into a valid model input."""


class InatInferencePipeline:
    """
    High-level orchestrator that takes observation URLs, ensures images
    are present locally, executes model inference, and returns predictions.
    """

    def __init__(
        self, sync: InatDataSynchronizer, predictor: PhenologyPredictor
    ) -> None:

        self.sync = sync
        self.predictor = predictor

    @classmethod
    def from_params(cls, params: InferenceParams) -> InatInferencePipeline:
        return cls(
            sync=InatDataSynchronizer(
                db_path=params.db_path,
                photo_target_dir=params.photo_target_dir,
                sql_dir=params.sql_dir,
            ),
            predictor=PhenologyPredictor(
                model_name=params.model_name,
                model_version=params.model_version,
                db_path=params.db_path,
            ),
        )

    def execute(
        self,
        urls: list[str] | str,
        photos_params: IngestPhotosParams | None = None,
        rate: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, list[float]]]]:
        if isinstance(urls, str):
            urls = [urls]
        if photos_params is None:
            photos_params = IngestPhotosParams()

        # 1. Sync data and photos to local disk
        df_records = self.sync.prepare_observation_records(
            urls=urls,
            photos_params=photos_params,
            rate=rate,
        )

        # 2. Validate requested observations
        validated_records = validate_records(df_records.to_dict(orient="records"))
        if not validated_records:
            raise ObservationNotPredictableError(
                "No eligible flowering-plant observation with usable photos was found."
            )
        df_validated = records_to_dataframe(validated_records)

        # 3. Run model inference & log to DuckDB
        return self.predictor.predict_and_log(df_validated)
