from __future__ import annotations

import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Mapping

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from pydantic import BaseModel, Field

from .config import CLASS_ORDER, CONFIG_DIR, InferenceParams, IngestPhotosParams
from .config.hydra_conf import resolved_container
from .data import DuckDBAdapter
from .inference import InatInferencePipeline
from .inference.photo_cache import PhotoCache
from .inference.pipeline import ObservationNotPredictableError
from .inference.urls import parse_observation_url

DEFAULT_CACHE_MAX_BYTES = 1024**3
DEFAULT_CACHE_MAX_AGE_DAYS = 7
_INDEX_PATH = Path(__file__).parent / "web" / "index.html"


@dataclass(frozen=True)
class AppSettings:
    inference_params: InferenceParams
    photo_cache_dir: Path
    photo_cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES
    photo_cache_max_age_seconds: int = DEFAULT_CACHE_MAX_AGE_DAYS * 24 * 60 * 60


class PredictionRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class LabelPrediction(BaseModel):
    name: str
    score: float
    threshold: float
    predicted: bool


class PhotoAttention(BaseModel):
    photo_id: int
    image_url: str
    attention: dict[str, float]


class PredictionResponse(BaseModel):
    observation_id: int
    observation_url: str
    model_name: str
    model_version: int
    model_uri: str
    labels: list[LabelPrediction]
    photos: list[PhotoAttention]


def _positive_int(environment: Mapping[str, str], name: str, default: int) -> int:
    raw_value = environment.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def load_settings(environment: Mapping[str, str] | None = None) -> AppSettings:
    environment = os.environ if environment is None else environment
    with initialize_config_dir(
        version_base="1.3", config_dir=str(CONFIG_DIR.resolve())
    ):
        cfg: DictConfig = compose(
            config_name="config",
            overrides=["command=predict", "env=local"],
        )
    config = resolved_container(cfg)
    paths = config["paths"]
    predict = config["predict"]
    data_root = Path(paths["data_root"])

    model_version_value = environment.get("INAT_APP_MODEL_VERSION")
    if model_version_value is None:
        model_version = predict["model_version"]
    elif not model_version_value.strip():
        model_version = None
    else:
        try:
            model_version = int(model_version_value)
        except ValueError as exc:
            raise ValueError("INAT_APP_MODEL_VERSION must be an integer.") from exc
        if model_version <= 0:
            raise ValueError("INAT_APP_MODEL_VERSION must be a positive integer.")

    cache_age_days = _positive_int(
        environment, "INAT_APP_PHOTO_CACHE_MAX_AGE_DAYS", DEFAULT_CACHE_MAX_AGE_DAYS
    )
    cache_max_bytes = _positive_int(
        environment, "INAT_APP_PHOTO_CACHE_MAX_BYTES", DEFAULT_CACHE_MAX_BYTES
    )
    cache_dir = Path(
        environment.get(
            "INAT_APP_PHOTO_CACHE_DIR",
            str(data_root / "inference_cache" / "photos"),
        )
    )

    return AppSettings(
        inference_params=InferenceParams(
            model_name=environment.get("INAT_APP_MODEL_NAME", predict["model_name"]),
            model_version=model_version,
            db_path=environment.get("INAT_APP_DB_PATH", paths["inference_db_path"]),
            photo_target_dir=str(cache_dir),
            sql_dir=environment.get("INAT_APP_SQL_DIR", paths["sql_dir"]),
        ),
        photo_cache_dir=cache_dir,
        photo_cache_max_bytes=cache_max_bytes,
        photo_cache_max_age_seconds=cache_age_days * 24 * 60 * 60,
    )


def _photo_ids_for_observation(db_path: str, observation_id: int) -> list[int]:
    with DuckDBAdapter(db_path) as con:
        rows = con.execute(
            """
            SELECT photo_id
            FROM serving.photos
            WHERE observation_id = ?
            ORDER BY photo_id
            """,
            [observation_id],
        ).fetchall()
    return [int(row[0]) for row in rows]


def create_app(
    settings: AppSettings | None = None,
    pipeline: InatInferencePipeline | None = None,
) -> FastAPI:
    settings = load_settings() if settings is None else settings
    pipeline = (
        InatInferencePipeline.from_params(settings.inference_params)
        if pipeline is None
        else pipeline
    )
    photo_cache = PhotoCache(
        settings.photo_cache_dir,
        max_bytes=settings.photo_cache_max_bytes,
        max_age_seconds=settings.photo_cache_max_age_seconds,
    )
    inference_lock = Lock()
    application = FastAPI(
        title="iNaturalist Phenology Predictor",
        description="Run the local phenology model for one iNaturalist observation.",
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(_INDEX_PATH.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/api/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        try:
            observation_id, observation_url = parse_observation_url(request.url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        with inference_lock:
            photo_cache.prune()
            try:
                raw_predictions, binary_predictions, attention_weights = (
                    pipeline.execute(observation_url, IngestPhotosParams())
                )
            except ObservationNotPredictableError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            predictor = pipeline.predictor
            if predictor.model_version is None:
                raise RuntimeError(
                    "The prediction pipeline did not resolve a model version."
                )

            raw_values = np.asarray(raw_predictions).reshape(-1).tolist()
            binary_values = np.asarray(binary_predictions).reshape(-1).tolist()
            thresholds = np.asarray(predictor.class_thresholds).reshape(-1).tolist()
            if not (
                len(raw_values)
                == len(binary_values)
                == len(thresholds)
                == len(CLASS_ORDER)
            ):
                raise RuntimeError(
                    "The prediction output does not match the class order."
                )

            photos = _photo_ids_for_observation(
                settings.inference_params.db_path, observation_id
            )
            photo_cache.prune(protected_photo_ids=set(photos))
            if len(attention_weights) != 1:
                raise RuntimeError(
                    "The prediction pipeline returned an unexpected observation count."
                )
            observation_attention = attention_weights[0]
            for class_name in CLASS_ORDER:
                if len(observation_attention[class_name]) != len(photos):
                    raise RuntimeError(
                        "Photo order and model attention weights are inconsistent."
                    )

            return PredictionResponse(
                observation_id=observation_id,
                observation_url=observation_url,
                model_name=predictor.model_name,
                model_version=predictor.model_version,
                model_uri=predictor.model_uri,
                labels=[
                    LabelPrediction(
                        name=class_name,
                        score=float(raw_values[index]),
                        threshold=float(thresholds[index]),
                        predicted=bool(binary_values[index]),
                    )
                    for index, class_name in enumerate(CLASS_ORDER)
                ],
                photos=[
                    PhotoAttention(
                        photo_id=photo_id,
                        image_url=f"/api/photos/{photo_id}",
                        attention={
                            class_name: float(observation_attention[class_name][index])
                            for class_name in CLASS_ORDER
                        },
                    )
                    for index, photo_id in enumerate(photos)
                ],
            )

    @application.get("/api/photos/{photo_id}", include_in_schema=False)
    def photo(photo_id: int) -> FileResponse:
        photo_path = photo_cache.find_photo(photo_id)
        if photo_path is None:
            raise HTTPException(
                status_code=404,
                detail="This photo is no longer cached. Run the prediction again.",
            )
        media_type = mimetypes.guess_type(photo_path.name)[0]
        return FileResponse(photo_path, media_type=media_type)

    return application


app = create_app()


def run() -> None:
    uvicorn.run(
        "plant_pheno.app:app",
        host=os.environ.get("INAT_APP_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    run()
