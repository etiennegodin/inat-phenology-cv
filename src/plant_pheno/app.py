from __future__ import annotations

import json
import logging
import mimetypes
import os
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Mapping

import duckdb
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from hydra import compose, initialize_config_dir
from inat_dataset_tools.sql_pipeline.db.adapters.duckdb_adapter import DuckDBAdapter
from omegaconf import DictConfig
from pydantic import BaseModel, Field

from .config import CLASS_ORDER, CONFIG_DIR, InferenceParams, IngestPhotosParams
from .config.hydra_conf import resolved_container
from .inference import (
    InatInferencePipeline,
    ModelLoadError,
    ObservationNotPredictableError,
    PhenologyPredictor,
)
from .inference.photo_cache import PhotoCache
from .inference.sync import InatDataSynchronizer
from .inference.urls import parse_observation_url

DEFAULT_CACHE_MAX_BYTES = 1024**3
DEFAULT_CACHE_MAX_AGE_DAYS = 7
MAX_CACHED_PREDICTORS = 3
DEFAULT_BATCH_CHUNK_SIZE = 16
DEFAULT_DOWNLOAD_RATE = 20
_WEB_DIR = Path(__file__).parent / "web"
_INDEX_PATH = _WEB_DIR / "index.html"
_STATIC_DIR = _WEB_DIR / "static"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a web-servable model (local checkpoint or HF Hub)."""

    name: str
    version: int = 1
    description: str | None = None
    checkpoint_path: str | None = None
    calibration_path: str | None = None
    hf_repo_id: str | None = None
    hf_filename: str | None = None
    hf_calibration_filename: str | None = "calibration.json"
    hf_revision: str | None = None


@dataclass(frozen=True)
class AppSettings:
    inference_params: InferenceParams
    photo_cache_dir: Path
    photo_cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES
    photo_cache_max_age_seconds: int = DEFAULT_CACHE_MAX_AGE_DAYS * 24 * 60 * 60
    download_rate: int = DEFAULT_DOWNLOAD_RATE
    model_specs: tuple[ModelSpec, ...] = ()


class PredictionRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    model_name: str | None = Field(default=None, max_length=256)
    model_version: int | None = Field(default=None, ge=1)


class BatchPredictionRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=200)
    model_name: str | None = Field(default=None, max_length=256)
    model_version: int | None = Field(default=None, ge=1)
    chunk_size: int = Field(default=DEFAULT_BATCH_CHUNK_SIZE, ge=1, le=32)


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


class ModelVersionInfo(BaseModel):
    version: int
    aliases: list[str] = Field(default_factory=list)
    run_id: str | None = None
    creation_timestamp: int | None = None


class RegisteredModelInfo(BaseModel):
    name: str
    description: str | None = None
    hf_repo_id: str | None = None
    hf_url: str | None = None
    versions: list[ModelVersionInfo] = Field(default_factory=list)


class ModelsListResponse(BaseModel):
    active_model_name: str
    active_model_version: int | None
    models: list[RegisteredModelInfo]


class ModelLoadRequest(BaseModel):
    model_name: str | None = None
    model_version: int | None = None


class ModelLoadResponse(BaseModel):
    model_name: str
    model_version: int | None = None
    already_loaded: bool
    load_seconds: float


class HistoryEntry(BaseModel):
    observation_id: int
    observation_url: str
    taxon_id: int | None = None
    model_name: str
    model_version: int | None
    model_uri: str
    predicted_at: str
    thumbnail_url: str | None = None
    labels: list[LabelPrediction]


class HistoryListResponse(BaseModel):
    entries: list[HistoryEntry]
    available_models: list[str] = Field(default_factory=list)


class PhenologyHistogram(BaseModel):
    months: list[int]
    flowering: list[int]
    fruiting: list[int]
    flower_budding: list[int]


class ObservationMetadataResponse(BaseModel):
    observation_id: int
    taxon_id: int | None = None
    species_name: str | None = None
    common_name: str | None = None
    observer: str | None = None
    observed_on: str | None = None
    observed_month: int | None = None
    place_guess: str | None = None
    histogram: PhenologyHistogram | None = None


def _fetch_inat_json(url: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "plant-phenology/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_phenology_histogram(taxon_id: int) -> PhenologyHistogram | None:
    term_values = {
        "flowering": 13,
        "fruiting": 14,
        "flower_budding": 15,
    }
    base = (
        "https://api.inaturalist.org/v1/observations/histogram"
        f"?taxon_id={taxon_id}&term_id=12&interval=month_of_year"
    )

    def _fetch_one(term_value_id: int) -> list[int]:
        data = _fetch_inat_json(f"{base}&term_value_id={term_value_id}")
        month_map = data.get("results", {}).get("month_of_year", {}) or {}
        return [int(month_map.get(str(m), 0)) for m in range(1, 13)]

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                key: pool.submit(_fetch_one, val_id)
                for key, val_id in term_values.items()
            }
            counts = {key: fut.result() for key, fut in futures.items()}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return None

    return PhenologyHistogram(
        months=list(range(1, 13)),
        flowering=counts["flowering"],
        fruiting=counts["fruiting"],
        flower_budding=counts["flower_budding"],
    )


def _fetch_original_photo(photo_id: int, cache_dir: Path) -> Path | None:
    """Fetch and cache the full-resolution iNaturalist photo if available."""
    originals_dir = cache_dir / "originals"
    for ext in ("jpg", "jpeg", "png"):
        existing = originals_dir / f"{photo_id}.{ext}"
        if existing.is_file():
            return existing

    hosts = (
        "https://inaturalist-open-data.s3.amazonaws.com/photos",
        "https://static.inaturalist.org/photos",
    )
    for host in hosts:
        for size in ("original", "large"):
            for ext in ("jpg", "jpeg", "png"):
                url = f"{host}/{photo_id}/{size}.{ext}"
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "plant-phenology/1.0"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=8.0) as resp:
                        data = resp.read()
                except (urllib.error.URLError, TimeoutError):
                    continue
                if data:
                    originals_dir.mkdir(parents=True, exist_ok=True)
                    dest = originals_dir / f"{photo_id}.{ext}"
                    dest.write_bytes(data)
                    return dest
    return None


def fetch_inat_observation_metadata(
    observation_id: int,
) -> ObservationMetadataResponse:
    """Fetch observation metadata and species phenology histogram from iNaturalist."""
    obs_url = f"https://api.inaturalist.org/v1/observations/{observation_id}"
    try:
        data = _fetch_inat_json(obs_url)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return ObservationMetadataResponse(observation_id=observation_id)

    results = data.get("results") or []
    if not results:
        return ObservationMetadataResponse(observation_id=observation_id)

    obs = results[0]
    taxon = obs.get("taxon") or {}
    taxon_id = taxon.get("id")
    user = obs.get("user") or {}
    observer = (user.get("name") or "").strip() or user.get("login")
    observed_on = obs.get("observed_on")
    observed_month: int | None = None
    if isinstance(observed_on, str) and len(observed_on.split("-")) >= 2:
        try:
            month_val = int(observed_on.split("-")[1])
            if 1 <= month_val <= 12:
                observed_month = month_val
        except ValueError:
            observed_month = None

    histogram = (
        _fetch_phenology_histogram(int(taxon_id)) if taxon_id is not None else None
    )
    return ObservationMetadataResponse(
        observation_id=observation_id,
        taxon_id=int(taxon_id) if taxon_id is not None else None,
        species_name=taxon.get("name"),
        common_name=taxon.get("preferred_common_name"),
        observer=observer,
        observed_on=observed_on,
        observed_month=observed_month,
        place_guess=obs.get("place_guess"),
        histogram=histogram,
    )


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
    """Load application settings from Hydra config and environment overrides."""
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
    download_rate = _positive_int(
        environment, "INAT_APP_DOWNLOAD_RATE", DEFAULT_DOWNLOAD_RATE
    )
    cache_dir = Path(
        environment.get(
            "INAT_APP_PHOTO_CACHE_DIR",
            str(data_root / "inference_cache" / "photos"),
        )
    )
    model_name = environment.get("INAT_APP_MODEL_NAME", predict["model_name"])
    model_specs = _parse_model_specs(
        environment=environment,
        default_name=model_name,
        default_version=model_version if model_version is not None else 1,
    )

    return AppSettings(
        inference_params=InferenceParams(
            model_name=model_name,
            model_version=model_version,
            db_path=environment.get("INAT_APP_DB_PATH", paths["inference_db_path"]),
            photo_target_dir=str(cache_dir),
            sql_dir=environment.get("INAT_APP_SQL_DIR", paths["sql_dir"]),
        ),
        photo_cache_dir=cache_dir,
        photo_cache_max_bytes=cache_max_bytes,
        photo_cache_max_age_seconds=cache_age_days * 24 * 60 * 60,
        download_rate=download_rate,
        model_specs=model_specs,
    )


def _optional_env(environment: Mapping[str, str], name: str) -> str | None:
    value = environment.get(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _parse_model_specs(
    environment: Mapping[str, str],
    default_name: str,
    default_version: int,
) -> tuple[ModelSpec, ...]:
    """Build configured web model specs from ``INAT_APP_MODELS_JSON`` or env vars."""
    raw_json = _optional_env(environment, "INAT_APP_MODELS_JSON")
    if raw_json is not None:
        try:
            items = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError("INAT_APP_MODELS_JSON must be valid JSON.") from exc
        if not isinstance(items, list) or not items:
            raise ValueError("INAT_APP_MODELS_JSON must be a non-empty JSON list.")
        specs: list[ModelSpec] = []
        for entry in items:
            if not isinstance(entry, dict) or not entry.get("name"):
                raise ValueError("Each INAT_APP_MODELS_JSON entry requires 'name'.")
            specs.append(
                ModelSpec(
                    name=str(entry["name"]),
                    version=int(entry.get("version", 1)),
                    description=entry.get("description"),
                    checkpoint_path=entry.get("checkpoint_path"),
                    calibration_path=entry.get("calibration_path"),
                    hf_repo_id=entry.get("hf_repo_id"),
                    hf_filename=entry.get("hf_filename"),
                    hf_calibration_filename=entry.get(
                        "hf_calibration_filename", "calibration.json"
                    ),
                    hf_revision=entry.get("hf_revision"),
                )
            )
        return tuple(specs)

    hf_cal = environment.get("INAT_APP_HF_CALIBRATION_FILENAME")
    hf_calibration_filename = (
        "calibration.json" if hf_cal is None else (hf_cal.strip() or None)
    )
    return (
        ModelSpec(
            name=default_name,
            version=default_version,
            checkpoint_path=_optional_env(environment, "INAT_APP_CHECKPOINT_PATH"),
            calibration_path=_optional_env(environment, "INAT_APP_CALIBRATION_PATH"),
            hf_repo_id=_optional_env(environment, "INAT_APP_HF_REPO_ID"),
            hf_filename=_optional_env(environment, "INAT_APP_HF_FILENAME"),
            hf_calibration_filename=hf_calibration_filename,
            hf_revision=_optional_env(environment, "INAT_APP_HF_REVISION"),
        ),
    )


def list_configured_models(
    model_specs: tuple[ModelSpec, ...],
) -> list[RegisteredModelInfo]:
    """Convert configured ``ModelSpec`` entries into UI-facing model metadata."""
    by_name: dict[str, list[ModelSpec]] = {}
    for spec in model_specs:
        by_name.setdefault(spec.name, []).append(spec)

    results: list[RegisteredModelInfo] = []
    for name in sorted(by_name, key=str.lower):
        specs_for_name = sorted(
            by_name[name], key=lambda item: item.version, reverse=True
        )
        description = next(
            (s.description for s in specs_for_name if s.description), None
        )
        hf_repo_id = next((s.hf_repo_id for s in specs_for_name if s.hf_repo_id), None)
        hf_url = f"https://huggingface.co/{hf_repo_id}" if hf_repo_id else None
        results.append(
            RegisteredModelInfo(
                name=name,
                description=description,
                hf_repo_id=hf_repo_id,
                hf_url=hf_url,
                versions=[ModelVersionInfo(version=s.version) for s in specs_for_name],
            )
        )
    return results


def _find_model_spec(
    model_specs: tuple[ModelSpec, ...],
    model_name: str,
    model_version: int | None,
) -> ModelSpec | None:
    matching = [s for s in model_specs if s.name == model_name]
    if not matching:
        return None
    if model_version is not None:
        for spec in matching:
            if spec.version == model_version:
                return spec
        return None
    return max(matching, key=lambda item: item.version)


def _build_predictor_for_spec(
    model_name: str,
    model_version: int | None,
    db_path: str,
    model_specs: tuple[ModelSpec, ...],
) -> PhenologyPredictor:
    spec = _find_model_spec(model_specs, model_name, model_version)
    if spec is None:
        if model_specs:
            raise ModelLoadError(
                f"Model '{model_name}'"
                + (f" version {model_version}" if model_version is not None else "")
                + " is not configured for this web server."
            )
        return PhenologyPredictor(
            model_name=model_name,
            model_version=model_version,
            db_path=db_path,
        )
    return PhenologyPredictor(
        model_name=spec.name,
        model_version=spec.version,
        db_path=db_path,
        checkpoint_path=spec.checkpoint_path,
        calibration_path=spec.calibration_path,
        hf_repo_id=spec.hf_repo_id,
        hf_filename=spec.hf_filename,
        hf_calibration_filename=spec.hf_calibration_filename,
        hf_revision=spec.hf_revision,
    )


def normalize_observation_input(raw_input: str) -> tuple[int, str]:
    """Normalize either a bare observation ID or an iNaturalist URL."""
    stripped = raw_input.strip()
    if stripped.isdigit() and int(stripped) > 0:
        obs_id = int(stripped)
        return obs_id, f"https://www.inaturalist.org/observations/{obs_id}"
    return parse_observation_url(stripped)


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


def _query_history(
    db_path: str,
    limit: int,
    model_name: str | None = None,
    taxon_id: int | None = None,
    since: str | None = None,
    until: str | None = None,
    labels: list[str] | None = None,
) -> tuple[list[HistoryEntry], list[str]]:
    if not Path(db_path).exists():
        return [], []
    try:
        with DuckDBAdapter(db_path) as con:
            has_obs_table = bool(
                con.execute(
                    """
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'serving'
                      AND table_name = 'observations'
                    LIMIT 1
                    """
                ).fetchone()
            )
            model_rows = con.execute(
                """
                SELECT DISTINCT m.model_name
                FROM serving.models m
                JOIN serving.predictions p ON p.model_id = m.model_id
                ORDER BY m.model_name
                """
            ).fetchall()
            available_models = [str(r[0]) for r in model_rows if r[0] is not None]

            if taxon_id is not None and not has_obs_table:
                return [], available_models

            taxon_select = (
                "o.taxon AS taxon_id" if has_obs_table else "NULL AS taxon_id"
            )
            obs_join = (
                "LEFT JOIN serving.observations o "
                "ON p.observation_id = o.observation_id"
                if has_obs_table
                else ""
            )
            where_clauses: list[str] = []
            params: list[object] = []
            if model_name:
                where_clauses.append("m.model_name = ?")
                params.append(model_name)
            if taxon_id is not None:
                where_clauses.append("o.taxon = ?")
                params.append(taxon_id)
            if since:
                where_clauses.append("p.predicted_at >= CAST(? AS TIMESTAMP)")
                params.append(since)
            if until:
                where_clauses.append("p.predicted_at <= CAST(? AS TIMESTAMP)")
                params.append(until)

            where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
            # Fetch extra rows if post-filtering by predicted labels.
            sql_limit = limit if not labels else max(limit * 10, 500)
            params.append(sql_limit)

            rows = con.execute(
                f"""
                SELECT
                    p.observation_id,
                    m.model_name,
                    m.model_version,
                    m.model_uri,
                    m.thresholds,
                    p.raw_preds,
                    p.bin_preds,
                    CAST(p.predicted_at AS VARCHAR) AS predicted_at,
                    ph.first_photo_id,
                    {taxon_select}
                FROM serving.predictions p
                JOIN serving.models m ON p.model_id = m.model_id
                {obs_join}
                LEFT JOIN (
                    SELECT observation_id, MIN(photo_id) AS first_photo_id
                    FROM serving.photos
                    GROUP BY observation_id
                ) ph ON p.observation_id = ph.observation_id
                {where_sql}
                ORDER BY p.predicted_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
    except (duckdb.CatalogException, duckdb.ConversionException):
        return [], []

    required_labels = {lbl for lbl in (labels or []) if lbl in CLASS_ORDER}
    entries: list[HistoryEntry] = []
    for row in rows:
        (
            obs_id,
            m_name,
            m_ver,
            m_uri,
            thresholds,
            raw_preds,
            bin_preds,
            pred_at,
            first_photo_id,
            row_taxon_id,
        ) = row
        thresh_list = list(thresholds or [0.5] * len(CLASS_ORDER))
        raw_list = list(raw_preds or [])
        bin_list = list(bin_preds or [])
        if not (len(raw_list) == len(bin_list) == len(thresh_list) == len(CLASS_ORDER)):
            continue
        label_preds = [
            LabelPrediction(
                name=class_name,
                score=float(raw_list[i]),
                threshold=float(thresh_list[i]),
                predicted=bool(bin_list[i]),
            )
            for i, class_name in enumerate(CLASS_ORDER)
        ]
        if required_labels:
            predicted_names = {lp.name for lp in label_preds if lp.predicted}
            if not required_labels.issubset(predicted_names):
                continue
        entries.append(
            HistoryEntry(
                observation_id=int(obs_id),
                observation_url=f"https://www.inaturalist.org/observations/{int(obs_id)}",
                taxon_id=int(row_taxon_id) if row_taxon_id is not None else None,
                model_name=str(m_name),
                model_version=int(m_ver) if m_ver is not None else None,
                model_uri=str(m_uri),
                predicted_at=str(pred_at),
                thumbnail_url=(
                    f"/api/photos/{int(first_photo_id)}"
                    if first_photo_id is not None
                    else None
                ),
                labels=label_preds,
            )
        )
        if len(entries) >= limit:
            break
    return entries, available_models


def _query_history_detail(
    db_path: str,
    observation_id: int,
    model_uri: str | None = None,
) -> PredictionResponse | None:
    if not Path(db_path).exists():
        return None
    try:
        with DuckDBAdapter(db_path) as con:
            if model_uri is not None:
                pred_row = con.execute(
                    """
                    SELECT
                        p.model_id,
                        m.model_name,
                        m.model_version,
                        m.model_uri,
                        m.thresholds,
                        p.raw_preds,
                        p.bin_preds
                    FROM serving.predictions p
                    JOIN serving.models m ON p.model_id = m.model_id
                    WHERE p.observation_id = ? AND m.model_uri = ?
                    ORDER BY p.predicted_at DESC
                    LIMIT 1
                    """,
                    [observation_id, model_uri],
                ).fetchone()
            else:
                pred_row = con.execute(
                    """
                    SELECT
                        p.model_id,
                        m.model_name,
                        m.model_version,
                        m.model_uri,
                        m.thresholds,
                        p.raw_preds,
                        p.bin_preds
                    FROM serving.predictions p
                    JOIN serving.models m ON p.model_id = m.model_id
                    WHERE p.observation_id = ?
                    ORDER BY p.predicted_at DESC
                    LIMIT 1
                    """,
                    [observation_id],
                ).fetchone()

            if pred_row is None:
                return None

            model_id, m_name, m_ver, m_uri, thresholds, raw_preds, bin_preds = pred_row
            att_rows = con.execute(
                """
                SELECT class_name, weights
                FROM serving.prediction_attention_weights
                WHERE observation_id = ? AND model_id = ?
                """,
                [observation_id, model_id],
            ).fetchall()
            photo_rows = con.execute(
                """
                SELECT photo_id
                FROM serving.photos
                WHERE observation_id = ?
                ORDER BY photo_id
                """,
                [observation_id],
            ).fetchall()
    except duckdb.CatalogException:
        return None

    att_by_class: dict[str, list[float]] = {
        str(cls): [float(w) for w in (weights or [])] for cls, weights in att_rows
    }
    photo_ids = [int(r[0]) for r in photo_rows]
    thresh_list = list(thresholds or [0.5] * len(CLASS_ORDER))
    raw_list = list(raw_preds or [])
    bin_list = list(bin_preds or [])

    photos: list[PhotoAttention] = []
    for idx, pid in enumerate(photo_ids):
        att_map: dict[str, float] = {}
        for cls in CLASS_ORDER:
            weights = att_by_class.get(cls, [])
            att_map[cls] = float(weights[idx]) if idx < len(weights) else 0.0
        photos.append(
            PhotoAttention(
                photo_id=pid,
                image_url=f"/api/photos/{pid}",
                attention=att_map,
            )
        )

    return PredictionResponse(
        observation_id=observation_id,
        observation_url=f"https://www.inaturalist.org/observations/{observation_id}",
        model_name=str(m_name),
        model_version=int(m_ver) if m_ver is not None else 0,
        model_uri=str(m_uri),
        labels=[
            LabelPrediction(
                name=cls,
                score=float(raw_list[i]),
                threshold=float(thresh_list[i]),
                predicted=bool(bin_list[i]),
            )
            for i, cls in enumerate(CLASS_ORDER)
        ],
        photos=photos,
    )


def create_app(
    settings: AppSettings | None = None,
    pipeline: InatInferencePipeline | None = None,
    model_lister: Callable[[], list[RegisteredModelInfo]] | None = None,
    predictor_factory: Callable[[str, int | None, str], PhenologyPredictor]
    | None = None,
    metadata_fetcher: Callable[[int], ObservationMetadataResponse] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI web application."""
    settings = load_settings() if settings is None else settings
    make_predictor = (
        (
            lambda name, version, db_path: _build_predictor_for_spec(
                name,
                version,
                db_path,
                settings.model_specs,
            )
        )
        if predictor_factory is None
        else predictor_factory
    )
    if pipeline is None:
        default_predictor = make_predictor(
            settings.inference_params.model_name,
            settings.inference_params.model_version,
            settings.inference_params.db_path,
        )
        pipeline = InatInferencePipeline(
            sync=InatDataSynchronizer(
                db_path=settings.inference_params.db_path,
                photo_target_dir=settings.inference_params.photo_target_dir,
                sql_dir=settings.inference_params.sql_dir,
            ),
            predictor=default_predictor,
        )
    list_models = (
        (lambda: list_configured_models(settings.model_specs))
        if model_lister is None
        else model_lister
    )
    fetch_metadata = (
        fetch_inat_observation_metadata
        if metadata_fetcher is None
        else metadata_fetcher
    )
    photo_cache = PhotoCache(
        settings.photo_cache_dir,
        max_bytes=settings.photo_cache_max_bytes,
        max_age_seconds=settings.photo_cache_max_age_seconds,
    )
    inference_lock = Lock()
    predictor_cache: OrderedDict[tuple[str, int | None], object] = OrderedDict()
    default_key = (
        pipeline.predictor.model_name,
        pipeline.predictor.model_version,
    )
    predictor_cache[default_key] = pipeline.predictor

    def _resolve_predictor(model_name: str | None, model_version: int | None) -> None:
        target_name = model_name or pipeline.predictor.model_name
        target_version = (
            model_version
            if model_version is not None
            else (
                pipeline.predictor.model_version
                if target_name == pipeline.predictor.model_name
                else None
            )
        )
        key = (target_name, target_version)
        if (
            pipeline.predictor.model_name == target_name
            and pipeline.predictor.model_version == target_version
        ):
            return
        if key in predictor_cache:
            predictor_cache.move_to_end(key)
            pipeline.predictor = predictor_cache[key]
            return
        new_predictor = make_predictor(
            target_name, target_version, settings.inference_params.db_path
        )
        predictor_cache[key] = new_predictor
        if len(predictor_cache) > MAX_CACHED_PREDICTORS:
            predictor_cache.popitem(last=False)
        pipeline.predictor = new_predictor

    def _build_prediction_response(
        observation_id: int,
        observation_url: str,
        predictor,
        raw_row: list[float],
        binary_row: list[int],
        thresholds: list[float],
        observation_attention: dict[str, list[float]],
        photos: list[int],
    ) -> PredictionResponse:
        if predictor.model_version is None:
            raise RuntimeError(
                "The prediction pipeline did not resolve a model version."
            )
        if not (len(raw_row) == len(binary_row) == len(thresholds) == len(CLASS_ORDER)):
            raise RuntimeError("The prediction output does not match the class order.")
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
                    score=float(raw_row[index]),
                    threshold=float(thresholds[index]),
                    predicted=bool(binary_row[index]),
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

    def _run_one(
        observation_id: int,
        observation_url: str,
        model_name: str | None,
        model_version: int | None,
    ) -> PredictionResponse:
        with inference_lock:
            _resolve_predictor(model_name, model_version)
            photo_cache.prune()
            raw_predictions, binary_predictions, attention_weights = pipeline.execute(
                observation_url, IngestPhotosParams()
            )
            predictor = pipeline.predictor
            raw_values = np.asarray(raw_predictions).reshape(-1).tolist()
            binary_values = np.asarray(binary_predictions).reshape(-1).tolist()
            thresholds = np.asarray(predictor.class_thresholds).reshape(-1).tolist()
            photos = _photo_ids_for_observation(
                settings.inference_params.db_path, observation_id
            )
            photo_cache.prune(protected_photo_ids=set(photos))
            if len(attention_weights) != 1:
                raise RuntimeError(
                    "The prediction pipeline returned an unexpected observation count."
                )
            return _build_prediction_response(
                observation_id=observation_id,
                observation_url=observation_url,
                predictor=predictor,
                raw_row=raw_values,
                binary_row=binary_values,
                thresholds=thresholds,
                observation_attention=attention_weights[0],
                photos=photos,
            )

    def _run_batch_chunk(
        chunk_items: list[tuple[int, str]],
        model_name: str | None,
        model_version: int | None,
    ) -> list[dict]:
        events_by_idx: dict[int, dict] = {}
        valid_items: list[tuple[int, str, int, str]] = []
        for idx, raw_item in chunk_items:
            try:
                obs_id, obs_url = normalize_observation_input(raw_item)
                valid_items.append((idx, raw_item, obs_id, obs_url))
            except ValueError as exc:
                events_by_idx[idx] = {
                    "type": "item",
                    "index": idx,
                    "input": raw_item,
                    "status": "error",
                    "error": str(exc),
                }

        if valid_items:
            if hasattr(pipeline, "execute_batch"):
                try:
                    with inference_lock:
                        _resolve_predictor(model_name, model_version)
                        photo_cache.prune()
                        valid_obs_ids, raw_preds, bin_preds, att_list = (
                            pipeline.execute_batch(
                                [item[3] for item in valid_items],
                                IngestPhotosParams(),
                                rate=settings.download_rate,
                            )
                        )
                        predictor = pipeline.predictor
                        thresholds = (
                            np.asarray(predictor.class_thresholds).reshape(-1).tolist()
                        )
                        raw_rows = np.asarray(raw_preds).tolist()
                        bin_rows = np.asarray(bin_preds).tolist()
                        row_by_obs = {
                            obs_id: row_idx
                            for row_idx, obs_id in enumerate(valid_obs_ids)
                        }
                        protected_ids: set[int] = set()
                        for idx, raw_item, obs_id, obs_url in valid_items:
                            row_idx = row_by_obs.get(obs_id)
                            if row_idx is None:
                                events_by_idx[idx] = {
                                    "type": "item",
                                    "index": idx,
                                    "input": raw_item,
                                    "status": "error",
                                    "error": (
                                        "No eligible flowering-plant observation "
                                        "with usable photos was found."
                                    ),
                                }
                                continue
                            photos = _photo_ids_for_observation(
                                settings.inference_params.db_path, obs_id
                            )
                            protected_ids.update(photos)
                            res = _build_prediction_response(
                                observation_id=obs_id,
                                observation_url=obs_url,
                                predictor=predictor,
                                raw_row=raw_rows[row_idx],
                                binary_row=bin_rows[row_idx],
                                thresholds=thresholds,
                                observation_attention=att_list[row_idx],
                                photos=photos,
                            )
                            events_by_idx[idx] = {
                                "type": "item",
                                "index": idx,
                                "input": raw_item,
                                "status": "ok",
                                "result": res.model_dump(),
                            }
                        photo_cache.prune(protected_photo_ids=protected_ids)
                except (ObservationNotPredictableError, ModelLoadError) as exc:
                    for idx, raw_item, _, _ in valid_items:
                        events_by_idx[idx] = {
                            "type": "item",
                            "index": idx,
                            "input": raw_item,
                            "status": "error",
                            "error": str(exc),
                        }
            else:
                for idx, raw_item, obs_id, obs_url in valid_items:
                    try:
                        res = _run_one(obs_id, obs_url, model_name, model_version)
                        events_by_idx[idx] = {
                            "type": "item",
                            "index": idx,
                            "input": raw_item,
                            "status": "ok",
                            "result": res.model_dump(),
                        }
                    except (ObservationNotPredictableError, ModelLoadError) as exc:
                        events_by_idx[idx] = {
                            "type": "item",
                            "index": idx,
                            "input": raw_item,
                            "status": "error",
                            "error": str(exc),
                        }

        return [events_by_idx[idx] for idx, _ in chunk_items]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        load_fn = getattr(pipeline.predictor, "_load_model", None)
        if callable(load_fn):
            try:
                with inference_lock:
                    load_fn()
            except Exception as exc:  # pragma: no cover - defensive startup guard
                logger.warning("Failed to preload default model at startup: %s", exc)
        yield

    application = FastAPI(
        title="iNaturalist Phenology Predictor",
        description="Run the local phenology model for iNaturalist observations.",
        lifespan=lifespan,
    )
    cors_origins_raw = os.environ.get("INAT_APP_CORS_ORIGINS", "").strip()
    if cors_origins_raw:
        origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    if _STATIC_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(_STATIC_DIR)),
            name="static",
        )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(_INDEX_PATH.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/models", response_model=ModelsListResponse)
    def models() -> ModelsListResponse:
        return ModelsListResponse(
            active_model_name=pipeline.predictor.model_name,
            active_model_version=pipeline.predictor.model_version,
            models=list_models(),
        )

    @application.post("/api/models/load", response_model=ModelLoadResponse)
    def load_model(request: ModelLoadRequest) -> ModelLoadResponse:
        try:
            with inference_lock:
                _resolve_predictor(request.model_name, request.model_version)
                predictor = pipeline.predictor
                load_fn = getattr(predictor, "_load_model", None)
                already_loaded = getattr(
                    predictor, "_loaded_model_uri", None
                ) is not None or not callable(load_fn)
                t0 = time.perf_counter()
                if callable(load_fn):
                    load_fn()
                elapsed = time.perf_counter() - t0
                return ModelLoadResponse(
                    model_name=predictor.model_name,
                    model_version=predictor.model_version,
                    already_loaded=already_loaded,
                    load_seconds=round(elapsed, 3),
                )
        except ModelLoadError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        try:
            observation_id, observation_url = normalize_observation_input(request.url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            return _run_one(
                observation_id,
                observation_url,
                request.model_name,
                request.model_version,
            )
        except ObservationNotPredictableError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ModelLoadError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/predict/batch")
    def predict_batch(request: BatchPredictionRequest) -> StreamingResponse:
        cleaned = [u.strip() for u in request.urls if u.strip()]
        if not cleaned:
            raise HTTPException(
                status_code=422, detail="Provide at least one observation URL or ID."
            )

        def event_stream() -> Iterator[str]:
            total = len(cleaned)
            succeeded = 0
            failed = 0
            yield (
                json.dumps(
                    {
                        "type": "start",
                        "total": total,
                        "model_name": request.model_name
                        or pipeline.predictor.model_name,
                        "model_version": request.model_version,
                    }
                )
                + "\n"
            )
            indexed = list(enumerate(cleaned))
            for start in range(0, total, request.chunk_size):
                chunk = indexed[start : start + request.chunk_size]
                chunk_events = _run_batch_chunk(
                    chunk, request.model_name, request.model_version
                )
                for payload in chunk_events:
                    if payload["status"] == "ok":
                        succeeded += 1
                    else:
                        failed += 1
                    yield json.dumps(payload) + "\n"
            yield (
                json.dumps(
                    {
                        "type": "done",
                        "total": total,
                        "succeeded": succeeded,
                        "failed": failed,
                    }
                )
                + "\n"
            )

        return StreamingResponse(
            event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.get("/api/history", response_model=HistoryListResponse)
    def history(
        limit: int = Query(default=25, ge=1, le=200),
        model_name: str | None = Query(default=None),
        taxon_id: int | None = Query(default=None),
        since: str | None = Query(default=None),
        until: str | None = Query(default=None),
        label: list[str] | None = Query(default=None),
    ) -> HistoryListResponse:
        entries, available_models = _query_history(
            settings.inference_params.db_path,
            limit=limit,
            model_name=model_name,
            taxon_id=taxon_id,
            since=since,
            until=until,
            labels=label,
        )
        return HistoryListResponse(
            entries=entries,
            available_models=available_models,
        )

    @application.get("/api/history/{observation_id}", response_model=PredictionResponse)
    def history_detail(
        observation_id: int,
        model_uri: str | None = Query(default=None),
    ) -> PredictionResponse:
        detail = _query_history_detail(
            settings.inference_params.db_path,
            observation_id=observation_id,
            model_uri=model_uri,
        )
        if detail is None:
            raise HTTPException(
                status_code=404,
                detail="Prediction history entry not found.",
            )
        return detail

    @application.get(
        "/api/observations/{observation_id}/metadata",
        response_model=ObservationMetadataResponse,
    )
    def observation_metadata(observation_id: int) -> ObservationMetadataResponse:
        return fetch_metadata(observation_id)

    @application.get("/api/photos/{photo_id}/original", include_in_schema=False)
    def original_photo(photo_id: int) -> FileResponse:
        photo_path = _fetch_original_photo(photo_id, settings.photo_cache_dir)
        if photo_path is None:
            photo_path = photo_cache.find_photo(photo_id)
        if photo_path is None:
            raise HTTPException(
                status_code=404,
                detail="This photo is no longer cached. Run the prediction again.",
            )
        media_type = mimetypes.guess_type(photo_path.name)[0]
        return FileResponse(photo_path, media_type=media_type)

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
    """Run the Uvicorn server."""
    uvicorn.run(
        "plant_pheno.app:app",
        host=os.environ.get("INAT_APP_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    run()
