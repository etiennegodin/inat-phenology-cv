from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from plant_pheno.app import AppSettings, create_app
from plant_pheno.config import InferenceParams
from plant_pheno.inference.photo_cache import PhotoCache
from plant_pheno.inference.pipeline import ObservationNotPredictableError
from plant_pheno.inference.sync import InatDataSynchronizer
from plant_pheno.inference.urls import parse_observation_url


class FakePipeline:
    def __init__(self, db_path: str) -> None:
        self.predictor = SimpleNamespace(
            model_name="test-model",
            model_version=4,
            model_uri="models:/test-model/4",
            class_thresholds=np.array([0.5, 0.4, 0.6]),
        )
        self.db_path = db_path
        self.urls: list[str] = []
        self.error: Exception | None = None

    def execute(self, url: str, _photo_params):
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        return (
            np.array([[0.8, 0.2, 0.6]]),
            np.array([[1, 0, 1]]),
            [
                {
                    "Flowering": [0.75, 0.25],
                    "Fruiting": [0.4, 0.6],
                    "Flower_Budding": [0.3, 0.7],
                }
            ],
        )


@pytest.fixture
def app_setup(tmp_path: Path):
    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE SCHEMA serving")
        con.execute(
            """
            CREATE TABLE serving.photos (
                photo_id BIGINT,
                observation_id BIGINT
            )
            """
        )
        con.executemany(
            "INSERT INTO serving.photos VALUES (?, ?)",
            [(104, 42), (103, 42)],
        )

    Image.new("RGB", (8, 8), color=(20, 80, 40)).save(photo_dir / "103.jpg")
    Image.new("RGB", (8, 8), color=(20, 80, 40)).save(photo_dir / "104.jpg")
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=str(db_path),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
        photo_cache_max_bytes=1024,
        photo_cache_max_age_seconds=60 * 60,
    )
    pipeline = FakePipeline(str(db_path))
    return create_app(settings=settings, pipeline=pipeline), pipeline, photo_dir


def test_parse_observation_url_normalizes_supported_urls():
    assert parse_observation_url(
        " www.inaturalist.ca/observations/409673980?source=share "
    ) == (
        409673980,
        "https://www.inaturalist.ca/observations/409673980",
    )
    assert parse_observation_url("http://inaturalist.org/observations/17/") == (
        17,
        "https://inaturalist.org/observations/17",
    )


@pytest.mark.parametrize(
    "url",
    [
        "",
        "https://example.com/observations/12",
        "https://www.inaturalist.ca/observations/not-an-id",
        "https://user@www.inaturalist.ca/observations/12",
        "https://www.inaturalist.ca/users/12",
    ],
)
def test_parse_observation_url_rejects_unsupported_inputs(url: str):
    with pytest.raises(ValueError):
        parse_observation_url(url)


def test_prediction_endpoint_returns_scores_and_sorted_photo_attention(app_setup):
    application, pipeline, _ = app_setup

    with TestClient(application) as client:
        response = client.post(
            "/api/predict",
            json={"url": "https://www.inaturalist.ca/observations/42"},
        )

    assert response.status_code == 200
    result = response.json()
    assert result["observation_id"] == 42
    assert result["model_uri"] == "models:/test-model/4"
    assert [label["name"] for label in result["labels"]] == [
        "Flowering",
        "Fruiting",
        "Flower_Budding",
    ]
    assert result["labels"][0] == {
        "name": "Flowering",
        "score": pytest.approx(0.8),
        "threshold": pytest.approx(0.5),
        "predicted": True,
    }
    assert [photo["photo_id"] for photo in result["photos"]] == [103, 104]
    assert result["photos"][0]["attention"]["Flowering"] == pytest.approx(0.75)
    assert pipeline.urls == ["https://www.inaturalist.ca/observations/42"]


def test_prediction_endpoint_rejects_invalid_url_without_running_pipeline(app_setup):
    application, pipeline, _ = app_setup

    with TestClient(application) as client:
        response = client.post(
            "/api/predict", json={"url": "https://example.com/observations/42"}
        )

    assert response.status_code == 422
    assert pipeline.urls == []


def test_prediction_endpoint_reports_observations_that_cannot_be_scored(app_setup):
    application, pipeline, _ = app_setup
    pipeline.error = ObservationNotPredictableError("No eligible observation.")

    with TestClient(application) as client:
        response = client.post(
            "/api/predict",
            json={"url": "https://www.inaturalist.ca/observations/42"},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "No eligible observation."


def test_photo_endpoint_serves_cached_image(app_setup):
    application, _, _ = app_setup

    with TestClient(application) as client:
        response = client.get("/api/photos/103")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


def test_homepage_contains_prediction_form(app_setup):
    application, _, _ = app_setup

    with TestClient(application) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "Observation URL" in response.text
    assert "Print results" in response.text


def test_photo_cache_prunes_by_age_and_size_but_keeps_protected_photos(tmp_path):
    cache = PhotoCache(tmp_path, max_bytes=5, max_age_seconds=100)
    old_photo = tmp_path / "101.jpg"
    newest_photo = tmp_path / "102.png"
    excess_photo = tmp_path / "103.jpeg"
    unrelated_file = tmp_path / "keep.txt"
    old_photo.write_bytes(b"1234")
    newest_photo.write_bytes(b"5678")
    excess_photo.write_bytes(b"abcd")
    unrelated_file.write_text("do not delete", encoding="utf-8")
    now = 10_000.0
    old_time = now - 200
    os.utime(old_photo, (old_time, old_time))
    os.utime(excess_photo, (now - 2, now - 2))
    os.utime(newest_photo, (now - 1, now - 1))

    removed = cache.prune(now=now, protected_photo_ids={102})

    assert removed == [101, 103]
    assert not old_photo.exists()
    assert newest_photo.exists()
    assert not excess_photo.exists()
    assert unrelated_file.exists()


def test_load_settings_uses_environment_overrides(tmp_path):
    from plant_pheno.app import load_settings

    settings = load_settings(
        {
            "INAT_APP_MODEL_NAME": "selected-model",
            "INAT_APP_MODEL_VERSION": "6",
            "INAT_APP_DB_PATH": str(tmp_path / "serving.duckdb"),
            "INAT_APP_SQL_DIR": str(tmp_path / "queries"),
            "INAT_APP_PHOTO_CACHE_DIR": str(tmp_path / "photos"),
            "INAT_APP_PHOTO_CACHE_MAX_BYTES": "2048",
            "INAT_APP_PHOTO_CACHE_MAX_AGE_DAYS": "3",
        }
    )

    assert settings.inference_params.model_name == "selected-model"
    assert settings.inference_params.model_version == 6
    assert settings.inference_params.db_path == str(tmp_path / "serving.duckdb")
    assert settings.inference_params.sql_dir == str(tmp_path / "queries")
    assert settings.photo_cache_dir == tmp_path / "photos"
    assert settings.photo_cache_max_bytes == 2048
    assert settings.photo_cache_max_age_seconds == 3 * 24 * 60 * 60


def test_sync_uses_existing_jpeg_or_png_extensions(tmp_path):
    sync = InatDataSynchronizer(
        db_path=str(tmp_path / "inference.duckdb"),
        photo_target_dir=str(tmp_path),
        sql_dir="queries",
    )
    photo = tmp_path / "77.jpeg"
    photo.write_bytes(b"photo")

    assert sync._photo_path(77) == str(photo)
    assert sync._format_observations_ids(
        ["https://www.inaturalist.ca/observations/42"]
    ) == [42]
