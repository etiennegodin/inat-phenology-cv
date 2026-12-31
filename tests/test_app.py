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
    html = response.text
    assert "Observation URL" in html
    assert 'value="https://www.inaturalist.org/observations/231424598"' in html
    assert "Print results" not in html
    assert "theme-toggle" not in html
    assert "zoom-btn" not in html
    assert "single-stats-details" not in html
    assert "github.com/etiennegodin/inat-phenology-cv" in html
    assert "Model Performance" in html
    assert 'id="model-status-banner"' in html
    assert 'id="model-load-spinner"' in html
    assert 'id="tab-settings"' in html
    assert html.index('id="labels-title"') < html.index('id="metadata-section"')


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


def test_models_endpoint_lists_registered_models(tmp_path: Path):
    from plant_pheno.app import ModelVersionInfo, RegisteredModelInfo

    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=str(db_path),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
    )
    pipeline = FakePipeline(str(db_path))
    app = create_app(
        settings=settings,
        pipeline=pipeline,
        model_lister=lambda: [
            RegisteredModelInfo(
                name="pheno-dinov3",
                versions=[ModelVersionInfo(version=2, aliases=["prod"])],
            )
        ],
    )

    with TestClient(app) as client:
        response = client.get("/api/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["active_model_name"] == "test-model"
    assert payload["active_model_version"] == 4
    assert payload["models"][0]["name"] == "pheno-dinov3"
    assert payload["models"][0]["versions"][0]["version"] == 2


def test_prediction_switches_model_using_predictor_factory(app_setup, tmp_path: Path):
    _, pipeline, photo_dir = app_setup
    db_path = pipeline.db_path
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=db_path,
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
    )
    created: list[tuple[str, int | None]] = []

    def fake_factory(name: str, version: int | None, _db: str):
        created.append((name, version))
        return SimpleNamespace(
            model_name=name,
            model_version=version or 9,
            model_uri=f"models:/{name}/{version or 9}",
            class_thresholds=np.array([0.5, 0.5, 0.5]),
        )

    app = create_app(
        settings=settings,
        pipeline=pipeline,
        predictor_factory=fake_factory,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            json={
                "url": "42",
                "model_name": "other-model",
                "model_version": 2,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert created == [("other-model", 2)]
    assert data["model_name"] == "other-model"
    assert data["model_version"] == 2
    assert data["observation_id"] == 42


def test_batch_prediction_streams_ndjson_with_mixed_results(app_setup):
    import json

    application, pipeline, _ = app_setup

    with TestClient(application) as client:
        response = client.post(
            "/api/predict/batch",
            json={
                "urls": [
                    "https://www.inaturalist.ca/observations/42",
                    "https://example.com/bad/99",
                ]
            },
        )

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.strip().splitlines()]
    assert events[0]["type"] == "start"
    assert events[0]["total"] == 2
    assert events[1]["type"] == "item"
    assert events[1]["status"] == "ok"
    assert events[1]["result"]["observation_id"] == 42
    assert events[2]["type"] == "item"
    assert events[2]["status"] == "error"
    assert events[3] == {"type": "done", "total": 2, "succeeded": 1, "failed": 1}
    assert len(pipeline.urls) == 1


def test_history_endpoints_return_saved_predictions_and_detail(app_setup):
    application, pipeline, _ = app_setup
    with duckdb.connect(pipeline.db_path) as con:
        con.execute(
            """
            CREATE TABLE serving.models (
                model_id INT PRIMARY KEY,
                class_name VARCHAR,
                model_name VARCHAR,
                model_version INT,
                model_uri VARCHAR,
                thresholds FLOAT[]
            )
            """
        )
        con.execute(
            """
            CREATE TABLE serving.predictions (
                observation_id BIGINT NOT NULL,
                model_id INT NOT NULL,
                raw_preds FLOAT[],
                bin_preds INT[],
                predicted_at TIMESTAMP DEFAULT now(),
                PRIMARY KEY (observation_id, model_id)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE serving.prediction_attention_weights (
                observation_id BIGINT NOT NULL,
                model_id INTEGER NOT NULL,
                class_name VARCHAR NOT NULL,
                weights FLOAT[],
                predicted_at TIMESTAMP DEFAULT now(),
                PRIMARY KEY (observation_id, model_id, class_name)
            )
            """
        )
        con.execute(
            """
            INSERT INTO serving.models
            VALUES (1, NULL, 'test-model', 4, 'models:/test-model/4', [0.5, 0.4, 0.6])
            """
        )
        con.execute(
            """
            INSERT INTO serving.predictions
                (observation_id, model_id, raw_preds, bin_preds)
            VALUES (42, 1, [0.8, 0.2, 0.7], [1, 0, 1])
            """
        )
        con.executemany(
            """
            INSERT INTO serving.prediction_attention_weights
                (observation_id, model_id, class_name, weights)
            VALUES (?, ?, ?, ?)
            """,
            [
                (42, 1, "Flowering", [0.7, 0.3]),
                (42, 1, "Fruiting", [0.4, 0.6]),
                (42, 1, "Flower_Budding", [0.2, 0.8]),
            ],
        )

    with TestClient(application) as client:
        list_res = client.get("/api/history")
        detail_res = client.get(
            "/api/history/42", params={"model_uri": "models:/test-model/4"}
        )

    assert list_res.status_code == 200
    entries = list_res.json()["entries"]
    assert len(entries) == 1
    assert entries[0]["observation_id"] == 42
    assert entries[0]["model_name"] == "test-model"
    assert entries[0]["thumbnail_url"] == "/api/photos/103"

    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["observation_id"] == 42
    assert [p["photo_id"] for p in detail["photos"]] == [103, 104]
    assert detail["photos"][0]["attention"]["Flowering"] == pytest.approx(0.7)


def test_history_endpoint_supports_filters(app_setup):
    application, pipeline, _ = app_setup
    with duckdb.connect(pipeline.db_path) as con:
        con.execute(
            """
            CREATE TABLE serving.observations (
                observation_id BIGINT PRIMARY KEY,
                taxon BIGINT
            )
            """
        )
        con.execute(
            """
            CREATE TABLE serving.models (
                model_id INT PRIMARY KEY,
                class_name VARCHAR,
                model_name VARCHAR,
                model_version INT,
                model_uri VARCHAR,
                thresholds FLOAT[]
            )
            """
        )
        con.execute(
            """
            CREATE TABLE serving.predictions (
                observation_id BIGINT,
                model_id INT,
                raw_preds FLOAT[],
                bin_preds INT[],
                predicted_at TIMESTAMP
            )
            """
        )
        con.executemany(
            "INSERT INTO serving.observations VALUES (?, ?)",
            [(10, 50712), (20, 99999)],
        )
        con.executemany(
            "INSERT INTO serving.models VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, "Pheno", "model-a", 1, "models:/model-a/1", [0.5, 0.5, 0.5]),
                (2, "Pheno", "model-b", 1, "models:/model-b/1", [0.5, 0.5, 0.5]),
            ],
        )
        con.executemany(
            "INSERT INTO serving.predictions VALUES (?, ?, ?, ?, ?)",
            [
                (10, 1, [0.9, 0.1, 0.2], [1, 0, 0], "2026-12-30 12:00:00"),
                (20, 2, [0.2, 0.8, 0.7], [0, 1, 1], "2026-12-01 12:00:00"),
            ],
        )

    with TestClient(application) as client:
        all_res = client.get("/api/history").json()
        assert all_res["available_models"] == ["model-a", "model-b"]
        assert [e["taxon_id"] for e in all_res["entries"]] == [50712, 99999]

        by_model = client.get("/api/history", params={"model_name": "model-b"}).json()
        assert [e["observation_id"] for e in by_model["entries"]] == [20]

        by_taxon = client.get("/api/history", params={"taxon_id": 50712}).json()
        assert [e["observation_id"] for e in by_taxon["entries"]] == [10]

        by_time = client.get(
            "/api/history", params={"since": "2026-12-20 00:00:00"}
        ).json()
        assert [e["observation_id"] for e in by_time["entries"]] == [10]

        by_labels = client.get(
            "/api/history", params=[("label", "Fruiting"), ("label", "Flower_Budding")]
        ).json()
        assert [e["observation_id"] for e in by_labels["entries"]] == [20]


def test_static_assets_are_served(app_setup):
    application, _, _ = app_setup

    with TestClient(application) as client:
        css_res = client.get("/static/styles.css")
        js_res = client.get("/static/app.js")

    assert css_res.status_code == 200
    assert js_res.status_code == 200
    assert "--accent" in css_res.text
    assert "/api/predict/batch" in js_res.text


def test_batch_prediction_uses_chunked_execute_batch(tmp_path: Path):
    import json

    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE SCHEMA serving")
        con.execute(
            "CREATE TABLE serving.photos (photo_id BIGINT, observation_id BIGINT)"
        )
        con.executemany(
            "INSERT INTO serving.photos VALUES (?, ?)",
            [(101, 10), (102, 20)],
        )

    class BatchFakePipeline:
        def __init__(self) -> None:
            self.predictor = SimpleNamespace(
                model_name="test-model",
                model_version=4,
                model_uri="models:/test-model/4",
                class_thresholds=np.array([0.5, 0.4, 0.6]),
            )
            self.calls: list[list[str]] = []

        def execute_batch(self, urls: list[str], _photo_params, rate: int = 10):
            self.calls.append(list(urls))
            # Pretend observation 30 was filtered out as non-angiosperm
            return (
                [10, 20],
                np.array([[0.9, 0.1, 0.2], [0.2, 0.8, 0.3]]),
                np.array([[1, 0, 0], [0, 1, 0]]),
                [
                    {"Flowering": [1.0], "Fruiting": [1.0], "Flower_Budding": [1.0]},
                    {"Flowering": [1.0], "Fruiting": [1.0], "Flower_Budding": [1.0]},
                ],
            )

    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=str(db_path),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
    )
    batch_pipeline = BatchFakePipeline()
    app = create_app(settings=settings, pipeline=batch_pipeline)

    with TestClient(app) as client:
        response = client.post(
            "/api/predict/batch",
            json={"urls": ["10", "20", "30"], "chunk_size": 8},
        )

    assert response.status_code == 200
    assert len(batch_pipeline.calls) == 1
    assert len(batch_pipeline.calls[0]) == 3

    events = [json.loads(line) for line in response.text.strip().splitlines()]
    items = [e for e in events if e["type"] == "item"]
    assert [i["status"] for i in items] == ["ok", "ok", "error"]
    assert items[0]["result"]["observation_id"] == 10
    assert items[1]["result"]["observation_id"] == 20
    assert events[-1] == {"type": "done", "total": 3, "succeeded": 2, "failed": 1}


def test_sync_skips_photo_downloads_for_non_angiosperms(tmp_path: Path, monkeypatch):
    import pandas as pd

    from plant_pheno.config import ANGIOSPERMAE_ID

    sync = InatDataSynchronizer(
        db_path=str(tmp_path / "inference.duckdb"),
        photo_target_dir=str(tmp_path),
        sql_dir="queries",
    )
    monkeypatch.setattr(sync, "_fetch_stage_observations", lambda _obs_ids: None)
    monkeypatch.setattr(
        sync,
        "_get_photo_ids",
        lambda _obs_ids: pd.DataFrame(
            [
                {
                    "observation_id": 1,
                    "uuid": "u1",
                    "ancestor_ids": [1, ANGIOSPERMAE_ID],
                    "photo_id": 101,
                },
                {
                    "observation_id": 2,
                    "uuid": "u2",
                    "ancestor_ids": [1, 999999],
                    "photo_id": 102,
                },
            ]
        ),
    )
    monkeypatch.setattr(
        sync,
        "_filter_local_photos",
        lambda df: df[["photo_id"]],
    )
    downloaded: list[int] = []
    monkeypatch.setattr(
        sync,
        "download_photos",
        lambda photo_ids, **_kwargs: downloaded.extend(photo_ids),
    )

    result = sync.prepare_observation_records(
        [
            "https://www.inaturalist.org/observations/1",
            "https://www.inaturalist.org/observations/2",
        ]
    )

    assert downloaded == [101]
    assert result["observation_id"].tolist() == [1]


def test_observation_metadata_endpoint_and_parser(tmp_path: Path, monkeypatch):
    from plant_pheno import app as app_module
    from plant_pheno.app import (
        ObservationMetadataResponse,
        PhenologyHistogram,
        fetch_inat_observation_metadata,
    )

    def fake_fetch_json(url: str, timeout: float = 8.0):
        if "/observations/42" in url and "histogram" not in url:
            return {
                "results": [
                    {
                        "observed_on": "2025-05-14",
                        "place_guess": "Montreal, QC, Canada",
                        "taxon": {
                            "id": 47604,
                            "name": "Trillium grandiflorum",
                            "preferred_common_name": "White Trillium",
                        },
                    }
                ]
            }
        if "term_value_id=13" in url:
            return {"results": {"month_of_year": {"5": 120, "6": 40}}}
        if "term_value_id=14" in url:
            return {"results": {"month_of_year": {"7": 55}}}
        return {"results": {"month_of_year": {"4": 30}}}

    monkeypatch.setattr(app_module, "_fetch_inat_json", fake_fetch_json)
    parsed = fetch_inat_observation_metadata(42)

    assert parsed.species_name == "Trillium grandiflorum"
    assert parsed.common_name == "White Trillium"
    assert parsed.observed_month == 5
    assert parsed.place_guess == "Montreal, QC, Canada"
    assert parsed.histogram is not None
    assert parsed.histogram.flowering[4] == 120
    assert parsed.histogram.fruiting[6] == 55
    assert parsed.histogram.flower_budding[3] == 30

    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=str(db_path),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
    )
    app = create_app(
        settings=settings,
        pipeline=FakePipeline(str(db_path)),
        metadata_fetcher=lambda obs_id: ObservationMetadataResponse(
            observation_id=obs_id,
            species_name="Trillium grandiflorum",
            observed_month=5,
            histogram=PhenologyHistogram(
                months=list(range(1, 13)),
                flowering=[0] * 12,
                fruiting=[0] * 12,
                flower_budding=[0] * 12,
            ),
        ),
    )

    with TestClient(app) as client:
        res = client.get("/api/observations/42/metadata")
        html = client.get("/").text

    assert res.status_code == 200
    assert res.json()["species_name"] == "Trillium grandiflorum"
    assert "single-halt" in html
    assert "batch-halt" in html
    assert "photo-modal" in html
    assert "back-button" in html
    assert "histogram-container" in html


def test_original_photo_endpoint_serves_cached_original_or_fallback(
    app_setup, monkeypatch
):
    from plant_pheno import app as app_module

    application, _, photo_dir = app_setup
    monkeypatch.setattr(
        app_module.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            app_module.urllib.error.URLError("offline")
        ),
    )

    with TestClient(application) as client:
        fallback_res = client.get("/api/photos/103/original")
        assert fallback_res.status_code == 200
        assert fallback_res.headers["content-type"] == "image/jpeg"

        originals_dir = photo_dir / "originals"
        originals_dir.mkdir()
        (originals_dir / "103.png").write_bytes(b"full-res-bytes")
        original_res = client.get("/api/photos/103/original")
        assert original_res.status_code == 200
        assert original_res.headers["content-type"] == "image/png"
        assert original_res.content == b"full-res-bytes"


def test_app_lifespan_preloads_default_model_at_startup(tmp_path: Path):
    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=str(db_path),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
    )
    loaded = []
    pipeline = FakePipeline(str(db_path))
    pipeline.predictor._load_model = lambda: loaded.append("loaded")

    app = create_app(settings=settings, pipeline=pipeline)
    assert loaded == []
    with TestClient(app):
        assert loaded == ["loaded"]


def test_models_load_endpoint_reports_loading_state(tmp_path: Path):
    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="test-model",
            model_version=4,
            db_path=str(db_path),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
    )
    pipeline = FakePipeline(str(db_path))
    pipeline.predictor._loaded_model_uri = None

    def fake_load():
        pipeline.predictor._loaded_model_uri = "models:/test-model/4"

    pipeline.predictor._load_model = fake_load
    app = create_app(settings=settings, pipeline=pipeline)

    with TestClient(app) as client:
        # Reset after lifespan preload to test cold-load vs warm-load
        pipeline.predictor._loaded_model_uri = None
        first = client.post(
            "/api/models/load",
            json={"model_name": "test-model", "model_version": 4},
        )
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["model_name"] == "test-model"
        assert first_body["model_version"] == 4
        assert first_body["already_loaded"] is False
        assert first_body["load_seconds"] >= 0.0

        second = client.post(
            "/api/models/load",
            json={"model_name": "test-model", "model_version": 4},
        )
        assert second.status_code == 200
        assert second.json()["already_loaded"] is True
