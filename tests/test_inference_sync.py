import pandas as pd
import pytest

from plant_pheno.config import ANGIOSPERMAE_ID
from plant_pheno.data import DuckDBAdapter
from plant_pheno.inference.sync import InatDataSynchronizer


def test_inference_sql_loader_uses_serving_query_folder(tmp_path):
    query_dir = tmp_path / "queries"
    serving_query_dir = query_dir / "serving"
    serving_query_dir.mkdir(parents=True)
    (serving_query_dir / "init.sql").write_text(
        "CREATE TABLE sample AS SELECT 42 AS value"
    )
    synchronizer = InatDataSynchronizer(
        str(tmp_path / "inference.duckdb"),
        str(tmp_path / "photos"),
        str(query_dir),
    )

    with DuckDBAdapter(str(tmp_path / "inference.duckdb")) as con:
        sql = synchronizer._init_sql_api(con)
        sql.execute("init")
        result = sql.fetch_df_query("SELECT value FROM sample")

    assert result["value"].tolist() == [42]


def test_format_observation_ids_accepts_single_and_multiple_urls(tmp_path):
    synchronizer = InatDataSynchronizer("unused.duckdb", str(tmp_path), "unused")

    assert synchronizer._format_observations_ids(
        [
            "https://www.inaturalist.org/observations/12",
            "https://www.inaturalist.ca/observations/34",
        ]
    ) == [12, 34]
    assert synchronizer._format_observations_ids(
        ["https://www.inaturalist.org/observations/56"]
    ) == [56]


def test_format_observation_ids_rejects_non_inaturalist_urls(tmp_path):
    synchronizer = InatDataSynchronizer("unused.duckdb", str(tmp_path), "unused")

    with pytest.raises(ValueError, match="iNaturalist"):
        synchronizer._format_observations_ids(["https://example/34"])


def test_filter_local_photos_returns_missing_and_updates_downloaded_flags(tmp_path):
    db_path = tmp_path / "inference.duckdb"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    (photo_dir / "101.jpg").write_bytes(b"existing photo")
    (photo_dir / "202.png").write_bytes(b"existing photo")

    with DuckDBAdapter(str(db_path)) as con:
        con.execute("CREATE SCHEMA serving")
        con.execute(
            """
            CREATE TABLE serving.photos (
                photo_id BIGINT PRIMARY KEY,
                downloaded BOOLEAN
            )
            """
        )
        con.execute(
            "INSERT INTO serving.photos VALUES (101, NULL), (202, NULL), (303, NULL)"
        )

    synchronizer = InatDataSynchronizer(
        str(db_path),
        str(photo_dir),
        "unused",
    )
    photos = pd.DataFrame({"photo_id": [101, 202, 303]})

    missing = synchronizer._filter_local_photos(photos)

    assert missing is not None
    assert missing["photo_id"].tolist() == [303]
    with DuckDBAdapter(str(db_path)) as con:
        downloaded = con.execute(
            "SELECT photo_id, downloaded FROM serving.photos ORDER BY photo_id"
        ).fetchall()

    assert downloaded == [(101, True), (202, True), (303, False)]


def test_prepare_observation_records_groups_paths_and_downloads_only_missing(
    tmp_path, monkeypatch
):
    synchronizer = InatDataSynchronizer(
        "unused.duckdb",
        str(tmp_path / "photos"),
        "unused",
    )
    fetched_ids = []
    photo_query_ids = []
    download_calls = []
    photos = pd.DataFrame(
        [
            {
                "observation_id": 2,
                "uuid": "uuid-2",
                "ancestor_ids": [1, ANGIOSPERMAE_ID],
                "photo_id": 20,
            },
            {
                "observation_id": 1,
                "uuid": "uuid-1",
                "ancestor_ids": [ANGIOSPERMAE_ID],
                "photo_id": 12,
            },
            {
                "observation_id": 1,
                "uuid": "uuid-1",
                "ancestor_ids": [ANGIOSPERMAE_ID],
                "photo_id": 11,
            },
        ]
    )

    monkeypatch.setattr(
        synchronizer,
        "_fetch_stage_observations",
        lambda ids: fetched_ids.extend(ids),
    )

    def get_photo_ids(ids):
        photo_query_ids.extend(ids)
        return photos.copy()

    monkeypatch.setattr(synchronizer, "_get_photo_ids", get_photo_ids)
    monkeypatch.setattr(
        synchronizer,
        "_filter_local_photos",
        lambda df: df[df["photo_id"] == 12],
    )
    monkeypatch.setattr(
        synchronizer,
        "download_photos",
        lambda **kwargs: download_calls.append(kwargs),
    )

    result = synchronizer.prepare_observation_records(
        [
            "https://www.inaturalist.org/observations/2",
            "https://www.inaturalist.org/observations/1",
        ],
        rate=7,
    )

    assert fetched_ids == [2, 1]
    assert photo_query_ids == [2, 1]
    assert len(download_calls) == 1
    assert download_calls[0]["photo_ids"] == [12]
    assert download_calls[0]["rate"] == 7
    assert result.to_dict("records") == [
        {
            "observation_id": 1,
            "uuid": "uuid-1",
            "ancestor_ids": [ANGIOSPERMAE_ID],
            "paths": [
                f"{tmp_path}/photos/11.jpg",
                f"{tmp_path}/photos/12.jpg",
            ],
        },
        {
            "observation_id": 2,
            "uuid": "uuid-2",
            "ancestor_ids": [1, ANGIOSPERMAE_ID],
            "paths": [f"{tmp_path}/photos/20.jpg"],
        },
    ]
