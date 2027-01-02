import hashlib
import json
from pathlib import Path

import duckdb
import pytest
from inat_dataset_tools.sql_pipeline import SQLPipelineRunner, load_pipeline_config

from plant_pheno.data.gbif_dataset import (
    ALL_SPLITS,
    export_split_parquets,
    freeze_split_manifest,
    generate_split_manifest,
    reconcile_export_with_photos,
)


def _create_source_database(path: Path) -> dict[str, str]:
    memberships = {
        "train": "train.main",
        "val": "train.main",
        "test": "train.main",
        "test_geo_1": "tests.geo1",
        "test_geo_2": "tests.geo2",
        "test_geo_3": "tests.geo3",
        "test_geo_4": "tests.geo4",
        "test_species": "tests.species",
    }
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA staging")
        con.execute(
            """
            CREATE TABLE staging.candidates (
                gbifID BIGINT,
                recordedBy VARCHAR,
                label INTEGER[]
            )
            """
        )
        con.execute("CREATE SCHEMA train")
        con.execute("CREATE TABLE train.main (gbifID BIGINT, split VARCHAR)")
        con.execute("CREATE SCHEMA tests")
        split_ids = {
            "train": [1, 2],
            "val": [3],
            "test": [4],
            "test_geo_1": [5],
            "test_geo_2": [6],
            "test_geo_3": [7],
            "test_geo_4": [8],
            "test_species": [9],
        }
        for split, table in memberships.items():
            if split.startswith("test_"):
                con.execute(f"CREATE TABLE {table} (gbifID BIGINT)")
                con.executemany(
                    f"INSERT INTO {table} VALUES (?)",
                    [(gbif_id,) for gbif_id in split_ids[split]],
                )
            else:
                con.executemany(
                    "INSERT INTO train.main VALUES (?, ?)",
                    [(gbif_id, split) for gbif_id in split_ids[split]],
                )
        con.executemany(
            "INSERT INTO staging.candidates VALUES (?, ?, ?)",
            [
                (gbif_id, f"observer-{gbif_id}", [gbif_id % 2, 0, 1])
                for gbif_id in range(1, 10)
            ],
        )
    return {split: table for split, table in memberships.items()}


def test_freeze_manifest_preserves_all_existing_memberships(tmp_path: Path):
    database = tmp_path / "source.duckdb"
    manifest_path = tmp_path / "splits.parquet"
    _create_source_database(database)

    metadata = freeze_split_manifest(database, manifest_path, source_id="gbif-v1")

    with duckdb.connect() as con:
        rows = con.execute(
            "SELECT gbifID, split FROM read_parquet(?) ORDER BY gbifID",
            [str(manifest_path)],
        ).fetchall()
    assert rows == [
        (1, "train"),
        (2, "train"),
        (3, "val"),
        (4, "test"),
        (5, "test_geo_1"),
        (6, "test_geo_2"),
        (7, "test_geo_3"),
        (8, "test_geo_4"),
        (9, "test_species"),
    ]
    assert set(metadata["split_counts"]) == set(ALL_SPLITS)
    assert metadata["assignment_count"] == 9
    assert metadata["core_observer_overlap_groups"] == 0
    assert metadata["source_id"] == "gbif-v1"
    assert (
        json.loads(manifest_path.with_suffix(".json").read_text())["manifest_sha256"]
        == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    )


def test_freeze_manifest_rejects_core_observer_overlap(tmp_path: Path):
    database = tmp_path / "source.duckdb"
    _create_source_database(database)
    with duckdb.connect(str(database)) as con:
        con.execute(
            "UPDATE staging.candidates SET recordedBy = 'shared' WHERE gbifID IN (1, 3)"
        )

    with pytest.raises(ValueError, match="share 1 observers"):
        freeze_split_manifest(database, tmp_path / "invalid.parquet")


def _create_generation_database(path: Path) -> None:
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA staging")
        con.execute(
            """
            CREATE TABLE staging.candidates (
                gbifID BIGINT,
                recordedBy VARCHAR,
                label INTEGER[]
            )
            """
        )
        con.execute("CREATE SCHEMA train")
        con.execute(
            """
            CREATE TABLE train.candidates_capped (
                gbifID BIGINT,
                recordedBy VARCHAR,
                label INTEGER[]
            )
            """
        )
        con.execute("CREATE SCHEMA tests")
        con.executemany(
            "INSERT INTO staging.candidates VALUES (?, ?, ?)",
            [
                (gbif_id, f"observer-{gbif_id}", [gbif_id % 2, 0, 1])
                for gbif_id in range(1, 106)
            ],
        )
        con.executemany(
            "INSERT INTO train.candidates_capped VALUES (?, ?, ?)",
            [
                (gbif_id, f"observer-{gbif_id}", [gbif_id % 2, 0, 1])
                for gbif_id in range(1, 101)
            ],
        )
        for split_num in range(1, 5):
            con.execute(f"CREATE TABLE tests.geo{split_num} (gbifID BIGINT)")
            con.execute(
                f"INSERT INTO tests.geo{split_num} VALUES (?)",
                [100 + split_num],
            )
        con.execute("CREATE TABLE tests.species (gbifID BIGINT)")
        con.execute("INSERT INTO tests.species VALUES (105)")


def test_new_version_generation_is_reproducible(tmp_path: Path):
    database = tmp_path / "generation.duckdb"
    first_manifest = tmp_path / "v2-first.parquet"
    second_manifest = tmp_path / "v2-second.parquet"
    _create_generation_database(database)

    first_metadata = generate_split_manifest(
        database, first_manifest, source_id="gbif-v2"
    )
    second_metadata = generate_split_manifest(
        database, second_manifest, source_id="gbif-v2"
    )

    with duckdb.connect() as con:
        first_rows = con.execute(
            "SELECT gbifID, split FROM read_parquet(?) ORDER BY gbifID",
            [str(first_manifest)],
        ).fetchall()
        second_rows = con.execute(
            "SELECT gbifID, split FROM read_parquet(?) ORDER BY gbifID",
            [str(second_manifest)],
        ).fetchall()
    assert first_rows == second_rows
    assert first_metadata["split_counts"] == second_metadata["split_counts"]
    assert first_metadata["assignment_count"] == 105
    assert first_metadata["core_observer_overlap_groups"] == 0


def test_versioned_exports_match_working_database_partitions(tmp_path: Path):
    source_db = tmp_path / "source.duckdb"
    split_manifest = tmp_path / "splits.parquet"
    _create_source_database(source_db)
    freeze_split_manifest(source_db, split_manifest, source_id="gbif-v1")

    build_db = tmp_path / "build.duckdb"
    with duckdb.connect(str(build_db)) as con:
        con.execute("CREATE SCHEMA dataset")
        con.execute(
            """
            CREATE TABLE dataset.split_manifest AS
            SELECT * FROM read_parquet(?)
            """,
            [str(split_manifest)],
        )
        con.execute(
            """
            CREATE TABLE dataset.all_splits (
                gbifID BIGINT,
                label INTEGER[],
                split VARCHAR,
                recordedBy VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO dataset.all_splits VALUES (?, ?, ?, ?)",
            [
                (1, [1, 0, 0], "train", "observer-1"),
                (2, [0, 1, 0], "train", "observer-2"),
                (3, [0, 0, 1], "val", "observer-3"),
                (4, [1, 1, 0], "test", "observer-4"),
                (5, [1, 0, 0], "test_geo_1", "observer-5"),
                (6, [0, 1, 0], "test_geo_2", "observer-6"),
                (7, [0, 0, 1], "test_geo_3", "observer-7"),
                (8, [1, 1, 0], "test_geo_4", "observer-8"),
                (9, [1, 0, 1], "test_species", "observer-9"),
            ],
        )
        con.execute(
            """
            CREATE TABLE dataset.photo_observations (
                photo_id BIGINT,
                gbifID BIGINT,
                split VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO dataset.photo_observations VALUES (?, ?, ?)",
            [
                (501, 1, "train"),
                (502, 1, "train"),
                (501, 2, "train"),
                (503, 3, "val"),
                (504, 4, "test"),
                (505, 5, "test_geo_1"),
                (506, 6, "test_geo_2"),
                (507, 7, "test_geo_3"),
                (508, 8, "test_geo_4"),
                (509, 9, "test_species"),
            ],
        )

    result = export_split_parquets(
        build_db,
        split_manifest,
        tmp_path / "exports",
        version="v1",
    )

    snapshot = Path(result["snapshot_path"])
    assert (snapshot / "manifest.json").is_file()
    assert result["outputs"]["train"]["row_count"] == 3
    assert result["outputs"]["train"]["partition_observation_count"] == 2
    assert result["outputs"]["train"]["exported_observation_count"] == 2
    assert result["outputs"]["train"]["observations_without_photos"] == 0
    assert result["outputs"]["train"]["photo_count"] == 2
    assert result["outputs"]["test_species"]["row_count"] == 1
    assert result["outputs"]["test_species"]["photo_count"] == 1
    assert result["outputs"]["test_species"]["grain"] == "photo_observation"
    assert result["outputs"]["test_species"]["observations_without_photos"] == 0
    assert result["photo_observations"]["row_count"] == 10
    with duckdb.connect() as con:
        train_rows = con.execute(
            """
            SELECT gbifID, photo_id
            FROM read_parquet(?)
            ORDER BY gbifID, photo_id
            """,
            [str(snapshot / "train.parquet")],
        ).fetchall()
    assert train_rows == [(1, 501), (1, 502), (2, 501)]


def _create_export_snapshot(snapshot_dir: Path) -> None:
    snapshot_dir.mkdir(parents=True)
    with duckdb.connect() as con:
        split_rows = {
            "train": [
                (1, 101, [1, 0], "train"),
                (1, 102, [1, 0], "train"),
                (2, 103, [0, 1], "train"),
            ],
            "val": [
                (3, 201, [1, 0], "val"),
                (4, 202, [0, 1], "val"),
            ],
            "test": [(5, 301, [1, 1], "test")],
        }
        for split, rows in split_rows.items():
            con.execute(
                """
                CREATE OR REPLACE TABLE split_data (
                    gbifID BIGINT,
                    photo_id BIGINT,
                    label INTEGER[],
                    split VARCHAR
                )
                """
            )
            con.executemany("INSERT INTO split_data VALUES (?, ?, ?, ?)", rows)
            path = snapshot_dir / f"{split}.parquet"
            con.execute("COPY split_data TO ? (FORMAT PARQUET)", [str(path)])

        challenge_photo_rows = []
        for idx, split in enumerate(ALL_SPLITS[3:], start=1):
            gbif_id = 10 + idx
            kept_photo_id = 400 + idx
            missing_photo_id = 500 + idx
            con.execute(
                """
                CREATE OR REPLACE TABLE challenge_data (
                    gbifID BIGINT,
                    photo_id BIGINT,
                    label INTEGER[],
                    split VARCHAR
                )
                """
            )
            rows = [
                (gbif_id, kept_photo_id, [1, 0], split),
                (gbif_id, missing_photo_id, [1, 0], split),
            ]
            con.executemany("INSERT INTO challenge_data VALUES (?, ?, ?, ?)", rows)
            con.execute(
                "COPY challenge_data TO ? (FORMAT PARQUET)",
                [str(snapshot_dir / f"{split}.parquet")],
            )
            challenge_photo_rows.extend(
                [
                    (kept_photo_id, gbif_id, split),
                    (missing_photo_id, gbif_id, split),
                ]
            )

        con.execute(
            """
            CREATE TABLE photo_observations (
                photo_id BIGINT,
                gbifID BIGINT,
                split VARCHAR
            )
            """
        )
        all_photo_rows = [
            (101, 1, "train"),
            (102, 1, "train"),
            (103, 2, "train"),
            (201, 3, "val"),
            (202, 4, "val"),
            (301, 5, "test"),
            *challenge_photo_rows,
        ]
        con.executemany(
            "INSERT INTO photo_observations VALUES (?, ?, ?)", all_photo_rows
        )
        con.execute(
            "COPY photo_observations TO ? (FORMAT PARQUET)",
            [str(snapshot_dir / "photo_observations.parquet")],
        )

    outputs = {}
    for split in ALL_SPLITS:
        parquet_path = snapshot_dir / f"{split}.parquet"
        outputs[split] = {
            "file": parquet_path.name,
            "sha256": hashlib.sha256(parquet_path.read_bytes()).hexdigest(),
            "row_count": len(split_rows[split]) if split in split_rows else 2,
        }
    photo_path = snapshot_dir / "photo_observations.parquet"
    (snapshot_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_version": "v1",
                "snapshot_id": "parent",
                "outputs": outputs,
                "photo_observations": {
                    "file": photo_path.name,
                    "sha256": hashlib.sha256(photo_path.read_bytes()).hexdigest(),
                    "row_count": len(all_photo_rows),
                },
            }
        )
    )


def test_reconcile_export_filters_missing_photos_and_preserves_parent(
    tmp_path: Path,
):
    parent = tmp_path / "parent"
    _create_export_snapshot(parent)
    parent_files = {path.name: path.read_bytes() for path in parent.iterdir()}

    photos_dir = tmp_path / "photos_train"
    photos_dir.mkdir()
    for name in ("101.jpg", "103.jpeg", "201.jpg", "301.jpeg", "not-an-id.jpg"):
        (photos_dir / name).touch()

    test_photos_dir = tmp_path / "photos_tests"
    test_photos_dir.mkdir()
    for photo_id in (401, 402, 403, 404, 405):
        (test_photos_dir / f"{photo_id}.jpg").touch()

    result = reconcile_export_with_photos(
        parent,
        tmp_path / "exports",
        version="v1",
        photos_dir=[photos_dir, test_photos_dir],
    )
    snapshot = Path(result["snapshot_path"])

    with duckdb.connect() as con:
        train_rows = con.execute(
            "SELECT gbifID, photo_id FROM read_parquet(?) ORDER BY gbifID, photo_id",
            [str(snapshot / "train.parquet")],
        ).fetchall()
        val_rows = con.execute(
            "SELECT gbifID, photo_id FROM read_parquet(?) ORDER BY gbifID, photo_id",
            [str(snapshot / "val.parquet")],
        ).fetchall()
        species_rows = con.execute(
            "SELECT gbifID, photo_id FROM read_parquet(?) ORDER BY gbifID, photo_id",
            [str(snapshot / "test_species.parquet")],
        ).fetchall()
        dropped_ids = con.execute(
            "SELECT photo_id FROM read_parquet(?) ORDER BY photo_id",
            [str(snapshot / "dropped_photo_ids.parquet")],
        ).fetchall()

    assert train_rows == [(1, 101), (2, 103)]
    assert val_rows == [(3, 201)]
    assert species_rows == [(15, 405)]
    assert dropped_ids == [(102,), (202,), (501,), (502,), (503,), (504,), (505,)]
    assert result["reconciliation"]["splits"]["train"] == {
        "rows_before": 3,
        "rows_kept": 2,
        "photos_dropped": 1,
        "observations_dropped": 0,
    }
    assert result["reconciliation"]["splits"]["test_species"] == {
        "rows_before": 2,
        "rows_kept": 1,
        "photos_dropped": 1,
        "observations_dropped": 0,
    }
    assert result["reconciliation"]["splits"]["val"]["observations_dropped"] == 1
    assert result["photo_observations"]["row_count"] == 9
    assert len(result["reconciliation"]["photos_dir"]) == 2
    assert {path.name: path.read_bytes() for path in parent.iterdir()} == parent_files


def test_reconcile_export_refuses_to_empty_a_core_split(tmp_path: Path):
    parent = tmp_path / "parent"
    _create_export_snapshot(parent)
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    for name in ("201.jpg", "301.jpg"):
        (photos_dir / name).touch()

    with pytest.raises(ValueError, match="core split 'train' empty"):
        reconcile_export_with_photos(
            parent,
            tmp_path / "exports",
            version="v1",
            photos_dir=photos_dir,
        )


def test_photo_queue_sync_keeps_relation_but_deduplicates_ingest_ids(
    tmp_path: Path,
):
    database = tmp_path / "photos.duckdb"
    sql_path = (
        Path(__file__).resolve().parents[1]
        / "queries/common/inat_ingest/sync_photo_queue.sql"
    )
    with duckdb.connect(str(database)) as con:
        con.execute("CREATE SCHEMA sources")
        con.execute(
            """
            CREATE TABLE sources.core_photo_observations (
                photo_id BIGINT,
                gbifID BIGINT,
                split VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO sources.core_photo_observations VALUES (?, ?, ?)",
            [
                (501, 1, "train"),
                (501, 2, "val"),
                (502, 3, "test"),
                (503, 4, "test_geo_1"),
            ],
        )
        con.execute(sql_path.read_text())
        queue = con.execute(
            "SELECT photo_id FROM main.to_ingest ORDER BY photo_id"
        ).fetchall()
        mapping_count = con.execute(
            "SELECT count(*) FROM main.photo_observations"
        ).fetchone()[0]

    assert queue == [(501,), (502,)]
    assert mapping_count == 3


def test_split_sql_materializes_memberships_and_photo_links():
    sql_path = (
        Path(__file__).resolve().parents[1]
        / "queries/datasets/inat_pheno_107k/splits/00_materialize.sql"
    )
    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA staging")
        con.execute("CREATE SCHEMA train")
        con.execute("CREATE SCHEMA tests")
        con.execute("CREATE SCHEMA sources")
        con.execute(
            """
            CREATE TABLE staging.candidates (
                gbifID BIGINT,
                label INTEGER[],
                split VARCHAR,
                recordedBy VARCHAR
            )
            """
        )
        con.execute(
            """
            CREATE TABLE sources.frozen_splits (gbifID BIGINT, split VARCHAR)
            """
        )
        split_rows = [
            (1, "train"),
            (2, "val"),
            (3, "test"),
            (4, "test_geo_1"),
            (5, "test_geo_2"),
            (6, "test_geo_3"),
            (7, "test_geo_4"),
            (8, "test_species"),
        ]
        con.executemany("INSERT INTO sources.frozen_splits VALUES (?, ?)", split_rows)
        con.executemany(
            "INSERT INTO staging.candidates VALUES (?, ?, ?, ?)",
            [
                (gbif_id, [1, 0, 0], None, f"observer-{gbif_id}")
                for gbif_id, _ in split_rows
            ],
        )
        con.execute(
            """
            CREATE TABLE sources.gbif_multimedia (
                gbifID BIGINT,
                identifier VARCHAR,
                format VARCHAR,
                "references" VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO sources.gbif_multimedia VALUES (?, ?, ?, ?)",
            [
                (
                    1,
                    "https://photos.example/photos/501/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/1",
                ),
                (
                    1,
                    "https://photos.example/photos/502/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/1",
                ),
                (
                    2,
                    "https://photos.example/photos/503/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/2",
                ),
                (
                    4,
                    "https://photos.example/photos/504/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/4",
                ),
                (
                    5,
                    "https://photos.example/photos/505/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/5",
                ),
                (
                    6,
                    "https://photos.example/photos/506/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/6",
                ),
                (
                    7,
                    "https://photos.example/photos/507/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/7",
                ),
                (
                    8,
                    "https://photos.example/photos/508/medium.jpg",
                    "image/jpeg",
                    "https://www.inaturalist.org/observations/8",
                ),
            ],
        )

        con.execute(sql_path.read_text())
        main_splits = con.execute(
            "SELECT gbifID, split FROM train.main ORDER BY gbifID"
        ).fetchall()
        photo_links = con.execute(
            """
            SELECT photo_id, gbifID, split
            FROM dataset.photo_observations
            ORDER BY gbifID, photo_id
            """
        ).fetchall()

    assert main_splits == [(1, "train"), (2, "val"), (3, "test")]
    assert photo_links == [
        (501, 1, "train"),
        (502, 1, "train"),
        (503, 2, "val"),
        (504, 4, "test_geo_1"),
        (505, 5, "test_geo_2"),
        (506, 6, "test_geo_3"),
        (507, 7, "test_geo_4"),
        (508, 8, "test_species"),
    ]


def test_common_and_dataset_macros_load_cleanly():
    repo_root = Path(__file__).resolve().parents[1]
    observer_macro_path = repo_root / "queries/common/macros/observer_stats.sql"
    prior_macro_path = repo_root / "queries/common/macros/taxonomy_priors.sql"
    geo_macro_path = (
        repo_root / "queries/datasets/inat_pheno_107k/macros/geo_splits.sql"
    )
    with duckdb.connect() as con:
        # Common macros load upfront before any staging tables exist.
        con.execute(observer_macro_path.read_text())
        con.execute(prior_macro_path.read_text())

        con.execute("CREATE SCHEMA staging")
        con.execute(
            """
            CREATE TABLE staging.candidates (
                gbifID BIGINT,
                label INTEGER[],
                split VARCHAR,
                recordedBy VARCHAR,
                test_geo_set INTEGER
            )
            """
        )
        con.execute(
            "INSERT INTO staging.candidates VALUES (1, [1, 0, 0], 'train', 'obs-1', 1)"
        )

        con.execute(geo_macro_path.read_text())
        result = con.execute(
            "SELECT recordedBy, obs_count FROM top1p_obv('staging.candidates')"
        ).fetchall()
        geo_rows = con.execute("SELECT gbifID, split FROM geo_test_set(1)").fetchall()
        shrunk = con.execute(
            "SELECT bayesian_rates([5, 0], [0.5, 0.2], 5, 5)"
        ).fetchone()[0]
        challenge_table_exists = con.execute(
            """
            SELECT count(*)
            FROM information_schema.tables
            WHERE table_schema = 'tests' AND table_name = 'geo4'
            """
        ).fetchone()[0]

    assert result == [("obs-1", 1)]
    assert geo_rows == [(1, "test_geo_1")]
    assert shrunk == [0.75, 0.1]
    assert challenge_table_exists == 0


def test_smoke_pipeline_config_exports_300_training_observations(tmp_path: Path):
    source_db = tmp_path / "source.duckdb"
    with duckdb.connect(str(source_db)) as con:
        con.execute("CREATE SCHEMA dataset")
        con.execute(
            """
            CREATE TABLE dataset.all_splits (
                gbifID BIGINT,
                label INTEGER[],
                split VARCHAR
            )
            """
        )
        con.execute(
            """
            CREATE TABLE dataset.photo_observations (
                photo_id BIGINT,
                gbifID BIGINT,
                split VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO dataset.all_splits VALUES (?, ?, 'train')",
            [(gbif_id, [gbif_id % 2, 0, 1]) for gbif_id in range(1, 306)],
        )
        con.executemany(
            "INSERT INTO dataset.photo_observations VALUES (?, ?, 'train')",
            [(10000 + gbif_id, gbif_id) for gbif_id in range(1, 306)],
        )

    export_dir = tmp_path / "exports"
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(
        f"""
db_path: {tmp_path / "smoke.duckdb"}
lineage: false
params:
  sample_size: 300
  train_size: 240
  val_size: 30
sources:
  - name: smoke_candidates
    path: {source_db}
    kind: duckdb
    table: dataset.all_splits
  - name: core_photo_observations
    path: {source_db}
    kind: duckdb
    table: dataset.photo_observations
features:
  dir: {Path(__file__).resolve().parents[1] / "queries/datasets/inat_pheno_107k/smoke"}
  steps:
    - 00_schema
    - 00_materialize
    - 02_export_views
exports:
  - source: smoke_data.train
    path: {export_dir / "train.parquet"}
    format: parquet
  - source: smoke_data.val
    path: {export_dir / "val.parquet"}
    format: parquet
  - source: smoke_data.test
    path: {export_dir / "test.parquet"}
    format: parquet
  - source: "SELECT gbifID, label, split FROM smoke_data.observations"
    path: {export_dir / "observations.parquet"}
    format: parquet
"""
    )

    SQLPipelineRunner(load_pipeline_config(config_path)).run_features()

    with duckdb.connect() as con:
        split_counts = con.execute(
            """
            SELECT split, count(DISTINCT gbifID)
            FROM read_parquet(?)
            GROUP BY split
            ORDER BY split
            """,
            [str(export_dir / "observations.parquet")],
        ).fetchall()
        train_rows = con.execute(
            "SELECT count(*) FROM read_parquet(?)",
            [str(export_dir / "train.parquet")],
        ).fetchone()[0]

    assert split_counts == [("test", 30), ("train", 240), ("val", 30)]
    assert train_rows == 240


def test_pipeline_and_ingest_yaml_configs_resolve_all_sql_paths():
    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    sql_configs = [
        "configs/gbif_dataset_prepare.yaml",
        "configs/gbif_dataset_v1.yaml",
        "configs/gbif_smoke_300.yaml",
        "configs/gbif_photo_queue_v1.yaml",
        "configs/gbif_photo_queue_v1_tests.yaml",
        "configs/gbif_photo_queue_smoke_300.yaml",
    ]
    for rel_cfg in sql_configs:
        cfg = load_pipeline_config(repo_root / rel_cfg)
        if cfg.macros_dir is not None:
            assert cfg.macros_dir.is_dir(), f"Missing macros_dir: {cfg.macros_dir}"
            assert list(cfg.macros_dir.glob("*.sql"))
        for stage in (cfg.schema, cfg.raw, cfg.stage, cfg.features):
            if stage is None:
                continue
            assert stage.dir.is_dir(), f"Missing stage dir: {stage.dir}"
            for step in stage.steps or []:
                script = (
                    step.script[:-4] if step.script.endswith(".sql") else step.script
                )
                sql_file = stage.dir / f"{script}.sql"
                assert sql_file.is_file(), f"Missing SQL step: {sql_file}"

    ingest_configs = [
        "configs/ingest_photos_train_config.yaml",
        "configs/ingest_photos_tests_config.yaml",
        "configs/ingest_photos_smoke_300.yaml",
    ]
    for rel_cfg in ingest_configs:
        data = yaml.safe_load((repo_root / rel_cfg).read_text())
        query_dir = repo_root / data["paths"]["query_dir"]
        assert (query_dir / "api" / "create_api_raw_table.sql").is_file()

    serving_dir = repo_root / "queries/serving"
    assert (serving_dir / "init.sql").is_file()
    assert (serving_dir / "stage_obs_requests.sql").is_file()
