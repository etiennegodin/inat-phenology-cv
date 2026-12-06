from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

CORE_SPLITS = ("train", "val", "test")
CHALLENGE_SPLITS = (
    "test_geo_1",
    "test_geo_2",
    "test_geo_3",
    "test_geo_4",
    "test_species",
)
ALL_SPLITS = CORE_SPLITS + CHALLENGE_SPLITS
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_path(manifest_path: Path) -> Path:
    return manifest_path.with_suffix(".json")


def _provenance_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _require_tables(
    con: duckdb.DuckDBPyConnection, tables: list[tuple[str, str]]
) -> None:
    missing = []
    for schema, table in tables:
        exists = con.execute(
            """
            SELECT count(*)
            FROM information_schema.tables
            WHERE table_schema = ? AND table_name = ?
            """,
            [schema, table],
        ).fetchone()[0]
        if not exists:
            missing.append(f"{schema}.{table}")
    if missing:
        raise ValueError(f"Required DuckDB tables are missing: {', '.join(missing)}")


def _create_assignments_table(
    con: duckdb.DuckDBPyConnection, assignments: list[tuple[int, str]]
) -> None:
    con.execute(
        "CREATE OR REPLACE TEMP TABLE split_assignments (gbifID BIGINT, split VARCHAR)"
    )
    if assignments:
        con.executemany("INSERT INTO split_assignments VALUES (?, ?)", assignments)


def _validate_assignments(
    con: duckdb.DuckDBPyConnection, assignments: list[tuple[int, str]]
) -> dict[str, Any]:
    if not assignments:
        raise ValueError("The split manifest has no assignments.")

    _create_assignments_table(con, assignments)
    null_row = con.execute(
        """
        SELECT count(*)
        FROM split_assignments
        WHERE gbifID IS NULL OR split IS NULL
        """
    ).fetchone()[0]
    if null_row:
        raise ValueError(f"The split manifest contains {null_row} null assignments.")

    duplicate = con.execute(
        """
        SELECT gbifID, count(*) AS memberships
        FROM split_assignments
        GROUP BY gbifID
        HAVING count(*) > 1
        LIMIT 1
        """
    ).fetchone()
    if duplicate:
        raise ValueError(
            f"Observation {duplicate[0]} has {duplicate[1]} split memberships."
        )

    actual_splits = {
        row[0]
        for row in con.execute(
            "SELECT DISTINCT split FROM split_assignments"
        ).fetchall()
    }
    if actual_splits != set(ALL_SPLITS):
        missing = sorted(set(ALL_SPLITS) - actual_splits)
        unexpected = sorted(actual_splits - set(ALL_SPLITS))
        raise ValueError(
            f"Split labels do not match the dataset contract; "
            f"missing={missing}, unexpected={unexpected}."
        )

    missing_candidate = con.execute(
        """
        SELECT a.gbifID
        FROM split_assignments AS a
        LEFT JOIN staging.candidates AS c USING (gbifID)
        WHERE c.gbifID IS NULL
        LIMIT 1
        """
    ).fetchone()
    if missing_candidate:
        raise ValueError(
            f"Split observation {missing_candidate[0]} is absent from "
            "staging.candidates."
        )

    core_observer_overlaps = con.execute(
        """
        SELECT count(*)
        FROM (
            SELECT c.recordedBy
            FROM split_assignments AS a
            JOIN staging.candidates AS c USING (gbifID)
            WHERE a.split IN ('train', 'val', 'test')
              AND c.recordedBy IS NOT NULL
            GROUP BY c.recordedBy
            HAVING count(DISTINCT a.split) > 1
        )
        """
    ).fetchone()[0]
    if core_observer_overlaps:
        raise ValueError(
            f"Core train/val/test splits share {core_observer_overlaps} observers."
        )

    all_observer_overlaps = con.execute(
        """
        SELECT count(*)
        FROM (
            SELECT c.recordedBy
            FROM split_assignments AS a
            JOIN staging.candidates AS c USING (gbifID)
            WHERE c.recordedBy IS NOT NULL
            GROUP BY c.recordedBy
            HAVING count(DISTINCT a.split) > 1
        )
        """
    ).fetchone()[0]
    counts = dict(
        con.execute(
            """
            SELECT split, count(*) AS observation_count
            FROM split_assignments
            GROUP BY split
            ORDER BY split
            """
        ).fetchall()
    )
    return {
        "assignment_count": len(assignments),
        "split_counts": counts,
        "core_observer_overlap_groups": core_observer_overlaps,
        "all_split_observer_overlap_groups": all_observer_overlaps,
    }


def _write_manifest(
    con: duckdb.DuckDBPyConnection,
    assignments: list[tuple[int, str]],
    manifest_path: Path,
    provenance: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    metadata_path = _metadata_path(manifest_path)
    if not overwrite and (manifest_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite an existing manifest: {manifest_path}"
        )

    validation = _validate_assignments(con, assignments)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
    temp_metadata_path = metadata_path.with_name(
        f".{metadata_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        con.execute(
            """
            COPY (
                SELECT gbifID, split
                FROM split_assignments
                ORDER BY gbifID
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [str(temp_path)],
        )
        manifest_sha256 = _sha256(temp_path)
        metadata = {
            **provenance,
            **validation,
            "manifest_path": _provenance_path(manifest_path),
            "manifest_sha256": manifest_sha256,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        temp_metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temp_path, manifest_path)
        os.replace(temp_metadata_path, metadata_path)
        return metadata
    finally:
        temp_path.unlink(missing_ok=True)
        temp_metadata_path.unlink(missing_ok=True)


def freeze_split_manifest(
    database_path: str | Path,
    manifest_path: str | Path,
    source_id: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Freeze existing train.main and challenge memberships as a Parquet artifact."""
    database_path = Path(database_path).resolve()
    manifest_path = Path(manifest_path)
    with duckdb.connect(str(database_path), read_only=True) as con:
        _require_tables(
            con,
            [("staging", "candidates"), ("train", "main")]
            + [("tests", f"geo{n}") for n in range(1, 5)]
            + [("tests", "species")],
        )
        assignments: list[tuple[int, str]] = []
        for split in CORE_SPLITS:
            assignments.extend(
                (int(gbif_id), split)
                for (gbif_id,) in con.execute(
                    "SELECT gbifID FROM train.main WHERE split = ?", [split]
                ).fetchall()
            )
        for split in CHALLENGE_SPLITS:
            table = "species" if split == "test_species" else f"geo{split[-1]}"
            assignments.extend(
                (int(gbif_id), split)
                for (gbif_id,) in con.execute(
                    f"SELECT gbifID FROM tests.{table}"
                ).fetchall()
            )

        return _write_manifest(
            con,
            assignments,
            manifest_path,
            {
                "dataset_version": manifest_path.stem,
                "method": "frozen_existing_memberships",
                "source_database": _provenance_path(database_path),
                "source_id": source_id,
                "core_membership_source": "train.main",
                "challenge_membership_sources": {
                    split: (
                        "tests.species"
                        if split == "test_species"
                        else f"tests.geo{split[-1]}"
                    )
                    for split in CHALLENGE_SPLITS
                },
                "split_protocol": {
                    "algorithm": "nested StratifiedGroupKFold",
                    "outer_n_splits": 10,
                    "outer_random_state": 42,
                    "inner_n_splits": 5,
                    "inner_random_state": 43,
                    "stratification": "array_to_string(label, '_')",
                    "grouping": "recordedBy",
                    "source_notebook": "notebooks/dataset_V2/train_stratifying.ipynb",
                },
            },
            overwrite,
        )


def generate_split_manifest(
    database_path: str | Path,
    manifest_path: str | Path,
    source_id: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate memberships with the documented nested SGKF protocol."""
    database_path = Path(database_path).resolve()
    manifest_path = Path(manifest_path)
    with duckdb.connect(str(database_path), read_only=True) as con:
        _require_tables(
            con,
            [("staging", "candidates"), ("train", "candidates_capped")]
            + [("tests", f"geo{n}") for n in range(1, 5)]
            + [("tests", "species")],
        )
        candidate_rows = con.execute(
            """
            SELECT
                gbifID,
                recordedBy,
                array_to_string(label, '_') AS strat_label
            FROM train.candidates_capped
            ORDER BY gbifID
            """
        ).fetchall()
        if not candidate_rows:
            raise ValueError("train.candidates_capped contains no observations.")
        if len({row[0] for row in candidate_rows}) != len(candidate_rows):
            raise ValueError(
                "train.candidates_capped contains duplicate gbifID values."
            )
        if any(row[1] is None or row[2] is None for row in candidate_rows):
            raise ValueError(
                "Core split candidates must have recordedBy and label values."
            )

        ids = np.asarray([row[0] for row in candidate_rows], dtype=np.int64)
        labels = np.asarray([row[2] for row in candidate_rows])
        groups = np.asarray([row[1] for row in candidate_rows])
        features = np.arange(len(candidate_rows)).reshape(-1, 1)

        outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
        trainval_indices, test_indices = next(outer.split(features, labels, groups))
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)
        train_relative_indices, val_relative_indices = next(
            inner.split(
                features[trainval_indices],
                labels[trainval_indices],
                groups[trainval_indices],
            )
        )
        train_indices = trainval_indices[train_relative_indices]
        val_indices = trainval_indices[val_relative_indices]
        assignments = [(int(ids[index]), "train") for index in train_indices] + [
            (int(ids[index]), "val") for index in val_indices
        ]
        assignments.extend((int(ids[index]), "test") for index in test_indices)

        for split in CHALLENGE_SPLITS:
            table = "species" if split == "test_species" else f"geo{split[-1]}"
            assignments.extend(
                (int(gbif_id), split)
                for (gbif_id,) in con.execute(
                    f"SELECT gbifID FROM tests.{table}"
                ).fetchall()
            )

        return _write_manifest(
            con,
            assignments,
            manifest_path,
            {
                "dataset_version": manifest_path.stem,
                "method": "nested_stratified_group_k_fold",
                "source_database": _provenance_path(database_path),
                "source_id": source_id,
                "core_membership_source": "train.candidates_capped",
                "challenge_membership_sources": {
                    split: (
                        "tests.species"
                        if split == "test_species"
                        else f"tests.geo{split[-1]}"
                    )
                    for split in CHALLENGE_SPLITS
                },
                "split_protocol": {
                    "algorithm": "nested StratifiedGroupKFold",
                    "outer_n_splits": 10,
                    "outer_random_state": 42,
                    "inner_n_splits": 5,
                    "inner_random_state": 43,
                    "stratification": "array_to_string(label, '_')",
                    "grouping": "recordedBy",
                    "candidate_order": "gbifID ascending",
                    "candidate_table": "train.candidates_capped",
                },
            },
            overwrite,
        )


def _assert_query_matches_parquet(
    con: duckdb.DuckDBPyConnection, query: str, parquet_path: Path
) -> int:
    rows = con.execute(
        f"""
        WITH expected AS ({query}),
        actual AS (SELECT * FROM read_parquet(?))
        SELECT
            (SELECT count(*) FROM (
                SELECT * FROM expected EXCEPT ALL SELECT * FROM actual
            ))
            +
            (SELECT count(*) FROM (
                SELECT * FROM actual EXCEPT ALL SELECT * FROM expected
            ))
        """,
        [str(parquet_path)],
    ).fetchone()[0]
    if rows:
        raise ValueError(
            f"Parquet output {parquet_path} differs from its DuckDB query by "
            f"{rows} rows."
        )
    return con.execute(
        "SELECT count(*) FROM read_parquet(?)", [str(parquet_path)]
    ).fetchone()[0]


def export_split_parquets(
    database_path: str | Path,
    split_manifest_path: str | Path,
    output_dir: str | Path,
    version: str,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Export a verified, immutable snapshot of all split partitions and photo links."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError(f"Invalid dataset version: {version!r}")

    database_path = Path(database_path).resolve()
    split_manifest_path = Path(split_manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not split_manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {split_manifest_path}")
    metadata_path = _metadata_path(split_manifest_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Split manifest provenance sidecar not found: {metadata_path}"
        )
    source_metadata = json.loads(metadata_path.read_text())
    split_manifest_sha256 = _sha256(split_manifest_path)
    if split_manifest_sha256 != source_metadata.get("manifest_sha256"):
        raise ValueError("Split manifest checksum does not match its provenance file.")

    version_dir = output_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    snapshot_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    snapshot_dir = version_dir / snapshot_id
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{snapshot_id}.", dir=version_dir))

    try:
        with duckdb.connect(str(database_path), read_only=True) as con:
            _require_tables(
                con,
                [
                    ("dataset", "split_manifest"),
                    ("dataset", "all_splits"),
                    ("dataset", "photo_observations"),
                ],
            )
            mismatch = con.execute(
                """
                WITH source_manifest AS (
                    SELECT gbifID, split FROM read_parquet(?)
                )
                SELECT
                    (SELECT count(*) FROM (
                        SELECT gbifID, split FROM dataset.split_manifest
                        EXCEPT ALL
                        SELECT gbifID, split FROM source_manifest
                    ))
                    +
                    (SELECT count(*) FROM (
                        SELECT gbifID, split FROM source_manifest
                        EXCEPT ALL
                        SELECT gbifID, split FROM dataset.split_manifest
                    ))
                """,
                [str(split_manifest_path)],
            ).fetchone()[0]
            if mismatch:
                raise ValueError(
                    "The working database split assignments do not match the "
                    f"manifest ({mismatch} differing rows)."
                )

            unmaterialized = con.execute(
                """
                SELECT
                    (SELECT count(*) FROM (
                        SELECT gbifID, split FROM dataset.split_manifest
                        EXCEPT ALL
                        SELECT gbifID, split FROM dataset.all_splits
                    ))
                    +
                    (SELECT count(*) FROM (
                        SELECT gbifID, split FROM dataset.all_splits
                        EXCEPT ALL
                        SELECT gbifID, split FROM dataset.split_manifest
                    ))
                """
            ).fetchone()[0]
            if unmaterialized:
                raise ValueError(
                    "The working database partitions do not fully materialize "
                    f"the split manifest ({unmaterialized} differing rows)."
                )

            core_observer_overlaps = con.execute(
                """
                SELECT count(*)
                FROM (
                    SELECT recordedBy
                    FROM dataset.all_splits
                    WHERE split IN ('train', 'val', 'test')
                      AND recordedBy IS NOT NULL
                    GROUP BY recordedBy
                    HAVING count(DISTINCT split) > 1
                )
                """
            ).fetchone()[0]
            if core_observer_overlaps:
                raise ValueError(
                    f"The working database core splits share "
                    f"{core_observer_overlaps} observers."
                )

            output_metadata: dict[str, Any] = {}
            for split in ALL_SPLITS:
                if split in CORE_SPLITS:
                    query = f"""
                        SELECT
                            s.gbifID AS observation_id,
                            p.photoID AS photo_id,
                            s.label,
                            s.split
                        FROM dataset.all_splits AS s
                        JOIN dataset.photo_observations AS p
                          ON p.gbifID = s.gbifID AND p.split = s.split
                        WHERE s.split = '{split}'
                    """
                    grain = "photo_observation"
                else:
                    query = f"""
                        SELECT
                            gbifID AS observation_id,
                            label,
                            split
                        FROM dataset.all_splits
                        WHERE split = '{split}'
                    """
                    grain = "observation"

                parquet_path = temp_dir / f"{split}.parquet"
                con.execute(
                    f"""
                    COPY ({query})
                    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                    """,
                    [str(parquet_path)],
                )
                row_count = _assert_query_matches_parquet(con, query, parquet_path)
                observation_count = con.execute(
                    """
                    SELECT count(DISTINCT observation_id)
                    FROM read_parquet(?)
                    """,
                    [str(parquet_path)],
                ).fetchone()[0]
                partition_observation_count = con.execute(
                    "SELECT count(*) FROM dataset.all_splits WHERE split = ?",
                    [split],
                ).fetchone()[0]
                photo_count = (
                    con.execute(
                        """
                        SELECT count(DISTINCT photo_id)
                        FROM read_parquet(?)
                        """,
                        [str(parquet_path)],
                    ).fetchone()[0]
                    if split in CORE_SPLITS
                    else 0
                )
                output_metadata[split] = {
                    "file": parquet_path.name,
                    "sha256": _sha256(parquet_path),
                    "row_count": row_count,
                    "partition_observation_count": partition_observation_count,
                    "exported_observation_count": observation_count,
                    "observations_without_photos": (
                        partition_observation_count - observation_count
                        if split in CORE_SPLITS
                        else None
                    ),
                    "photo_count": photo_count,
                    "grain": grain,
                }

            photo_query = """
                SELECT
                    photoID AS photo_id,
                    gbifID AS observation_id,
                    split
                FROM dataset.photo_observations
                WHERE split IN ('train', 'val', 'test')
            """
            photo_path = temp_dir / "photo_observations.parquet"
            con.execute(
                f"""
                COPY ({photo_query})
                TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                """,
                [str(photo_path)],
            )
            photo_rows = _assert_query_matches_parquet(con, photo_query, photo_path)
            photo_count = con.execute(
                "SELECT count(DISTINCT photo_id) FROM read_parquet(?)",
                [str(photo_path)],
            ).fetchone()[0]

            split_manifest_count = con.execute(
                "SELECT count(*) FROM dataset.split_manifest"
            ).fetchone()[0]
            manifest = {
                "dataset_version": version,
                "snapshot_id": snapshot_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_id": source_id or source_metadata.get("source_id"),
                "working_database": _provenance_path(database_path),
                "split_membership": {
                    "path": _provenance_path(split_manifest_path),
                    "sha256": split_manifest_sha256,
                    "row_count": split_manifest_count,
                    "provenance": source_metadata,
                },
                "core_observer_overlap_groups": core_observer_overlaps,
                "outputs": output_metadata,
                "photo_observations": {
                    "file": photo_path.name,
                    "sha256": _sha256(photo_path),
                    "row_count": photo_rows,
                    "unique_photo_count": photo_count,
                },
            }

        stored_manifest = {
            **manifest,
            "snapshot_path": f"{version}/{snapshot_id}",
        }
        (temp_dir / "manifest.json").write_text(
            json.dumps(stored_manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temp_dir, snapshot_dir)
        manifest["snapshot_path"] = str(snapshot_dir)
        return manifest
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def _default_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze, regenerate, and export versioned GBIF split datasets."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze_parser = subparsers.add_parser(
        "freeze", help="Freeze existing train.main and challenge memberships."
    )
    freeze_parser.add_argument(
        "--db",
        type=Path,
        default=_default_path("datasets/gbif_cv_pheno/gbif_cv_pheno_staged.duckdb"),
    )
    freeze_parser.add_argument(
        "--manifest",
        type=Path,
        default=_default_path("manifests/gbif_cv_pheno_v1_splits.parquet"),
    )
    freeze_parser.add_argument("--source-id")
    freeze_parser.add_argument("--overwrite", action="store_true")

    generate_parser = subparsers.add_parser(
        "generate", help="Generate new memberships from staged candidates."
    )
    generate_parser.add_argument("--db", type=Path, required=True)
    generate_parser.add_argument("--manifest", type=Path, required=True)
    generate_parser.add_argument("--source-id")
    generate_parser.add_argument("--overwrite", action="store_true")

    export_parser = subparsers.add_parser(
        "export", help="Export and verify an immutable split Parquet snapshot."
    )
    export_parser.add_argument(
        "--db",
        type=Path,
        default=_default_path("datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb"),
    )
    export_parser.add_argument(
        "--manifest",
        type=Path,
        default=_default_path("manifests/gbif_cv_pheno_v1_splits.parquet"),
    )
    export_parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_path("datasets/gbif_cv_pheno/exports"),
    )
    export_parser.add_argument("--version", required=True)
    export_parser.add_argument("--source-id")

    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_split_manifest(
            args.db, args.manifest, args.source_id, args.overwrite
        )
    elif args.command == "generate":
        result = generate_split_manifest(
            args.db, args.manifest, args.source_id, args.overwrite
        )
    else:
        result = export_split_parquets(
            args.db,
            args.manifest,
            args.output_dir,
            args.version,
            args.source_id,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
