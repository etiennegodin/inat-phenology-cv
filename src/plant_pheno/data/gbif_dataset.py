from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from inat_dataset_tools.sql_pipeline.manifest import (
    SnapshotExportSpec,
    export_locked_snapshot,
    require_tables,
    sha256_file,
    verify_snapshot,
    verify_split_manifest,
    write_split_manifest,
)
from sklearn.model_selection import StratifiedGroupKFold

from ..config import ALL_SPLITS, CHALLENGE_SPLITS, CORE_SPLITS

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _provenance_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _validate_gbif_candidates_and_observers(
    con: duckdb.DuckDBPyConnection, temp_table: str
) -> dict[str, Any]:
    missing_candidate = con.execute(
        f"""
        SELECT a.gbifID
        FROM {temp_table} AS a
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
        f"""
        SELECT count(*)
        FROM (
            SELECT c.recordedBy
            FROM {temp_table} AS a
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
        f"""
        SELECT count(*)
        FROM (
            SELECT c.recordedBy
            FROM {temp_table} AS a
            JOIN staging.candidates AS c USING (gbifID)
            WHERE c.recordedBy IS NOT NULL
            GROUP BY c.recordedBy
            HAVING count(DISTINCT a.split) > 1
        )
        """
    ).fetchone()[0]
    return {
        "core_observer_overlap_groups": core_observer_overlaps,
        "all_split_observer_overlap_groups": all_observer_overlaps,
    }


def _make_split_extra_metrics(
    split: str,
) -> Callable[[duckdb.DuckDBPyConnection, Path], dict[str, Any]]:
    def _extra_metrics(
        con: duckdb.DuckDBPyConnection, parquet_path: Path
    ) -> dict[str, Any]:
        observation_count = con.execute(
            """
            SELECT count(DISTINCT gbifID)
            FROM read_parquet(?)
            """,
            [str(parquet_path)],
        ).fetchone()[0]
        partition_observation_count = con.execute(
            "SELECT count(*) FROM dataset.all_splits WHERE split = ?",
            [split],
        ).fetchone()[0]
        photo_count = con.execute(
            """
            SELECT count(DISTINCT photo_id)
            FROM read_parquet(?)
            """,
            [str(parquet_path)],
        ).fetchone()[0]
        return {
            "partition_observation_count": partition_observation_count,
            "exported_observation_count": observation_count,
            "observations_without_photos": (
                partition_observation_count - observation_count
            ),
            "photo_count": photo_count,
            "grain": "photo_observation",
        }

    return _extra_metrics


def _photo_observations_extra_metrics(
    con: duckdb.DuckDBPyConnection, parquet_path: Path
) -> dict[str, Any]:
    photo_count = con.execute(
        "SELECT count(DISTINCT photo_id) FROM read_parquet(?)",
        [str(parquet_path)],
    ).fetchone()[0]
    return {"unique_photo_count": photo_count}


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
        require_tables(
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

        return write_split_manifest(
            con,
            assignments,
            manifest_path,
            id_column="gbifID",
            split_column="split",
            id_sql_type="BIGINT",
            expected_splits=ALL_SPLITS,
            provenance={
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
            overwrite=overwrite,
            extra_validator=_validate_gbif_candidates_and_observers,
            project_root=PROJECT_ROOT,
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
        require_tables(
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

        return write_split_manifest(
            con,
            assignments,
            manifest_path,
            id_column="gbifID",
            split_column="split",
            id_sql_type="BIGINT",
            expected_splits=ALL_SPLITS,
            provenance={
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
            overwrite=overwrite,
            extra_validator=_validate_gbif_candidates_and_observers,
            project_root=PROJECT_ROOT,
        )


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
    source_metadata = verify_split_manifest(split_manifest_path)

    with duckdb.connect(str(database_path), read_only=True) as con:
        require_tables(
            con,
            [
                ("dataset", "split_manifest"),
                ("dataset", "all_splits"),
                ("dataset", "photo_observations"),
            ],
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

        exports: list[SnapshotExportSpec] = [
            SnapshotExportSpec(
                name=split,
                query=f"""
                    SELECT
                        s.gbifID,
                        p.photo_id,
                        s.label,
                        s.split
                    FROM dataset.all_splits AS s
                    JOIN dataset.photo_observations AS p
                        ON p.gbifID = s.gbifID AND p.split = s.split
                    WHERE s.split = '{split}'
                """,
                extra_metrics=_make_split_extra_metrics(split),
            )
            for split in ALL_SPLITS
        ]
        exports.append(
            SnapshotExportSpec(
                name="photo_observations",
                query="""
                    SELECT
                        photo_id,
                        gbifID,
                        split
                    FROM dataset.photo_observations
                """,
                extra_metrics=_photo_observations_extra_metrics,
            )
        )

        manifest = export_locked_snapshot(
            con,
            output_dir=output_dir,
            version=version,
            exports=exports,
            metadata={
                "source_id": source_id or source_metadata.get("source_id"),
                "working_database": _provenance_path(database_path),
                "core_observer_overlap_groups": core_observer_overlaps,
            },
            split_manifest_path=split_manifest_path,
            db_split_table="dataset.split_manifest",
            id_column="gbifID",
            split_column="split",
            project_root=PROJECT_ROOT,
        )

    # Preserve historical manifest contract: photo_observations is top-level
    # while outputs holds only the 8 split parquet entries.
    photo_obs_meta = manifest["outputs"].pop("photo_observations")
    manifest["photo_observations"] = photo_obs_meta
    snapshot_dir = Path(manifest["snapshot_path"])
    stored_manifest = {
        **manifest,
        "snapshot_path": f"{version}/{manifest['snapshot_id']}",
    }
    manifest_file = snapshot_dir / "manifest.json"
    temp_manifest = snapshot_dir / f".manifest.json.{uuid.uuid4().hex}.tmp"
    try:
        temp_manifest.write_text(
            json.dumps(stored_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temp_manifest, manifest_file)
    finally:
        temp_manifest.unlink(missing_ok=True)
    return manifest


def reconcile_export_with_photos(
    snapshot_dir: str | Path,
    output_dir: str | Path,
    version: str,
    photos_dir: list[str] | list[Path],
) -> dict[str, Any]:
    """Write a new snapshot containing only photo rows present on disk."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError(f"Invalid dataset version: {version!r}")

    snapshot_dir = Path(snapshot_dir).resolve()

    if not photos_dir:
        photos_dirs = [_default_path("datasets/gbif_cv_pheno/photos/train")]
    elif isinstance(photos_dir, (str, Path)):
        photos_dirs = [Path(photos_dir).resolve()]
    else:
        photos_dirs = [Path(p).resolve() for p in photos_dir]
    output_dir = Path(output_dir).resolve()

    parent_manifest = verify_snapshot(snapshot_dir)
    for dir in photos_dirs:
        if not dir.is_dir():
            raise FileNotFoundError(f"Photos directory not found: {dir}")

    parent_manifest_path = snapshot_dir / "manifest.json"
    parent_outputs = parent_manifest.get("outputs")
    parent_photo_observations = parent_manifest.get("photo_observations")
    if not isinstance(parent_outputs, dict) or not isinstance(
        parent_photo_observations, dict
    ):
        raise ValueError("Snapshot manifest is missing output metadata.")
    if any(split not in parent_outputs for split in ALL_SPLITS):
        raise ValueError("Snapshot manifest is missing split output metadata.")

    photo_obs_file = snapshot_dir / "photo_observations.parquet"
    if not photo_obs_file.is_file():
        raise FileNotFoundError(f"Snapshot Parquet not found: {photo_obs_file}")
    if parent_photo_observations.get("sha256") != sha256_file(photo_obs_file):
        raise ValueError(f"Snapshot checksum mismatch: {photo_obs_file}")

    available_photo_ids = set()
    for photo_dir in photos_dirs:
        dir_photo_ids = set(
            int(path.stem)
            for path in photo_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg"}
            and re.fullmatch(r"[0-9]+", path.stem)
        )
        available_photo_ids |= dir_photo_ids  # Union

    version_dir = output_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    snapshot_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    snapshot_path = version_dir / snapshot_id
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{snapshot_id}.", dir=version_dir))

    try:
        split_metadata: dict[str, Any] = {}
        output_metadata: dict[str, Any] = {}
        with duckdb.connect() as con:

            def query_scalar(query: str, parameters: list[str] | None = None) -> Any:
                row = con.execute(query, parameters or []).fetchone()
                if row is None:
                    raise RuntimeError("DuckDB scalar query returned no row.")
                return row[0]

            con.execute(
                "CREATE TEMP TABLE available_photo_ids (photo_id BIGINT PRIMARY KEY)"
            )
            if available_photo_ids:
                con.executemany(
                    "INSERT INTO available_photo_ids VALUES (?)",
                    [(photo_id,) for photo_id in sorted(available_photo_ids)],
                )
            con.execute(
                """
                CREATE TEMP TABLE dropped_photo_ids AS
                SELECT CAST(NULL AS BIGINT) AS photo_id
                WHERE FALSE
                """
            )

            for split in ALL_SPLITS:
                source_path = snapshot_dir / f"{split}.parquet"
                output_path = temp_dir / source_path.name
                source_sql = "read_parquet(?)"
                kept_rows = query_scalar(
                    f"""
                    SELECT count(*)
                    FROM {source_sql} AS source
                    WHERE source.photo_id IN (SELECT photo_id FROM available_photo_ids)
                    """,
                    [str(source_path)],
                )
                if not kept_rows:
                    raise ValueError(
                        f"Reconciliation would leave core split '{split}' empty."
                    )
                con.execute(
                    """
                    INSERT INTO dropped_photo_ids
                    SELECT DISTINCT photo_id
                    FROM read_parquet(?)
                    WHERE photo_id NOT IN (
                        SELECT photo_id FROM available_photo_ids
                    )
                    """,
                    [str(source_path)],
                )

                con.execute(
                    f"""
                    COPY (
                        SELECT *
                        FROM {source_sql} AS source
                        WHERE source.photo_id IN (
                            SELECT photo_id FROM available_photo_ids
                        )
                    )
                    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                    """,
                    [str(source_path), str(output_path)],
                )
                rows_before = query_scalar(
                    f"SELECT count(*) FROM {source_sql}", [str(source_path)]
                )
                photos_dropped = query_scalar(
                    f"""
                    SELECT count(DISTINCT photo_id)
                    FROM {source_sql}
                    WHERE photo_id NOT IN (SELECT photo_id FROM available_photo_ids)
                    """,
                    [str(source_path)],
                )
                observations_dropped = query_scalar(
                    f"""
                    SELECT count(*)
                    FROM (
                        SELECT DISTINCT gbifID FROM {source_sql}
                        EXCEPT
                        SELECT DISTINCT gbifID FROM read_parquet(?)
                    )
                    """,
                    [str(source_path), str(output_path)],
                )
                observations_kept = query_scalar(
                    "SELECT count(DISTINCT gbifID) FROM read_parquet(?)",
                    [str(output_path)],
                )
                photo_count = query_scalar(
                    "SELECT count(DISTINCT photo_id) FROM read_parquet(?)",
                    [str(output_path)],
                )
                split_metadata[split] = {
                    "rows_before": rows_before,
                    "rows_kept": kept_rows,
                    "photos_dropped": photos_dropped,
                    "observations_dropped": observations_dropped,
                }
                output_metadata[split] = {
                    **parent_outputs.get(split, {}),
                    "file": output_path.name,
                    "sha256": sha256_file(output_path),
                    "row_count": kept_rows,
                    "exported_observation_count": observations_kept,
                    "observations_without_photos": (
                        parent_outputs.get(split, {}).get(
                            "partition_observation_count", observations_kept
                        )
                        - observations_kept
                    ),
                    "photo_count": photo_count,
                }

            photo_observations_path = snapshot_dir / "photo_observations.parquet"
            photo_observations_output = temp_dir / photo_observations_path.name
            photo_rows_before = query_scalar(
                "SELECT count(*) FROM read_parquet(?)",
                [str(photo_observations_path)],
            )
            con.execute(
                """
                INSERT INTO dropped_photo_ids
                SELECT DISTINCT photo_id
                FROM read_parquet(?)
                WHERE photo_id NOT IN (
                    SELECT photo_id FROM available_photo_ids
                )
                """,
                [str(photo_observations_path)],
            )
            con.execute(
                """
                COPY (
                    SELECT *
                    FROM read_parquet(?) AS source
                    WHERE source.photo_id IN (
                        SELECT photo_id FROM available_photo_ids
                    )
                )
                TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                """,
                [str(photo_observations_path), str(photo_observations_output)],
            )
            photo_rows_kept = query_scalar(
                "SELECT count(*) FROM read_parquet(?)",
                [str(photo_observations_output)],
            )
            photo_count = query_scalar(
                "SELECT count(DISTINCT photo_id) FROM read_parquet(?)",
                [str(photo_observations_output)],
            )
            photo_observations_metadata = {
                **parent_photo_observations,
                "file": photo_observations_output.name,
                "sha256": sha256_file(photo_observations_output),
                "row_count": photo_rows_kept,
                "unique_photo_count": photo_count,
            }

            dropped_ids_path = temp_dir / "dropped_photo_ids.parquet"
            con.execute(
                """
                COPY (
                    SELECT DISTINCT photo_id FROM dropped_photo_ids
                    ORDER BY photo_id
                )
                TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                """,
                [str(dropped_ids_path)],
            )
            dropped_id_count = query_scalar(
                "SELECT count(*) FROM read_parquet(?)", [str(dropped_ids_path)]
            )
            photo_observations_dropped = query_scalar(
                """
                SELECT count(DISTINCT photo_id)
                FROM read_parquet(?)
                WHERE photo_id NOT IN (
                    SELECT photo_id FROM available_photo_ids
                )
                """,
                [str(photo_observations_path)],
            )

        manifest = {
            **parent_manifest,
            "dataset_version": version,
            "snapshot_id": snapshot_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "snapshot_path": f"{version}/{snapshot_id}",
            "outputs": {
                **parent_manifest.get("outputs", {}),
                **output_metadata,
            },
            "photo_observations": photo_observations_metadata,
            "dropped_photo_ids": {
                "file": dropped_ids_path.name,
                "sha256": sha256_file(dropped_ids_path),
                "row_count": dropped_id_count,
            },
            "reconciliation": {
                "parent_snapshot": {
                    "path": _provenance_path(snapshot_dir),
                    "manifest_sha256": sha256_file(parent_manifest_path),
                },
                "photos_dir": [_provenance_path(d) for d in photos_dirs],
                "available_photo_count": len(available_photo_ids),
                "splits": split_metadata,
                "photo_observations": {
                    "rows_before": photo_rows_before,
                    "rows_kept": photo_rows_kept,
                    "photos_dropped": photo_observations_dropped,
                },
            },
        }
        (temp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temp_dir, snapshot_path)
        manifest["snapshot_path"] = str(snapshot_path)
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

    reconcile_parser = subparsers.add_parser(
        "reconcile", help="Filter an export snapshot to photos present on disk."
    )
    reconcile_parser.add_argument("--snapshot-dir", type=Path, required=True)
    reconcile_parser.add_argument(
        "--photos-dir",
        type=Path,
        action="append",
        default=[],
    )

    reconcile_parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_path("datasets/gbif_cv_pheno/exports"),
    )
    reconcile_parser.add_argument("--version", required=True)

    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_split_manifest(
            args.db, args.manifest, args.source_id, args.overwrite
        )
    elif args.command == "generate":
        result = generate_split_manifest(
            args.db, args.manifest, args.source_id, args.overwrite
        )
    elif args.command == "export":
        result = export_split_parquets(
            args.db,
            args.manifest,
            args.output_dir,
            args.version,
            args.source_id,
        )
    else:
        result = reconcile_export_with_photos(
            args.snapshot_dir,
            args.output_dir,
            args.version,
            args.photos_dir,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
