#!/usr/bin/env python3
"""Export per-photo CC-BY-NC attribution metadata for the reconciled v1 dataset.

Joins the reconciled ``photo_observations.parquet`` table against
``gbif_cv_pheno_v1.duckdb`` (``dataset.all_splits``) and
``gbif_cv_pheno_raw.duckdb`` (``main.multimedia``) to produce a normalized
``photo_attribution.parquet`` keyed on ``photo_id`` (matching ``<photo_id>.jpg``
inside the Hugging Face ``.tar`` shards).

Example:
    python scripts/export_photo_attribution.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "datasets" / "gbif_cv_pheno"


def _resolve_latest_export(dataset_root: Path, export_name: str | None) -> Path:
    v1_root = dataset_root / "exports" / "v1"
    if export_name:
        target = v1_root / export_name
        if not target.is_dir():
            raise FileNotFoundError(f"Export directory not found: {target}")
        return target
    candidates = sorted(p for p in v1_root.iterdir() if p.is_dir())
    if not candidates:
        raise FileNotFoundError(f"No export directories found in {v1_root}")
    return candidates[-1]


def export_photo_attribution(
    *,
    photo_obs_parquet: Path,
    v1_db_path: Path,
    raw_db_path: Path,
    output_path: Path,
) -> dict[str, int]:
    """Build ``photo_attribution.parquet`` with per-photo license & creator fields.

    Args:
        photo_obs_parquet: Path to reconciled ``photo_observations.parquet``.
        v1_db_path: Path to ``gbif_cv_pheno_v1.duckdb``.
        raw_db_path: Path to ``gbif_cv_pheno_raw.duckdb``.
        output_path: Destination path for ``photo_attribution.parquet``.

    Returns:
        Summary dictionary with row and missing-field counts.
    """
    for req in (photo_obs_parquet, v1_db_path, raw_db_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required input not found: {req}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".parquet.tmp")

    con = duckdb.connect()
    try:
        con.execute("SET memory_limit = '4GB'")
        con.execute(f"ATTACH '{v1_db_path}' AS v1 (READ_ONLY)")
        con.execute(f"ATTACH '{raw_db_path}' AS raw_db (READ_ONLY)")

        con.execute(
            """
            CREATE TEMP TABLE po AS
            SELECT
                CAST(photo_id AS BIGINT) AS photo_id,
                MIN(CAST(gbifID AS BIGINT)) AS gbifID,
                MIN(split) AS split
            FROM read_parquet(?)
            GROUP BY CAST(photo_id AS BIGINT)
            """,
            [str(photo_obs_parquet)],
        )

        con.execute(
            """
            CREATE TEMP TABLE target_obs AS
            SELECT DISTINCT gbifID FROM po
            """
        )

        con.execute(
            """
            CREATE TEMP TABLE mm AS
            SELECT
                TRY_CAST(
                    NULLIF(
                        regexp_extract("references", '/photos/([0-9]+)', 1), ''
                    )
                    AS BIGINT
                ) AS photo_id,
                ANY_VALUE(identifier) AS photo_url,
                ANY_VALUE("references") AS photo_page_url,
                ANY_VALUE(creator) AS creator,
                ANY_VALUE(rightsHolder) AS rights_holder,
                ANY_VALUE(license) AS photo_license_url,
                ANY_VALUE(publisher) AS publisher
            FROM raw_db.main.multimedia
            WHERE type = 'StillImage'
              AND CAST(gbifID AS BIGINT) IN (SELECT gbifID FROM target_obs)
            GROUP BY 1
            HAVING photo_id IS NOT NULL
            """
        )

        con.execute(
            """
            CREATE TEMP TABLE photo_attr AS
            WITH obs AS (
                SELECT
                    CAST(gbifID AS BIGINT) AS gbifID,
                    "references" AS observation_url,
                    recordedBy AS recorded_by,
                    license AS observation_license,
                    scientificName AS scientific_name
                FROM v1.dataset.all_splits
            )
            SELECT
                po.photo_id,
                po.gbifID,
                po.split,
                obs.observation_url,
                mm.photo_page_url,
                mm.photo_url,
                COALESCE(mm.rights_holder, mm.creator, obs.recorded_by)
                    AS rights_holder,
                mm.creator,
                obs.recorded_by,
                obs.observation_license,
                mm.photo_license_url,
                COALESCE(mm.publisher, 'iNaturalist') AS publisher,
                obs.scientific_name
            FROM po
            LEFT JOIN obs ON po.gbifID = obs.gbifID
            LEFT JOIN mm ON po.photo_id = mm.photo_id
            ORDER BY po.photo_id
            """
        )

        stats_row = con.execute(
            """
            SELECT
                COUNT(*) AS total_photos,
                SUM(CASE WHEN photo_url IS NULL THEN 1 ELSE 0 END) AS missing_photo_url,
                SUM(CASE WHEN rights_holder IS NULL THEN 1 ELSE 0 END)
                    AS missing_rights_holder,
                SUM(CASE WHEN photo_license_url IS NULL THEN 1 ELSE 0 END)
                    AS missing_photo_license
            FROM photo_attr
            """
        ).fetchone()
        assert stats_row is not None

        con.execute(
            f"COPY photo_attr TO '{tmp_out}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        con.close()

    tmp_out.replace(output_path)
    return {
        "total_photos": int(stats_row[0]),
        "missing_photo_url": int(stats_row[1]),
        "missing_rights_holder": int(stats_row[2]),
        "missing_photo_license": int(stats_row[3]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Local gbif_cv_pheno dataset root.",
    )
    parser.add_argument(
        "--v1-export-dir",
        default=None,
        help="Specific subdirectory under exports/v1/ (default: latest).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Output parquet path (default: <export-dir>/photo_attribution.parquet)."),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    export_dir = _resolve_latest_export(args.dataset_root, args.v1_export_dir)
    output_path = args.output or (export_dir / "photo_attribution.parquet")

    stats = export_photo_attribution(
        photo_obs_parquet=export_dir / "photo_observations.parquet",
        v1_db_path=args.dataset_root / "gbif_cv_pheno_v1.duckdb",
        raw_db_path=args.dataset_root / "gbif_cv_pheno_raw.duckdb",
        output_path=output_path,
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[Attribution] Wrote {output_path} ({size_mb:.2f} MB)")
    for key, val in stats.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
