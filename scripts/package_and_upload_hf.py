#!/usr/bin/env python3
"""Package GBIF phenology photos into uncompressed tar shards and upload to
Hugging Face Hub.

Creates flat `<photo_id>.jpg` uncompressed `.tar` archives so Colab can download them
with `hf download` and unpack directly into `/content/images` without changing
`UncachedPhenologyDataset` or `df_img_to_path`.
"""

from __future__ import annotations

import argparse
import os
import tarfile
from pathlib import Path

DEFAULT_DATASET_ROOT = (
    Path(__file__).resolve().parents[1] / "datasets" / "gbif_cv_pheno"
)
DEFAULT_REPO_ID = "etiennegodin/inat-plant-phenology-cc-by-nc-107k"


def _iter_jpgs(photo_dir: Path) -> list[Path]:
    if not photo_dir.is_dir():
        raise FileNotFoundError(f"Photo directory not found: {photo_dir}")
    files = sorted(
        p
        for p in photo_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not files:
        raise ValueError(f"No JPEG files found in {photo_dir}")
    return files


def pack_single_tar(photo_dir: Path, out_tar: Path, force: bool = False) -> Path:
    """Pack all JPEGs in `photo_dir` into a single uncompressed `.tar` at `out_tar`."""
    if out_tar.exists() and not force:
        print(f"[skip] {out_tar} already exists (use --force-repack to rebuild)")
        return out_tar

    files = _iter_jpgs(photo_dir)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar.with_suffix(".tar.tmp")
    with tarfile.open(tmp_tar, mode="w") as tf:
        for path in files:
            tf.add(path, arcname=path.name, recursive=False)
    os.replace(tmp_tar, out_tar)
    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"[packed] {out_tar} ({len(files)} images, {size_mb:.1f} MB)")
    return out_tar


def pack_sharded_tars(
    photo_dir: Path,
    out_dir: Path,
    shard_max_bytes: int,
    force: bool = False,
) -> list[Path]:
    """Pack JPEGs in `photo_dir` into uncompressed `shard_XXXXX.tar` files."""
    existing = sorted(out_dir.glob("shard_*.tar")) if out_dir.is_dir() else []
    if existing and not force:
        print(
            f"[skip] Found {len(existing)} existing shards in {out_dir}"
            " (use --force-repack to rebuild)"
        )
        return existing

    if force and existing:
        for old in existing:
            old.unlink()

    files = _iter_jpgs(photo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards: list[Path] = []
    shard_idx = 0
    current_bytes = 0
    tf: tarfile.TarFile | None = None
    tmp_path: Path | None = None
    final_path: Path | None = None
    shard_count = 0

    def _open_next() -> None:
        nonlocal shard_idx, current_bytes, tf, tmp_path, final_path, shard_count
        final_path = out_dir / f"shard_{shard_idx:05d}.tar"
        tmp_path = final_path.with_suffix(".tar.tmp")
        tf = tarfile.open(tmp_path, mode="w")
        current_bytes = 0
        shard_count = 0
        shard_idx += 1

    def _close_current() -> None:
        nonlocal tf, tmp_path, final_path
        if tf is not None and tmp_path is not None and final_path is not None:
            tf.close()
            os.replace(tmp_path, final_path)
            size_mb = final_path.stat().st_size / (1024 * 1024)
            print(
                f"[packed] {final_path.name} ({shard_count} images, {size_mb:.1f} MB)"
            )
            shards.append(final_path)
            tf = None
            tmp_path = None
            final_path = None

    _open_next()
    try:
        for path in files:
            fsize = path.stat().st_size
            if shard_count > 0 and current_bytes + fsize > shard_max_bytes:
                _close_current()
                _open_next()
            assert tf is not None
            tf.add(path, arcname=path.name, recursive=False)
            current_bytes += fsize
            shard_count += 1
        _close_current()
    except Exception:
        if tf is not None:
            tf.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise

    return shards


def _resolve_v1_export(dataset_root: Path, export_name: str | None) -> Path:
    v1_root = dataset_root / "exports" / "v1"
    if export_name:
        target = v1_root / export_name
        if not target.is_dir():
            raise FileNotFoundError(f"v1 export directory not found: {target}")
        return target
    candidates = sorted(p for p in v1_root.iterdir() if p.is_dir())
    if not candidates:
        raise FileNotFoundError(f"No export subdirectories found in {v1_root}")
    return candidates[-1]


def upload_folder_to_hf(
    repo_id: str,
    local_dir: Path,
    path_in_repo: str,
    private: bool,
    commit_message: str,
    large_folder_root: Path | None = None,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(
        repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True
    )
    if large_folder_root is not None and hasattr(api, "upload_large_folder"):
        print(f"[upload_large_folder] {local_dir} -> {repo_id}:{path_in_repo}")
        api.upload_large_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(large_folder_root),
            allow_patterns=f"{path_in_repo}/*.tar",
        )
        return

    print(f"[upload_folder] {local_dir} -> {repo_id}:{path_in_repo}")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=[
            "smoke_300",
            "v1",
            "v1_tests",
            "v1_full",
            "all",
        ],
        default="smoke_300",
        help=(
            "Which dataset split/subset to package and upload "
            "(v1_full = v1 + v1_tests without smoke_300; default: smoke_300)."
        ),
    )
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID, help="Target HF dataset repo ID."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Local gbif_cv_pheno dataset root.",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="""Staging directory for packed .tar shards
        (default: <dataset-root>/_hf_stage).""",
    )
    parser.add_argument(
        "--v1-export-dir",
        default=None,
        help="""Specific subdirectory under exports/v1/
        to upload (default: latest).""",
    )
    parser.add_argument(
        "--shard-max-mb",
        type=int,
        default=1000,
        help="Max size in MB per v1 .tar shard (default: 1000).",
    )
    parser.add_argument(
        "--force-repack",
        action="store_true",
        help="Rebuild .tar shards even if present.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Pack .tar shards locally without uploading.",
    )
    parser.add_argument(
        "--readme-path",
        type=Path,
        default=None,
        help="Optional local Dataset Card Markdown uploaded as README.md.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Optional frozen split manifest parquet uploaded under manifests/.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional git tag to create on the HF dataset repo (e.g. v1).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create/keep repo public instead of private.",
    )
    return parser.parse_args()


SPLIT_PARQUETS = (
    "train.parquet",
    "val.parquet",
    "test.parquet",
    "test_geo_1.parquet",
    "test_geo_2.parquet",
    "test_geo_3.parquet",
    "test_geo_4.parquet",
    "test_species.parquet",
)


def upload_v1_metadata_and_splits(
    *,
    repo_id: str,
    v1_export_dir: Path,
    private: bool,
    readme_path: Path | None = None,
    manifest_path: Path | None = None,
) -> None:
    """Upload split Parquets to ``data/``, attribution to root, and optional docs."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(
        repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True
    )

    operations: list[CommitOperationAdd] = []
    for name in SPLIT_PARQUETS:
        src = v1_export_dir / name
        if src.is_file():
            operations.append(
                CommitOperationAdd(
                    path_in_repo=f"data/{name}",
                    path_or_fileobj=str(src),
                )
            )

    attr_file = v1_export_dir / "photo_attribution.parquet"
    if attr_file.is_file():
        operations.append(
            CommitOperationAdd(
                path_in_repo="photo_attribution.parquet",
                path_or_fileobj=str(attr_file),
            )
        )

    photo_obs_file = v1_export_dir / "photo_observations.parquet"
    if photo_obs_file.is_file():
        operations.append(
            CommitOperationAdd(
                path_in_repo="manifests/photo_observations.parquet",
                path_or_fileobj=str(photo_obs_file),
            )
        )

    if readme_path is not None:
        if not readme_path.is_file():
            raise FileNotFoundError(f"Dataset README not found: {readme_path}")
        operations.append(
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=str(readme_path),
            )
        )

    if manifest_path is not None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"manifests/{manifest_path.name}",
                path_or_fileobj=str(manifest_path),
            )
        )

    if operations:
        print(
            f"[create_commit] Uploading {len(operations)} metadata/split files "
            f"to {repo_id}"
        )
        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Upload split parquets and metadata ({v1_export_dir.name})",
        )


def main() -> None:
    args = parse_args()
    dataset_root: Path = args.dataset_root
    stage_dir: Path = args.stage_dir or (dataset_root / "_hf_stage")
    private = not args.public
    shard_max_bytes = args.shard_max_mb * 1024 * 1024

    if args.dataset in {"smoke_300", "all"}:
        smoke_tar_dir = stage_dir / "photos" / "smoke_300"
        pack_single_tar(
            photo_dir=dataset_root / "photos" / "smoke_300",
            out_tar=smoke_tar_dir / "smoke_300.tar",
            force=args.force_repack,
        )
        if not args.skip_upload:
            upload_folder_to_hf(
                repo_id=args.repo_id,
                local_dir=dataset_root / "exports" / "smoke_300",
                path_in_repo="exports/smoke_300",
                private=private,
                commit_message="Upload smoke_300 parquet exports",
            )
            upload_folder_to_hf(
                repo_id=args.repo_id,
                local_dir=smoke_tar_dir,
                path_in_repo="photos/smoke_300",
                private=private,
                commit_message="Upload smoke_300 photo tar",
            )

    uploaded_v1_exports = False

    if args.dataset in {"v1", "v1_full", "all"}:
        v1_tar_dir = stage_dir / "photos" / "core"
        pack_sharded_tars(
            photo_dir=dataset_root / "photos" / "train",
            out_dir=v1_tar_dir,
            shard_max_bytes=shard_max_bytes,
            force=args.force_repack,
        )
        v1_export_dir = _resolve_v1_export(dataset_root, args.v1_export_dir)
        if not args.skip_upload:
            upload_v1_metadata_and_splits(
                repo_id=args.repo_id,
                v1_export_dir=v1_export_dir,
                private=private,
                readme_path=args.readme_path,
                manifest_path=args.manifest_path,
            )
            uploaded_v1_exports = True
            upload_folder_to_hf(
                repo_id=args.repo_id,
                local_dir=v1_tar_dir,
                path_in_repo="photos/core",
                private=private,
                commit_message="Upload core split sharded photo tars",
                large_folder_root=stage_dir,
            )
    if args.dataset in {"v1_tests", "v1_full", "all"}:
        v1_tests_tar_dir = stage_dir / "photos" / "ood"
        pack_sharded_tars(
            photo_dir=dataset_root / "photos" / "tests",
            out_dir=v1_tests_tar_dir,
            shard_max_bytes=shard_max_bytes,
            force=args.force_repack,
        )
        v1_export_dir = _resolve_v1_export(dataset_root, args.v1_export_dir)
        if not args.skip_upload:
            if not uploaded_v1_exports:
                upload_v1_metadata_and_splits(
                    repo_id=args.repo_id,
                    v1_export_dir=v1_export_dir,
                    private=private,
                    readme_path=args.readme_path,
                    manifest_path=args.manifest_path,
                )
            upload_folder_to_hf(
                repo_id=args.repo_id,
                local_dir=v1_tests_tar_dir,
                path_in_repo="photos/ood",
                private=private,
                commit_message="Upload OOD split sharded photo tars",
                large_folder_root=stage_dir,
            )

    if not args.skip_upload and args.tag:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="dataset",
            tag=args.tag,
            tag_message=f"Release {args.tag}",
            exist_ok=True,
        )
        print(f"[HF] Tagged {args.repo_id}@{args.tag}")


if __name__ == "__main__":
    main()
