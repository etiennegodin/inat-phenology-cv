#!/usr/bin/env python3
"""Upload a trained model checkpoint and its calibration artifact to Hugging Face Hub.

Uploads a clean, serving-ready layout to a dedicated HF Model Repo:
  - ``model.pth``: model checkpoint weights & architecture params
  - ``calibration.json``: validated per-class Platt scaling + locked thresholds
  - ``metadata.json``: provenance linking the release back to MLflow ``run_id``

Example:
    python scripts/upload_model_hf.py \\
        --run-id 13a2c0e39013484599814efb261dcc52 \\
        --repo-id etiennegodin/plant-phenology-bioclip2 \\
        --model-name plant_pheno_bioclip2 \\
        --version 2 \\
        --tag v2
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from plant_pheno.config import CLASS_ORDER
from plant_pheno.inference.calibration import CalibrationParams

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints"
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "artifacts" / "calibration"


def resolve_local_artifacts(
    run_id: str,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    calibration_dir: Path = DEFAULT_CALIBRATION_DIR,
    checkpoint_path: Path | None = None,
    calibration_path: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve and validate local checkpoint and calibration files for ``run_id``.

    Args:
        run_id: MLflow run ID identifying the checkpoint and calibration files.
        checkpoint_dir: Directory containing ``<run_id>.pth``.
        calibration_dir: Directory containing ``<run_id>.calibration.json``.
        checkpoint_path: Optional explicit override for the checkpoint file.
        calibration_path: Optional explicit override for the calibration JSON.

    Returns:
        Tuple ``(checkpoint_file, calibration_file)``.

    Raises:
        FileNotFoundError: If either file does not exist.
        ValueError: If the calibration JSON fails ``CalibrationParams`` validation.
    """
    ckpt = checkpoint_path or (checkpoint_dir / f"{run_id}.pth")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt}")

    cal = calibration_path or (calibration_dir / f"{run_id}.calibration.json")
    if not cal.is_file():
        raise FileNotFoundError(f"Calibration file not found: {cal}")

    CalibrationParams.from_json(cal)
    return ckpt, cal


def build_metadata(
    *,
    run_id: str,
    model_name: str,
    model_version: int,
    calibration: CalibrationParams,
) -> dict[str, Any]:
    """Build provenance metadata JSON stored alongside ``model.pth`` on HF Hub."""
    return {
        "model_name": model_name,
        "model_version": int(model_version),
        "run_id": run_id,
        "calibration_method": calibration.method,
        "classes": list(CLASS_ORDER),
        "thresholds": {
            cls_name: float(calibration.thresholds[idx])
            for idx, cls_name in enumerate(CLASS_ORDER)
        },
    }


def upload_model_artifacts(
    *,
    run_id: str,
    repo_id: str,
    model_name: str,
    model_version: int,
    checkpoint_path: Path,
    calibration_path: Path,
    readme_path: Path | None = None,
    tag: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload ``model.pth``, ``calibration.json``, ``metadata.json``, and optional card.

    Args:
        run_id: MLflow run ID for provenance.
        repo_id: Target Hugging Face model repo ID (e.g. ``user/model-name``).
        model_name: Logical registered model name (e.g. ``plant_pheno_bioclip2``).
        model_version: Integer model version (e.g. ``2``).
        checkpoint_path: Validated local ``.pth`` checkpoint file.
        calibration_path: Validated local calibration JSON file.
        readme_path: Optional local Markdown model card uploaded as ``README.md``.
        tag: Optional git tag to create on the HF repo after upload (e.g. ``v2``).
        private: Whether to create the HF repo as private if it doesn't exist.
        commit_message: Optional commit message override.
        dry_run: If True, validate and print planned actions without uploading.

    Returns:
        The provenance metadata dictionary.
    """
    if readme_path is not None and not readme_path.is_file():
        raise FileNotFoundError(f"Model card README not found: {readme_path}")

    calibration = CalibrationParams.from_json(calibration_path)
    metadata = build_metadata(
        run_id=run_id,
        model_name=model_name,
        model_version=model_version,
        calibration=calibration,
    )
    message = (
        commit_message
        or f"Upload {model_name} v{model_version} (run {run_id[:8]}) + calibration"
    )

    if dry_run:
        print(f"[dry-run] Target HF model repo: {repo_id} (private={private})")
        print(f"[dry-run]   {checkpoint_path} -> model.pth")
        print(f"[dry-run]   {calibration_path} -> calibration.json")
        if readme_path is not None:
            print(f"[dry-run]   {readme_path} -> README.md")
        print(f"[dry-run]   metadata.json -> {json.dumps(metadata)}")
        if tag:
            print(f"[dry-run]   create_tag: {tag}")
        return metadata

    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        meta_path = Path(tmp_dir) / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        operations = [
            CommitOperationAdd(
                path_in_repo="model.pth",
                path_or_fileobj=str(checkpoint_path),
            ),
            CommitOperationAdd(
                path_in_repo="calibration.json",
                path_or_fileobj=str(calibration_path),
            ),
            CommitOperationAdd(
                path_in_repo="metadata.json",
                path_or_fileobj=str(meta_path),
            ),
        ]
        if readme_path is not None:
            operations.append(
                CommitOperationAdd(
                    path_in_repo="README.md",
                    path_or_fileobj=str(readme_path),
                )
            )
        commit = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=message,
        )
        print(f"[HF] Committed to {repo_id}: {commit.commit_url}")

    if tag:
        api.create_tag(
            repo_id=repo_id,
            repo_type="model",
            tag=tag,
            tag_message=message,
            exist_ok=True,
        )
        print(f"[HF] Tagged {repo_id}@{tag}")

    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="MLflow run ID of the model.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF model repo ID (e.g. etiennegodin/plant-phenology-bioclip2).",
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Logical model name (e.g. plant_pheno_bioclip2).",
    )
    parser.add_argument(
        "--version",
        type=int,
        required=True,
        help="Model version number (e.g. 2).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory containing <run_id>.pth.",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=DEFAULT_CALIBRATION_DIR,
        help="Directory containing <run_id>.calibration.json.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional explicit path to the .pth checkpoint.",
    )
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=None,
        help="Optional explicit path to the calibration JSON.",
    )
    parser.add_argument(
        "--readme-path",
        type=Path,
        default=None,
        help="Optional local Markdown model card uploaded as README.md.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional git tag to create on the HF model repo (e.g. v2).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HF model repo as private if it does not exist.",
    )
    parser.add_argument(
        "--message",
        default=None,
        help="Optional commit message override.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local artifacts and print upload plan without touching HF Hub.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    ckpt, cal = resolve_local_artifacts(
        run_id=args.run_id,
        checkpoint_dir=args.checkpoint_dir,
        calibration_dir=args.calibration_dir,
        checkpoint_path=args.checkpoint_path,
        calibration_path=args.calibration_path,
    )
    upload_model_artifacts(
        run_id=args.run_id,
        repo_id=args.repo_id,
        model_name=args.model_name,
        model_version=args.version,
        checkpoint_path=ckpt,
        calibration_path=cal,
        readme_path=args.readme_path,
        tag=args.tag,
        private=args.private,
        commit_message=args.message,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
