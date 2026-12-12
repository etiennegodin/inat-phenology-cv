#!/usr/bin/env python3
"""Re-key a non-DINOv3 embedding cache without recomputing its embeddings.

Dry-run by default. Pass --apply to move the cache and update its manifest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir  # noqa: E402

from plant_pheno.cache.helpers import rekey_cached_embeddings
from plant_pheno.config import (  # noqa: E402
    CONFIG_DIR,
    cfg_to_runtime,
    model_params_from_cfg,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Existing cache directory to re-key.",
    )
    parser.add_argument(
        "--env",
        choices=["local", "colab"],
        default="local",
        help="Machine config group (default: local).",
    )
    parser.add_argument(
        "--backbone",
        default=None,
        help="Override model.backbone if it differs from the active config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional Hydra config override; may be supplied more than once.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move the cache and update its manifest (default is a dry run).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = [f"env={args.env}", *args.override]
    if args.backbone:
        overrides.append(f"model.backbone={args.backbone}")

    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=overrides)

    target = rekey_cached_embeddings(
        configs=cfg_to_runtime(cfg),
        model_params=model_params_from_cfg(cfg.model),
        seed=cfg.seed,
        source_dir=args.source,
        dry_run=not args.apply,
    )
    if args.apply:
        print(f"Cache moved and manifest updated: {target}")
    else:
        print(f"Dry run only. Target would be: {target}")
        print("Review the path, then rerun with --apply to perform the migration.")


if __name__ == "__main__":
    main()
