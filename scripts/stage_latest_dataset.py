#!/usr/bin/env python3

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DST_DIR = PROJECT_ROOT / "data"


def main(dataset_name: str, version: int):
    dataset_dir = PROJECT_ROOT / "datasets" / dataset_name / f"exports/v{version}"
    exports_dirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
    sorted_exports_dirs = sorted(exports_dirs)
    assert sorted_exports_dirs, f"No {dataset_dir}/* found"
    src = sorted_exports_dirs[-1]

    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, DST_DIR / item.name)

    print(f"Copied contents of {src} to {DST_DIR}")


if __name__ == "__main__":
    main("gbif_cv_pheno", 1)
