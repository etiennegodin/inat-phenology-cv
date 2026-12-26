"""Build and upload the Hugging Face Static Space frontend bundle."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = PROJECT_ROOT / "src" / "plant_pheno" / "web"
DEFAULT_SPACE_ID = "etiennegodin/inat-phenology-cv"
DEFAULT_MODAL_URL = "https://manateetiti--inat-phenology-cv-web.us-east.modal.run"
DEFAULT_OUT_DIR = PROJECT_ROOT / "build" / "hf_space"

SPACE_README = """---
title: iNaturalist Plant Phenology Predictor
emoji: 🌸
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Multi-photo plant phenology classifier (BioCLIP 2 & DINOv3)
---

# iNaturalist Plant Phenology Predictor

Interactive demo for [inat-phenology-cv](https://github.com/etiennegodin/inat-phenology-cv):
multi-image, multi-label plant phenology classification (**Flowering**, **Fruiting**,
**Flower Budding**) with photo-level attention weights.

- **Frontend:** Hosted on Hugging Face Static Spaces.
- **Inference Backend:** Serverless T4 GPU FastAPI service on Modal serving
  **BioCLIP 2 (1-block, CLAM-MB)** and **DINOv3 (frozen, Patch Cross-Attention)**.
"""


def build_static_bundle(api_base: str, out_dir: Path) -> Path:
    """Stage the static frontend files pointing at ``api_base``.

    Args:
        api_base: Base HTTPS URL of the deployed Modal FastAPI backend.
        out_dir: Directory where the HF Static Space bundle will be written.

    Returns:
        Path to the staged directory.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "static").mkdir(parents=True)

    (out_dir / "README.md").write_text(SPACE_README, encoding="utf-8")

    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    clean_base = api_base.rstrip("/")
    meta_tag = f'    <meta name="inat-api-base" content="{clean_base}" />\n'
    html, link_count = re.subn(
        r'([ \t]*)<link\s+rel="stylesheet"\s+href="/static/styles\.css"\s*/?>',
        meta_tag + r'\1<link rel="stylesheet" href="static/styles.css" />',
        html,
        count=1,
    )
    if link_count != 1:
        raise RuntimeError(
            "Could not find /static/styles.css link tag in index.html "
            "to inject API base."
        )
    html, script_count = re.subn(
        r'src="/static/app\.js"',
        'src="static/app.js"',
        html,
        count=1,
    )
    if script_count != 1:
        raise RuntimeError("Could not find /static/app.js script tag in index.html.")
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    shutil.copy2(WEB_DIR / "static" / "app.js", out_dir / "static" / "app.js")
    shutil.copy2(WEB_DIR / "static" / "styles.css", out_dir / "static" / "styles.css")
    return out_dir


def main() -> None:
    """CLI entry point to stage and optionally upload the HF Static Space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space-id", default=DEFAULT_SPACE_ID)
    parser.add_argument("--api-base", default=DEFAULT_MODAL_URL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument(
        "--message",
        default="Deploy static frontend backed by Modal T4 GPU API",
    )
    args = parser.parse_args()

    staged = build_static_bundle(api_base=args.api_base, out_dir=args.out_dir)
    print(f"Staged static Space bundle at {staged}")
    if args.stage_only:
        return

    hf_bin = shutil.which("hf") or str(Path.home() / ".local" / "bin" / "hf")
    cmd = [
        hf_bin,
        "upload",
        args.space_id,
        str(staged),
        ".",
        "--type",
        "space",
        "--commit-message",
        args.message,
    ]
    upload_env = os.environ.copy()
    upload_env.pop("HF_HUB_OFFLINE", None)
    subprocess.run(cmd, check=True, env=upload_env)


if __name__ == "__main__":
    main()
