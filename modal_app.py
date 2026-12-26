"""Modal serverless ASGI deployment for the iNaturalist Phenology FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "inat-phenology-cv"
HF_CACHE_DIR = "/vol/hf_cache"
ROOT_DIR = Path(__file__).resolve().parent

MODELS_CONFIG = [
    {
        "name": "cv_pheno_bioclip2",
        "version": 1,
        "description": "BioCLIP 2 (1-block unfrozen) + CLAM-MB MIL",
        "hf_repo_id": "etiennegodin/inat-phenology-models",
        "hf_filename": "checkpoints/13a2c0e39013484599814efb261dcc52.pth",
        "hf_calibration_filename": "checkpoints/bioclip2_calibration.json",
    },
    {
        "name": "cv_pheno_dinov3",
        "version": 1,
        "description": "DINOv3 ViT-B/16 (frozen) + Patch Cross-Attention",
        "hf_repo_id": "etiennegodin/inat-phenology-models",
        "hf_filename": "checkpoints/6b00e7f8cb8d4768a2c845f0f03e0c71.pth",
        "hf_calibration_filename": "checkpoints/dinov3_calibration.json",
    },
]

hf_cache_volume = modal.Volume.from_name(
    "inat-phenology-hf-cache", create_if_missing=True
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .add_local_file(ROOT_DIR / "pyproject.toml", "/app/pyproject.toml", copy=True)
    .add_local_file(ROOT_DIR / "README.md", "/app/README.md", copy=True)
    .add_local_dir(
        ROOT_DIR / "external" / "inat_dataset_tools",
        "/app/external/inat_dataset_tools",
        copy=True,
        ignore=[".git", "**/__pycache__"],
    )
    .add_local_dir(
        ROOT_DIR / "external" / "dinov3",
        "/app/external/dinov3",
        copy=True,
        ignore=[".git", "**/__pycache__"],
    )
    .add_local_dir(
        ROOT_DIR / "src",
        "/app/src",
        copy=True,
        ignore=["**/__pycache__"],
    )
    .add_local_dir(ROOT_DIR / "configs", "/app/configs", copy=True)
    .add_local_dir(ROOT_DIR / "queries", "/app/queries", copy=True)
    .run_commands(
        "pip install --upgrade pip",
        "pip install /app/external/inat_dataset_tools[client,sql]",
        "pip install -e /app[app]",
        "mkdir -p /tmp/inat_app/photos",
    )
    .pip_install("psutil")
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "MODEL_DEVICE": "auto",
            "INAT_APP_CORS_ORIGINS": "*",
            "INAT_APP_DB_PATH": "/tmp/inat_app/inference.duckdb",
            "INAT_APP_PHOTO_CACHE_DIR": "/tmp/inat_app/photos",
            "INAT_APP_SQL_DIR": "/app/queries",
            "INAT_APP_MODEL_NAME": "cv_pheno_bioclip2",
            "INAT_APP_MODEL_VERSION": "1",
            "INAT_APP_MODELS_JSON": json.dumps(MODELS_CONFIG),
        }
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="T4",
    memory=8192,
    scaledown_window=120,
    timeout=300,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={HF_CACHE_DIR: hf_cache_volume},
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    """Serve the FastAPI phenology inference application on Modal."""
    import os

    os.makedirs("/tmp/inat_app/photos", exist_ok=True)
    from plant_pheno.app import create_app

    return create_app()
