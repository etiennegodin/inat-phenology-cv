"""Modal serverless ASGI deployment for the iNaturalist Phenology FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "inat-phenology-cv"
HF_CACHE_DIR = "/vol/hf_cache"
ROOT_DIR = Path(__file__).resolve().parents[1]

MODELS_CONFIG = [
    {
        "name": "plant_pheno_bioclip2",
        "version": 2,
        "description": "BioCLIP 2 (1-block unfrozen) + CLAM-MB MIL",
        "hf_repo_id": "etiennegodin/plant-phenology-bioclip2",
        "hf_filename": "model.pth",
        "hf_calibration_filename": "calibration.json",
    },
    {
        "name": "plant_pheno_dinov3",
        "version": 1,
        "description": "DINOv3 ViT-B/16 (frozen) + Patch Cross-Attention",
        "hf_repo_id": "etiennegodin/plant-phenology-dinov3",
        "hf_filename": "model.pth",
        "hf_calibration_filename": "calibration.json",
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
        ROOT_DIR / "external" / "ml_eval_tools",
        "/app/external/ml_eval_tools",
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
        "pip install /app/external/ml_eval_tools",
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
            "INAT_APP_MODEL_NAME": "plant_pheno_bioclip2",
            "INAT_APP_MODEL_VERSION": "2",
            "INAT_APP_MODELS_JSON": json.dumps(MODELS_CONFIG),
        }
    )
)

app = modal.App(APP_NAME)


@app.cls(
    image=image,
    gpu="T4",
    memory=8192,
    scaledown_window=120,
    timeout=300,
    enable_memory_snapshot=True,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={HF_CACHE_DIR: hf_cache_volume},
)
@modal.concurrent(max_inputs=8)
class PhenologyWebApp:
    """Modal ASGI service using CPU memory snapshots with fast GPU restore."""

    @modal.enter(snap=True)
    def load_to_cpu(self) -> None:
        """Preload heavy imports and default model weights into CPU RAM."""
        import os

        os.makedirs("/tmp/inat_app/photos", exist_ok=True)
        # No GPU is attached while taking a CPU memory snapshot.
        os.environ["MODEL_DEVICE"] = "cpu"
        from plant_pheno.app import _build_predictor_for_spec, load_settings

        self.settings = load_settings()
        self.predictor = _build_predictor_for_spec(
            self.settings.inference_params.model_name,
            self.settings.inference_params.model_version,
            self.settings.inference_params.db_path,
            self.settings.model_specs,
        )
        self.predictor._load_model()

    @modal.enter(snap=False)
    def move_to_gpu(self) -> None:
        """Move snapshotted weights to CUDA after restore and build FastAPI app."""
        import os

        import torch

        from plant_pheno.app import create_app
        from plant_pheno.inference import InatDataSynchronizer, InatInferencePipeline

        os.makedirs("/tmp/inat_app/photos", exist_ok=True)
        os.environ["MODEL_DEVICE"] = "auto"

        if torch.cuda.is_available() and hasattr(self.predictor.model, "to"):
            self.predictor.model.to("cuda")

        pipeline = InatInferencePipeline(
            sync=InatDataSynchronizer(
                db_path=self.settings.inference_params.db_path,
                photo_target_dir=self.settings.inference_params.photo_target_dir,
                sql_dir=self.settings.inference_params.sql_dir,
            ),
            predictor=self.predictor,
        )
        self.fastapi_app = create_app(settings=self.settings, pipeline=pipeline)

    @modal.asgi_app(label=f"{APP_NAME}-web")
    def web(self):
        """Serve the FastAPI phenology inference application on Modal."""
        return self.fastapi_app
