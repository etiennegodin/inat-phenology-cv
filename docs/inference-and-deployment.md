# Inference and deployment

Inference takes a registered model and turns iNaturalist observations into validated predictions. The CLI remains available, and a local browser app/API now provides a single-observation workflow over the same pipeline. The app is read-only: it does not post annotations to iNaturalist.

The browser app is an optional install profile: `pip install -e ".[app]"`. It uses FastAPI and Uvicorn and serves the page and API from the same origin.

> **Scope note:** The core focus of this project is the data pipeline, multi-instance vision modeling, evaluation, and inference pipeline (`src/plant_pheno/inference/`). The web UI (`src/plant_pheno/web/`), FastAPI wrapper (`src/plant_pheno/app.py`), and Modal/HF Spaces deployment scaffolding (`deploy/modal_app.py`, `scripts/deploy_hf_space.py`) were built with AI assistance to make the models easy to try live.

## Scoring pipeline

1. Fetch observation metadata and photo IDs from iNaturalist.
2. Validate the raw response (shape, observation ID, and photo URLs).
3. Sync photos to local storage.
4. Validate the record against the project's rules.
5. Load the registered model from MLflow.
6. Predict on each observation's bag of photos.
7. Apply per-class thresholds and write predictions to DuckDB.

The code is in `src/plant_pheno/inference/` (`sync.py`, `validator.py`, `predictor.py`, `pipeline.py`), backed by the [`inat_dataset_tools`](../external/inat_dataset_tools/README.md) submodule (`inat_client` and `sql_pipeline`).

## Two layers of validation

I split validation on purpose:

- **Client-level:** is the API response well-formed, and are the IDs and URLs correct? This happens at acquisition time.
- **Record-level:** do the business rules hold? Pydantic models check this once the photos are synced.

Taxon membership (is this a flowering plant?) is a property on the validated record, not a raising validator. A non-flowering observation isn't corrupt data, it's out of scope, and the pipeline should be able to say so without treating it as an error.

## The registered model

I log the model as an `mlflow.pyfunc.PythonModel` wrapper (`core/pyfunc.py`). My first attempt, `mlflow.pytorch.log_model`, serialized class references with cloudpickle, which broke after refactors. The pyfunc approach is sturdier.

The artifact is:

- a lean checkpoint (model weights plus the parameters needed to rebuild the model),
- a separate JSON file of per-class thresholds, extracted from the evaluation metrics at registration time.

Preprocessing lives inside the artifact, so a caller only provides image paths. The wrapper takes a list of per-observation inputs, which matches how the model handles variable-length bags.

## Prediction store

Predictions go into DuckDB, following the same raw and staged pattern as the rest of the data layer. The serving schema is separate from the training one on purpose, so serving can be deployed without any training data.

Core serving tables: observations, photos, models (name, version, thresholds), predictions, and attention weights.

Predictions and attention weights use composite primary keys, `(observation_id, model_id)` and `(observation_id, model_id, class_name)`, instead of a surrogate ID. Re-running a model on an observation overwrites in place via `ON CONFLICT ... DO UPDATE`, so reruns don't pile up duplicates.

## Operational notes

- Config knows about the environment (`local` or `colab`).
- The CLI photo directory and the app photo cache are local files. The app cache is separate from the durable database and model artifacts.
- The model is pulled from tracked MLflow artifacts, so a prediction can be traced back to a run.

## Post-hoc calibration & locked thresholds

Models trained with `pos_weight` produce skewed raw probabilities on rarer classes (`Fruiting`, `Flower_Budding`). Post-hoc per-class Platt scaling and plateau-centered F1 thresholds are fit strictly on `val` via `scripts/fit_calibration.py` (`plant_pheno.calibration`) and persisted as versioned JSON files under `artifacts/calibration/<run_id>.calibration.json`.

At inference time, `plant_pheno.inference.calibration.CalibrationParams` wraps `ml_eval_tools.calibration.params.CalibrationParams` (staying strictly NumPy-only in Modal and `.github/workflows/deploy.yml`, which install base `external/ml_eval_tools` without `[fit]` or `[metrics]`) to apply `sigmoid(scale * logit + bias)` and threshold calibrated probabilities in `CLASS_ORDER`. On the training/evaluation side, `plant_pheno.calibration` delegates fitting, calibration diagnostics, and plateau-centered F1 threshold selection to `ml_eval_tools`. `resolve_checkpoint_and_calibration()` auto-discovers `<checkpoint_stem>.calibration.json` next to a local `.pth` checkpoint (falling back to `calibration.json` in single-model directories or HF model repos).

## Hugging Face Hub model repos & serving

Each finalist model is published in its own Hugging Face Model Repo via `scripts/upload_model_hf.py` with a flat root layout (`model.pth`, `calibration.json`, `metadata.json`, `README.md`) and version tags:

- [`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2) (`plant_pheno_bioclip2`, `v2`)
- [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3) (`plant_pheno_dinov3`, `v1`)

The local web UI can be launched via `inat-plant-phenology-app`, and `deploy/modal_app.py` serves both model repos on Modal T4 GPUs behind the [HF Static Space](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology).

## Status

CLI inference works end to end: a registered model or local/HF checkpoint takes an iNaturalist URL and returns calibrated per-class phenology probabilities, locked-threshold binary predictions, and attention weights. A live web demo is hosted on [Hugging Face Spaces](https://huggingface.co/spaces/etiennegodin/inat-plant-phenology) (Static Space frontend calling a serverless Modal T4 GPU backend serving BioCLIP 2 and DINOv3).
