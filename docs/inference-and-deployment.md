# Inference and deployment

Inference takes a registered model and turns iNaturalist observations into validated predictions. The CLI remains available, and a local browser app/API now provides a single-observation workflow over the same pipeline. The app is read-only: it does not post annotations to iNaturalist.

The browser app is an optional install profile: `pip install -e ".[app]"`. It uses FastAPI and Uvicorn and serves the page and API from the same origin.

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

Serving tables: observations, photos, models (name, version, thresholds), predictions, and attention weights.

Predictions and attention weights use composite primary keys, `(observation_id, model_id)` and `(observation_id, model_id, class_name)`, instead of a surrogate ID. Re-running a model on an observation overwrites in place via `ON CONFLICT ... DO UPDATE`, so reruns don't pile up duplicates.

## Operational notes

- Config knows about the environment (`local` or `colab`).
- The CLI photo directory and the app photo cache are local files. The app cache is separate from the durable database and model artifacts.
- The model is pulled from tracked MLflow artifacts, so a prediction can be traced back to a run.

## Run the local app

Install the app dependencies and start the server:

```bash
pip install -e ".[app]"
export MLFLOW_TRACKING_URI=http://localhost:5000
inat-phenology-app
```

Open `http://127.0.0.1:8000`. The server binds to loopback by default; this is for local use, not public internet exposure. The API is also available at `POST /api/predict` with JSON `{"url":"https://www.inaturalist.ca/observations/409673980"}`. `GET /api/health` is a liveness check.

The page distinguishes each raw model score from its thresholded label. Scores are not described as calibrated confidence. Per-photo attention is shown as a model weighting signal, not as a guaranteed explanation. The print button opens a print-friendly version of the result.

### Settings

| Environment variable | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Local MLflow tracking/model registry |
| `INAT_APP_MODEL_NAME` | `cv_pheno_bioclip` | Registered model to load |
| `INAT_APP_MODEL_VERSION` | latest registered version | Pin a numeric model version |
| `INAT_APP_DB_PATH` | local config's `paths.inference_db_path` | Persistent inference DuckDB file |
| `INAT_APP_SQL_DIR` | local config's `paths.sql_dir` | SQL scripts used by the existing sync pipeline |
| `INAT_APP_PHOTO_CACHE_DIR` | `<data_root>/inference_cache/photos` | Separate disposable image cache |
| `INAT_APP_PHOTO_CACHE_MAX_BYTES` | `1073741824` (1 GiB) | Target cache size before a run; the current result's photos are protected for display |
| `INAT_APP_PHOTO_CACHE_MAX_AGE_DAYS` | `7` | Evict cache entries older than this |
| `INAT_APP_HOST` | `127.0.0.1` | Bind address; do not expose publicly without access controls |
| `PORT` | `8000` | HTTP port |

The app reuses the newest registered model once it has loaded it; pin a version to keep a deployment fixed. Keep `MLFLOW_TRACKING_URI`, `INAT_APP_DB_PATH`, and `INAT_APP_SQL_DIR` pointed at the host's local services/files.

### Photo-cache lifecycle

Downloaded images are inputs to inference, not durable prediction records. The app stores them in a dedicated cache directory, prunes expired and oldest image files before a run, and protects the just-used observation's photos after a run so they can be shown on the result page. If that single observation alone exceeds the configured size limit, its images remain available until a later run can evict them. Cache cleanup only targets direct child files named with numeric iNaturalist photo IDs and `.jpg`, `.jpeg`, or `.png`; unrelated files are left alone.

When an image is evicted, `serving.photos.downloaded` may remain stale until that observation is requested again. The synchronizer checks the actual local files on every request and corrects the requested records before downloading missing photos. Do not put the DuckDB file or MLflow artifacts inside the disposable photo-cache directory.

The current CLI defaults to its configured `photo_target_dir`; the app uses its own cache directory by default. The model registry/artifacts and DuckDB are not cache entries and are never evicted by this policy.

## Hosting considerations

The supported first step is local development. For a small machine, keep the MLflow artifacts and `inference.duckdb` on persistent local storage and back them up separately from the photo cache.

Cloud Run's ordinary container filesystem is temporary. Because this project intends to keep both MLflow artifacts and DuckDB as local files, Cloud Run would need a compatible persistent-volume arrangement and a deliberate single-writer/concurrency design for DuckDB. Do not deploy publicly by simply changing the bind address: the MVP has no user authentication, request quotas, or annotation OAuth. Compare operational cost and persistent-storage options before choosing Cloud Run over a small machine.
