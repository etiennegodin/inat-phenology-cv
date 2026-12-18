from __future__ import annotations

import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import mlflow
import optuna
from dotenv import load_dotenv
from mlflow import MlflowClient, MlflowException
from omegaconf import DictConfig, OmegaConf
from sqlalchemy.engine import make_url
from torch import cuda

from . import cache, evaluation, train
from .config import (
    CHECKPOINT_SHA256_TAG,
    CONFIG_DIR,
    OPTUNA_PRUNERS,
    OPTUNA_SAMPLERS,
    SEARCH_SPACES,
    InferenceParams,
    IngestPhotosParams,
    cfg_to_runtime,
    eval_params_from_cfg,
    model_params_from_cfg,
    optimizer_params_from_cfg,
    resolved_container,
    scheduler_params_from_cfg,
    training_params_from_cfg,
)
from .config.choices import format_available_choices, validate_config_choices
from .core.device import get_device, set_device
from .inference import InatInferencePipeline
from .infra import (
    init_logger,
    mlflow_socks_patch,  # noqa
    resolve_mlflow_experiment,
    resolve_model_info_for_run,
    resolve_resume_run,
    resolve_run_id_from_registered_model,
    resolve_uri,
    seed_everything,
)
from .status import status
from .train import (
    Checkpoint,
    build_train_cached_data_pipeline,
    build_train_data_pipeline,
)
from .tune import load_tune_resume_config, make_objective, resolve_study_name
from .utils import _instantiate, file_sha256

if TYPE_CHECKING:
    from .core.model import PhenologyModel

mlflow.enable_system_metrics_logging()
mlflow.system_metrics.set_system_metrics_sampling_interval(10)
mlflow.system_metrics.set_system_metrics_samples_before_logging(3)

COMMANDS: dict[str, callable] = {}


def _command(name: str):
    def decorator(fn):
        COMMANDS[name] = fn
        return fn

    return decorator


def _require_colab_gpu(cfg: DictConfig) -> None:
    if cfg.env_name == "colab" and not cuda.is_available():
        raise RuntimeError(
            "Attempted to load env=colab on a non-gpu session "
            f"(env_name={cfg.env_name})"
        )


def _log_resolved_config(cfg: DictConfig, runtime) -> None:
    payload = resolved_container(cfg)
    mlflow.log_dict(payload, "configs.json")
    mlflow.log_params({"git_branch": runtime.git_branch})
    mlflow.log_params(runtime.dataset_params.to_dict())
    mlflow.log_params(runtime.dataloaders_params.to_dict())


def _create_optuna_storage(
    default_storage: str,
) -> optuna.storages.RDBStorage:

    storage_url = os.environ.get(
        "OPTUNA_STORAGE_URL",
        default_storage,
    ).strip()

    if not storage_url:
        raise ValueError("Optuna storage URL is empty")

    url = make_url(storage_url)

    print(f"Connecting Optuna to {url.host}:{url.port}/{url.database}")

    return optuna.storages.RDBStorage(url=storage_url)


def _log_run_file() -> None:
    log_path = Path.cwd() / "log.log"
    if log_path.exists():
        mlflow.log_artifact(str(log_path))


@_command("cache")
def cache_cmd(cfg: DictConfig):
    runtime = cfg_to_runtime(cfg)
    seed_everything(cfg.seed, set_cuda_deterministic=False)
    _require_colab_gpu(cfg)

    model_params = model_params_from_cfg(cfg.model)

    cache.execute(
        configs=runtime,
        model_params=model_params,
        seed=cfg.seed,
        force_recache=runtime.dataset_params.cache.force_recache,
    )


@_command("train")
def train_cmd(cfg: DictConfig):
    runtime = cfg_to_runtime(cfg)
    seed_everything(cfg.seed, set_cuda_deterministic=False)
    _require_colab_gpu(cfg)

    device = get_device()
    print("Connecting to mlflow")
    mlflow.set_tracking_uri(resolve_uri())
    print("Initalizing experiment")

    model_params = model_params_from_cfg(cfg.model)
    optim_params = optimizer_params_from_cfg(cfg)
    scheduler_params = scheduler_params_from_cfg(cfg)
    training_params = training_params_from_cfg(cfg, best_objective=1e-5)

    if runtime.dataset_params.cache.enable:
        cache_dir = cache.ensure_cached_embeddings(runtime, model_params, cfg.seed)
        data = build_train_cached_data_pipeline(
            runtime, cache_dir, device, seed=cfg.seed
        )
    else:
        data = build_train_data_pipeline(
            runtime, cfg.model.backbone, device, seed=cfg.seed
        )

    resolve_mlflow_experiment(cfg)

    with mlflow.start_run() as parent_run:
        parent_run_id = parent_run.info.run_id
        print(f"\n{'=' * 60}")
        print(f"MLflow Run ID: {parent_run_id}")
        print(f"{'=' * 60}\n")

        _log_resolved_config(cfg, runtime)
        train.run_training(
            configs=runtime,
            model_params=model_params,
            optim_params=optim_params,
            scheduler_params=scheduler_params,
            training_params=training_params,
            data=data,
            device=device,
            use_cached=runtime.dataset_params.cache.enable,
        )
        _log_run_file()


@_command("tune")
def tune_cmd(cfg: DictConfig):
    mlflow.set_tracking_uri(resolve_uri())

    if cfg.tune.resume:
        resume_name = cfg.tune.resume_name
        if not resume_name:
            raise ValueError("tune.resume_name is required when tune.resume=True")
        run_id = resolve_resume_run(None, resume_name)
        cfg, search_space = load_tune_resume_config(
            run_id,
            resume_name,
            SEARCH_SPACES,
        )
        parent_run = mlflow.get_run(run_id)
        experiment = mlflow.MlflowClient().get_experiment(parent_run.info.experiment_id)
    else:
        run_id = None
        experiment = resolve_mlflow_experiment(cfg)
        search_space = SEARCH_SPACES[cfg.tune.search_space]

    runtime = cfg_to_runtime(cfg)
    _require_colab_gpu(cfg)
    device = get_device()
    seed_everything(cfg.seed, set_cuda_deterministic=False)

    if runtime.dataset_params.cache.enable:
        # Base model params from compose configs
        # Not fed in tuning workflow and actual hp reinstanced per objective
        default_model_params = model_params_from_cfg(cfg.model)
        cache_dir = cache.ensure_cached_embeddings(
            runtime, default_model_params, cfg.seed
        )
        data = build_train_cached_data_pipeline(
            runtime, cache_dir, device, seed=cfg.seed
        )
    else:
        data = build_train_data_pipeline(
            runtime, cfg.model.backbone, device, seed=cfg.seed
        )

    with mlflow.start_run(run_id=run_id) as parent_run:
        parent_run_id = parent_run.info.run_id
        print(f"\n{'=' * 60}")
        print(f"MLflow Run ID: {parent_run_id}")
        print(f"{'=' * 60}\n")

        study_name = resolve_study_name(cfg, parent_run_id)

        tune_params = {
            "n_trials": cfg.tune.n_trials,
            "timeout": cfg.tune.timeout,
            "sampler": cfg.tune.sampler,
            "pruner": cfg.tune.pruner,
            "study_name": study_name,
            "subsample_frac": cfg.tune.subsample_frac,
            "search_space": cfg.tune.search_space,
            "resume": cfg.tune.resume,
        }
        if run_id is None:
            mlflow.log_dict(search_space, "tune_search_space.json")
            mlflow.log_dict(tune_params, "tune_params.json")
            _log_resolved_config(cfg, runtime)
        mlflow.set_tag("optuna.study_name", study_name)

        study = optuna.create_study(
            study_name=study_name,
            storage=_create_optuna_storage(runtime.paths_params.optuna_storage),
            load_if_exists=bool(cfg.tune.resume),
            direction="maximize",
            sampler=_instantiate(OPTUNA_SAMPLERS, cfg.tune.sampler, {"seed": cfg.seed}),
            pruner=_instantiate(
                OPTUNA_PRUNERS,
                cfg.tune.pruner,
                {"n_startup_trials": 3, "n_warmup_steps": 2},
            ),
        )
        study.set_user_attr("mlflow_run_id", parent_run_id)
        study.set_user_attr("mlflow_experiment", experiment.name)

        objective = make_objective(
            configs=runtime,
            data=data,
            cfg=cfg,
            search_space=search_space,
            subsample_frac=cfg.tune.subsample_frac,
        )

        study.optimize(
            objective,
            n_trials=cfg.tune.n_trials,
            show_progress_bar=False,
            callbacks=[],
            timeout=cfg.tune.timeout,
        )
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_dict(study.best_params, "best_params.json")
        mlflow.log_metric("best_pr_norm_excess_macro", study.best_value)
        print(
            f"\n[Optuna] Best trial: #{study.best_trial.number} "
            f" with value {study.best_value:.5f}"
        )
        print(f"[Optuna] Best params: {study.best_params}")
        print("Retraining with full model & best params")

        best_trial_seed = int(cfg.seed) + study.best_trial.number
        seed_everything(best_trial_seed, set_cuda_deterministic=False)
        best = study.best_params
        model_params = model_params_from_cfg(cfg.model, **best)
        training_params = training_params_from_cfg(
            cfg,
            best_objective=1e-5,
            seed=best_trial_seed,
            backbone_decay=best.get("backbone_decay"),
        )
        train.run_training(
            configs=runtime,
            model_params=model_params,
            optim_params=optimizer_params_from_cfg(
                cfg, base_lr=best.get("base_lr", cfg.train.base_lr)
            ),
            scheduler_params=scheduler_params_from_cfg(cfg),
            training_params=training_params,
            data=data,
            device=device,
            use_cached=runtime.dataset_params.cache.enable,
        )
        _log_run_file()


@_command("predict")
def inference_cmd(cfg: DictConfig):
    runtime = cfg_to_runtime(cfg)
    photo_params = IngestPhotosParams()
    inference_params = InferenceParams(
        cfg.predict.model_name,
        cfg.predict.model_version,
        db_path=runtime.paths_params.inference_db_path,
        photo_target_dir=runtime.paths_params.photo_target_dir,
        sql_dir=runtime.paths_params.sql_dir,
    )
    pipeline = InatInferencePipeline.from_params(inference_params)
    urls = OmegaConf.to_container(cfg.predict.urls) if cfg.predict.urls else None
    pipeline.execute(urls, photo_params)


@_command("eval")
def val_cmd(cfg: DictConfig):
    runtime = cfg_to_runtime(cfg)
    device = set_device(cfg.eval.device)

    training_params = training_params_from_cfg(cfg, best_objective=1e-5)
    eval_params = eval_params_from_cfg(cfg)

    # Load model from provided run_id if provided
    if eval_params.run_id is not None:
        model = Checkpoint.from_file(
            checkpoint_path=runtime.paths_params.checkpoint_path,
            run_id=eval_params.run_id,
            device=device,
        ).model
        print(
            f"Loaded model from {runtime.paths_params.checkpoint_path}/"
            f"{eval_params.run_id}.pth"
        )
        model_name, model_version = resolve_model_info_for_run(eval_params.run_id)
        eval_params = replace(
            eval_params,
            model_name=model_name,
            model_version=model_version,
        )

    # Fallback to mlflow
    else:
        print("Connecting to mlflow")
        mlflow_uri = resolve_uri()
        client = MlflowClient(mlflow_uri)

        model_name, model_version = eval_params.model_name, eval_params.model_version

        # Get registered model run_id
        run_id = resolve_run_id_from_registered_model(
            mlflow_uri=mlflow_uri, model_name=model_name, model_version=model_version
        )

        if run_id is None:
            raise UserWarning(
                f"Unexpected error, model {model_name}_{model_version} doesn't"
                " have a run_id"
            )

        # Store run_id to eval_params if found
        eval_params = replace(eval_params, run_id=run_id)
        target_path = Path(f"{runtime.paths_params.checkpoint_path}/{run_id}.pth")

        use_local = False

        # Load from checkpoint dir if exists
        if target_path.exists() and target_path.is_file():
            expected_sha = client.get_run(run_id).data.tags.get(CHECKPOINT_SHA256_TAG)
            if expected_sha is None:
                print(
                    f"[warn] No {CHECKPOINT_SHA256_TAG} tag on run {run_id}; "
                    f"loading local checkpoint {target_path}"
                )
                use_local = True
            else:
                actual_sha = file_sha256(target_path)
                if actual_sha == expected_sha:
                    print(f"Verified {CHECKPOINT_SHA256_TAG} ({actual_sha[:12]}...)")
                    use_local = True
                else:
                    print(
                        f"[warn] Checkpoint SHA-256 mismatch for {target_path} "
                        f"(local={actual_sha[:12]} != mlflow={expected_sha[:12]}). "
                        "Falling back to MLflow registry."
                    )

        if use_local:
            model = Checkpoint.from_file(
                checkpoint_path=runtime.paths_params.checkpoint_path,
                run_id=run_id,
                device=device,
            ).model
            print(
                f"Loaded model from {runtime.paths_params.checkpoint_path}/"
                f"{eval_params.run_id}.pth"
            )

        # Last fallback to mlflow registry
        else:
            print(f"Failed to find run {run_id}. Fallback")
            mlflow.set_tracking_uri(mlflow_uri)
            model_uri = f"models:/{cfg.eval.model_name}/{cfg.eval.model_version}"
            try:
                model: PhenologyModel = mlflow.pytorch.load_model(
                    model_uri, map_location=device
                )
                model.to(device)

            except MlflowException:
                pyfunc_model = mlflow.pyfunc.load_model(model_uri)
                model: PhenologyModel = pyfunc_model._model_impl.python_model.model

            print(f"Loaded model {model_uri} from mlflow registry")

    evaluation.execute(runtime, model, training_params, eval_params, device)


@_command("list")
def list_model_cmd(cfg: DictConfig):
    from mlflow import MlflowClient

    print("Connecting to mlflow")
    mlflow.set_tracking_uri(resolve_uri())
    client = MlflowClient()
    registered_models = client.search_registered_models()
    for rm in registered_models:
        print(f"--- Model: {rm.name} ---")
        print(f"Creation Timestamp: {rm.creation_timestamp}")
        print(f"Last Updated: {rm.last_updated_timestamp}")
        for version in rm.latest_versions:
            print(f"  -> Version: {version.version} | Stage: {version.current_stage}")


@_command("options")
def options_cmd(cfg: DictConfig):
    print(format_available_choices())


@_command("status")
def status_cmd(cfg: DictConfig):
    status(cfg_to_runtime(cfg))


@_command("cleanlab")
def cleanlab_cmd(cfg: DictConfig):
    from .cleanlab import run_cleanlab_cv

    return run_cleanlab_cv(cfg)


def _inject_colab_env() -> None:
    if not os.environ.get("COLAB_GPU"):
        return
    if any(arg.startswith("env=") for arg in sys.argv[1:]):
        return
    sys.argv.append("env=colab")


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="config")
def hydra_entry(cfg: DictConfig):
    log_path = Path.cwd() / "log.log"
    logger = init_logger(log_path, logging.INFO)
    logger.info("Starting")
    logger.debug("Configs set up")

    validate_config_choices(cfg)
    command = cfg.command
    if command not in COMMANDS:
        raise ValueError(
            f"Unknown command={command!r}. Choose one of: {sorted(COMMANDS)}"
        )
    return COMMANDS[command](cfg)


def main():
    load_dotenv()
    _inject_colab_env()
    hydra_entry()


if __name__ == "__main__":
    main()
