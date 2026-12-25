from dataclasses import replace

import mlflow
import optuna

from ..config import (
    Config,
    ModelParams,
    OptimizerParams,
    SchedulerParams,
    TrainingParams,
)
from ..core import build_pipeline_model, resolve_start_unfreezed
from ..core.device import get_device
from . import (
    build_pipeline_optimizer,
    build_scheduler,
    log_experiment_metadata,
    workflow,
)
from .factory import TrainDataPipeline, build_train_data_pipeline


def run_training(
    configs: Config,
    model_params: ModelParams,
    optim_params: OptimizerParams,
    scheduler_params: SchedulerParams,
    training_params: TrainingParams,
    data: TrainDataPipeline | None = None,
    device=None,
    trial: optuna.Trial | None = None,
    use_cached: bool = False,
):

    # Initialise train modules
    device = get_device()

    # 1. Setup or reuse data
    if data is None:
        data = build_train_data_pipeline(
            configs, model_params.backbone, device=device, seed=training_params.seed
        )
    # Ensure pos_ratios is populated
    if not training_params.pos_ratios:
        training_params.pos_ratios = data.pos_ratios

    # 2. Build fresh trial components
    cache_to_layer = None
    if use_cached:
        train_ds = data.datasets[0]
        manifest = getattr(train_ds, "_manifest", None)
        if manifest is not None and "to_layer" in manifest:
            cache_to_layer = int(manifest["to_layer"])
        else:
            cache_to_layer = configs.dataset_params.cache.cache_to_layer
    effective_start_unfreezed = resolve_start_unfreezed(
        cache_to_layer=cache_to_layer,
        progressive_unfreeze=training_params.unfreeze,
        starting_block=training_params.starting_block,
    )
    training_params = replace(training_params, starting_block=effective_start_unfreezed)

    model = build_pipeline_model(
        device,
        model_params,
        cache_to_layer=cache_to_layer,
        progressive_unfreeze=training_params.unfreeze,
        starting_block=training_params.starting_block,
    )
    optimizer = build_pipeline_optimizer(
        model, optim_params, backbone_decay=training_params.backbone_decay
    )
    scheduler = build_scheduler(optimizer, scheduler_params)

    if mlflow.active_run():
        mlflow.log_params(model_params.to_dict())
        mlflow.log_dict(model_params.to_dict(), "model_params.json")

        mlflow.log_params(training_params.to_dict())
        mlflow.log_dict(training_params.to_dict(), "training_params.json")

        mlflow.log_params(optim_params.to_dict())
        mlflow.log_dict(optim_params.to_dict(), "optim_params.json")

        backbone_groups = [
            g
            for g in optimizer.param_groups
            if g.get("name", "").startswith("backbone")
        ]
        backbone_lr_params = {
            "unfrozen_backbone_blocks": [g["name"] for g in backbone_groups],
            **{
                f"{g['name']}_group_lr": g.get("initial_lr", g["lr"])
                for g in backbone_groups
            },
        }
        mlflow.log_params(backbone_lr_params)

        mlflow.log_params(scheduler_params.to_dict())
        mlflow.log_dict(scheduler_params.to_dict(), "scheduler_params.json")

        log_experiment_metadata(
            model=model,
            train_dataset=data.datasets[0],
            val_dataset=data.datasets[1],
        )

    checkpoint = workflow.execute(
        device=device,
        model=model,
        train_loader=data.train_loader,
        val_loader=data.val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=data.criterion,
        checkpoint_path=configs.paths_params.checkpoint_path,
        training_params=training_params,
        trial=trial,
        use_cached=use_cached,
    )
    return checkpoint, model, data
