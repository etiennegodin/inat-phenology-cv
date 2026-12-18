from __future__ import annotations

from typing import TYPE_CHECKING

from .config import Config, EvalParams, TrainingParams
from .data import log_model_evaluation
from .train import build_eval_data_pipeline, evaluate

if TYPE_CHECKING:
    from torch import device


# _prepare_build_dataset


def execute(
    configs: Config,
    model,
    training_params: TrainingParams,
    eval_params: EvalParams,
    device: device,
):

    data = build_eval_data_pipeline(
        configs,
        eval_params.split,
        val_transforms=model.backbone.get_transforms()[1],
        device=device,
        seed=training_params.seed,
    )

    eval_metrics, _, _ = evaluate(
        model=model,
        dataloader=data.loader,
        criterion=data.criterion,
        device=device,
        epoch=0,
        pos_ratios=data.pos_ratios,
        use_cached=False,
    )
    from pprint import pprint

    pprint(eval_metrics)

    if not eval_params.no_db:
        eval_db_path = eval_params.eval_db_path or configs.paths_params.eval_db_path
        eval_id = log_model_evaluation(
            eval_db_path=eval_db_path,
            model_name=eval_params.model_name,
            model_version=eval_params.model_version,
            run_id=eval_params.run_id,
            split=eval_params.split,
            dataset_path=f"{configs.paths_params.data_root}/{eval_params.split}.parquet",
            dataset_table=eval_params.split,
            seed=training_params.seed,
            is_test_mode=configs.test,
            metrics=eval_metrics,
        )
        print(
            f"\n[DB] Model evaluation results committed to "
            f"'{eval_db_path}' (eval_id: {eval_id})"
        )
