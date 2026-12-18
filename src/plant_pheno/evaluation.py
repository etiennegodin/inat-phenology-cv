from __future__ import annotations

import uuid
from pathlib import Path
from pprint import pprint
from typing import TYPE_CHECKING

from .config import Config, EvalParams, TrainingParams
from .data import log_model_evaluation, save_eval_predictions
from .train import build_eval_data_pipeline, run_eval_forward
from .train.metrics import compute_metrics

if TYPE_CHECKING:
    from torch import device


def _build_predictions_filename(eval_params: EvalParams, eval_id: str) -> str:
    model_tag = eval_params.model_name or "model"
    if eval_params.model_version is not None:
        model_tag = f"{model_tag}_v{eval_params.model_version}"
    run_tag = eval_params.run_id[:8] if eval_params.run_id else "norun"
    return f"{model_tag}_{run_tag}_{eval_params.split}_{eval_id[:8]}.parquet"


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

    fwd = run_eval_forward(
        model=model,
        dataloader=data.loader,
        criterion=data.criterion,
        device=device,
        epoch=0,
        use_cached=False,
    )

    eval_metrics = compute_metrics(
        all_preds_raw=fwd.probs,
        all_labels=fwd.labels,
        pos_ratios=data.pos_ratios,
        val_loss=fwd.val_loss,
        prefix="val",
    )
    pprint(eval_metrics)

    eval_id = str(uuid.uuid4())
    eval_db_path = Path(eval_params.eval_db_path or configs.paths_params.eval_db_path)
    stored_preds_path: str | None = None

    should_save_preds = eval_params.save_predictions and (
        not eval_params.no_db or eval_params.predictions_dir is not None
    )
    if should_save_preds:
        filename = _build_predictions_filename(eval_params, eval_id)
        if eval_params.predictions_dir is not None:
            preds_dir = Path(eval_params.predictions_dir)
            preds_path = preds_dir / filename
            stored_preds_path = str(preds_path)
        else:
            preds_dir = eval_db_path.parent / "eval_predictions"
            preds_path = preds_dir / filename
            stored_preds_path = f"eval_predictions/{filename}"

        save_eval_predictions(
            output_path=preds_path,
            eval_id=eval_id,
            obs_ids=fwd.obs_ids,
            num_photos=fwd.num_photos,
            labels=fwd.labels,
            logits=fwd.logits,
            probs=fwd.probs,
            idx_col=configs.dataset_params.idx_col,
        )
        print(f"\n[Eval] Saved per-observation predictions to '{preds_path}'")

    if not eval_params.no_db:
        log_model_evaluation(
            eval_db_path=eval_db_path,
            model_name=eval_params.model_name,
            model_version=eval_params.model_version,
            run_id=eval_params.run_id,
            split=eval_params.split,
            dataset_path=(
                f"{configs.paths_params.data_root}/{eval_params.split}.parquet"
            ),
            dataset_table=eval_params.split,
            seed=training_params.seed,
            is_test_mode=configs.test,
            metrics=eval_metrics,
            eval_id=eval_id,
            predictions_path=stored_preds_path,
        )
        print(
            f"\n[DB] Model evaluation results committed to "
            f"'{eval_db_path}' (eval_id: {eval_id})"
        )
