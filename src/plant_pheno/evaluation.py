from __future__ import annotations

import uuid
from pathlib import Path
from pprint import pprint
from typing import TYPE_CHECKING

from .config import CLASS_ORDER, Config, EvalParams, TrainingParams
from .data import log_model_evaluation, save_eval_predictions
from .inference.calibration import CalibrationParams
from .train import build_eval_data_pipeline, run_eval_forward
from .train.metrics import compute_metrics

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import device


def _build_predictions_filename(eval_params: EvalParams, eval_id: str) -> str:
    model_tag = eval_params.model_name or "model"
    if eval_params.model_version is not None:
        model_tag = f"{model_tag}_v{eval_params.model_version}"
    run_tag = eval_params.run_id[:8] if eval_params.run_id else "norun"
    return f"{model_tag}_{run_tag}_{eval_params.split}_{eval_id[:8]}.parquet"


def score_and_log(
    obs_ids,
    labels,
    probs,
    logits,
    pos_ratios,
    val_loss: float,
    num_photos,
    eval_params: EvalParams,
    eval_db_path: str | Path,
    dataset_path: str | Path,
    idx_col: str = "gbifID",
    seed: int = 42,
    is_test_mode: bool = False,
    fixed_thresholds: Mapping[str, float] | Sequence[float] | None = None,
    calibration: CalibrationParams | None = None,
):
    resolved_calibration = calibration
    if resolved_calibration is None and eval_params.calibration_path is not None:
        resolved_calibration = CalibrationParams.from_json(eval_params.calibration_path)

    eval_probs = probs
    resolved_fixed = fixed_thresholds
    if resolved_calibration is not None:
        eval_probs, _ = resolved_calibration.apply(logits)
        if resolved_fixed is None:
            resolved_fixed = {
                cls_name: float(resolved_calibration.thresholds[idx])
                for idx, cls_name in enumerate(CLASS_ORDER)
            }

    eval_metrics = compute_metrics(
        all_preds_raw=eval_probs,
        all_labels=labels,
        pos_ratios=pos_ratios,
        val_loss=val_loss,
        prefix="val",
        fixed_thresholds=resolved_fixed,
    )
    pprint(eval_metrics)

    eval_id = str(uuid.uuid4())
    eval_db_path = Path(eval_params.eval_db_path or eval_db_path)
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
            obs_ids=obs_ids,
            num_photos=num_photos,
            labels=labels,
            logits=logits,
            probs=probs,
            idx_col=idx_col,
        )
        print(f"\n[Eval] Saved per-observation predictions to '{preds_path}'")

    if not eval_params.no_db:
        log_model_evaluation(
            eval_db_path=eval_db_path,
            model_name=eval_params.model_name,
            model_version=eval_params.model_version,
            run_id=eval_params.run_id,
            split=eval_params.split,
            dataset_path=dataset_path,
            dataset_table=eval_params.split,
            seed=seed,
            is_test_mode=is_test_mode,
            metrics=eval_metrics,
            eval_id=eval_id,
            predictions_path=stored_preds_path,
        )
        print(
            f"\n[DB] Model evaluation results committed to "
            f"'{eval_db_path}' (eval_id: {eval_id})"
        )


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

    score_and_log(
        obs_ids=fwd.obs_ids,
        labels=fwd.labels,
        probs=fwd.probs,
        logits=fwd.logits,
        pos_ratios=data.pos_ratios,
        val_loss=fwd.val_loss,
        num_photos=fwd.num_photos,
        eval_params=eval_params,
        eval_db_path=configs.paths_params.eval_db_path,
        dataset_path=f"{configs.paths_params.data_root}/{eval_params.split}.parquet",
        seed=training_params.seed,
    )
