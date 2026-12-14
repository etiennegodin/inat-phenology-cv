from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import mlflow
import numpy as np
import optuna
import torch
from torch.amp import autocast_mode, grad_scaler
from tqdm import tqdm

from ..config import CLASS_ORDER
from ..infra import save_log
from .checkpoint import Checkpoint, CheckpointSaver
from .flow_control import ClassesObjectiveState, TrainingState, create_stage_states
from .metrics import (
    EpochMetrics,
    compute_metrics,
    log_attention_metrics,
    log_best_artifacts,
    log_epoch_metrics,
)
from .profiling import EpochProfiling, MetricsProfiling, StepProfiling

if TYPE_CHECKING:
    from torch import Tensor, device, nn
    from torch.optim import Optimizer
    from torch.utils.data import DataLoader

    from ..config import TrainingParams
    from ..core import PhenologyModel


logger = logging.getLogger(__name__)

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = None
if dtype == torch.float16:
    scaler = grad_scaler.GradScaler()


def train_one_epoch(
    epoch: int,
    model: PhenologyModel,
    dataloader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: device,
    accumulation_steps: int,
    log_step_interval: int = 10,
    use_cached: bool = False,
) -> tuple[float, StepProfiling]:
    """Train the model for one epoch with progress tracking and step logging."""
    data_time = 0.0
    compute_time = 0.0
    total_loss = 0.0
    classes_loss = {la: 0.0 for la in CLASS_ORDER}
    model.train()

    img_per_batch = []
    obs_per_batch = []
    all_obs_weights = {}
    for c in CLASS_ORDER:
        all_obs_weights[c] = []
    logger.debug("")
    logger.debug(f"{'-' * 20} EPOCH {epoch} {'-' * 20} \n")

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d} [Train]",
        leave=False,
        dynamic_ncols=True,
    )

    t0 = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)

    n_batches = len(dataloader)

    for step, (images, labels, obs_ids) in enumerate(pbar):
        indices = [img.size(0) for img in images]
        total_img = sum(indices)
        obs_count = len(indices)

        obs_per_batch.append(obs_count)
        img_per_batch.append(total_img)

        t1 = time.perf_counter()
        data_time += t1 - t0

        labels: Tensor
        inputs = [t.to(device) for t in images]
        labels = labels.to(device)

        # True if this micro-batch completes an accumulation window,
        # or if it's the final (possibly partial) batch of the epoch.
        is_step_boundary = ((step + 1) % accumulation_steps == 0) or (
            step + 1 == n_batches
        )

        forward_fn = model.forward_from_embeddings if use_cached else model
        if device.type == "cuda":
            with autocast_mode.autocast(device_type=device.type, dtype=dtype):
                predictions, class_weights = forward_fn(inputs)
                raw_loss = criterion(predictions, labels)
                class_loss = torch.mean(raw_loss, dim=0)
                for i, c in enumerate(CLASS_ORDER):
                    classes_loss[c] += class_loss[i].item()  # unscaled, for logging
                loss = torch.mean(class_loss, dim=0)

                scaled_loss = loss / accumulation_steps  # normalize BEFORE backward

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                    if is_step_boundary:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    scaled_loss.backward()
                    if is_step_boundary:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        else:
            predictions, class_weights = forward_fn(inputs)
            raw_loss = criterion(predictions, labels)
            class_loss = torch.mean(raw_loss, dim=0)
            for i, c in enumerate(CLASS_ORDER):
                classes_loss[c] += class_loss[i].item()
            loss = torch.mean(class_loss, dim=0)

            scaled_loss = loss / accumulation_steps
            scaled_loss.backward()
            if is_step_boundary:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        compute_time += t0 - t1

        current_loss = loss.item()
        total_loss += current_loss

        for class_name, batch_weights in class_weights.items():
            all_obs_weights[class_name].extend(batch_weights)

        pbar.set_postfix(
            {
                "loss": f"{current_loss:.4f}",
                "avg_loss": f"{total_loss / (step + 1):.4f}",
                "imgs/batch": total_img,
            }
        )

        if (
            mlflow.active_run()
            and log_step_interval > 0
            and step % log_step_interval == 0
        ):
            global_step = epoch * len(dataloader) + step
            mlflow.log_metric("train/batch_loss", current_loss, step=global_step)

    train_loss = total_loss / len(dataloader)
    if mlflow.active_run():
        mlflow.log_metric("train/loss", train_loss, step=epoch)
        for k, v in classes_loss.items():
            c_loss = v / len(dataloader)
            mlflow.log_metric(f"train/{k}_loss", c_loss, step=epoch)

    logger.debug(
        f"Epoch {epoch} Train: Loss={train_loss:.6f} | "
        f"Total Imgs={np.sum(img_per_batch)} | Total Obs={len(dataloader)}"
    )

    # Attention
    log_attention_metrics(epoch, all_obs_weights, prefix="train")

    return train_loss, StepProfiling(data_time, compute_time)


def evaluate(
    model: PhenologyModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: device,
    epoch: int,
    pos_ratios: list[float],
    use_cached: bool = False,
) -> tuple[EpochMetrics, StepProfiling, MetricsProfiling]:
    """Evaluate the model on validation set with rich multi-label metrics."""
    data_time = 0.0
    compute_time = 0.0

    total_loss = 0.0
    classes_loss = {la: 0.0 for la in CLASS_ORDER}

    all_preds_bin = []
    all_labels = []
    all_preds_raw = []
    all_obs_ids = []
    observations_attention_weights: dict[str, list[torch.Tensor]] = {}
    for c in CLASS_ORDER:
        observations_attention_weights[c] = []

    model.eval()

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d} [Val]  ",
        leave=False,
        dynamic_ncols=True,
    )

    forward_fn = model.forward_from_embeddings if use_cached else model
    t0 = time.perf_counter()
    with torch.no_grad():
        for step, (images, labels, obs_ids) in enumerate(pbar):
            all_obs_ids.extend(obs_ids)
            labels: Tensor
            inputs = [t.to(device) for t in images]
            labels = labels.to(device)

            t1 = time.perf_counter()
            data_time += t1 - t0

            if device.type == "cuda":
                with autocast_mode.autocast(device_type=device.type, dtype=dtype):
                    predictions, class_weights = forward_fn(inputs)
                    torch.cuda.synchronize()
            else:
                predictions, class_weights = forward_fn(inputs)

            raw_loss = criterion(predictions, labels)
            class_loss = torch.mean(raw_loss, dim=0)
            for i, c in enumerate(CLASS_ORDER):
                classes_loss[c] += class_loss[i].item()
            loss = torch.mean(class_loss, dim=0)
            total_loss += loss.item()

            preds_raw = torch.sigmoid(predictions)
            preds_bin = (preds_raw >= 0.5).float()

            all_preds_bin.append(preds_bin.detach().float().cpu())
            all_labels.append(labels.detach().float().cpu())
            all_preds_raw.append(preds_raw.detach().float().cpu())
            for class_name, batch_weights in class_weights.items():
                observations_attention_weights[class_name].extend(batch_weights)
            t0 = time.perf_counter()
            compute_time += t0 - t1
            pbar.set_postfix({"val_loss": f"{total_loss / (step + 1):.4f}"})

    all_labels_np = torch.cat(all_labels).numpy()
    all_preds_raw_np = torch.cat(all_preds_raw).numpy()

    val_loss = total_loss / len(dataloader)

    if mlflow.active_run():
        mlflow.log_metric("val/loss", val_loss, step=epoch)
        for k, v in classes_loss.items():
            c_loss = v / len(dataloader)
            mlflow.log_metric(f"val/{k}_loss", c_loss, step=epoch)

    t1 = time.perf_counter()

    eval_metrics = compute_metrics(
        all_preds_raw=all_preds_raw_np,
        all_labels=all_labels_np,
        pos_ratios=pos_ratios,
        val_loss=val_loss,
        prefix="val",
    )
    compute_metrics_time = time.perf_counter() - t1
    t2 = time.perf_counter()

    log_epoch_metrics(
        metrics=eval_metrics,
        all_preds_raw=all_preds_raw_np,
        all_labels=all_labels_np,
        epoch=epoch,
    )
    log_metrics_time = time.perf_counter() - t2
    t2 = time.perf_counter()

    log_attention_metrics(epoch, observations_attention_weights, prefix="val")
    log_attention_metrics_time = time.perf_counter() - t2

    metrics_time = MetricsProfiling(
        compute_metrics_time=compute_metrics_time,
        log_metrics_time=log_metrics_time,
        log_attention_metrics_time=log_attention_metrics_time,
    )

    return eval_metrics, StepProfiling(data_time, compute_time), metrics_time


def execute(
    device: device,
    model: PhenologyModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    scheduler,
    criterion: nn.Module,
    checkpoint_path: str,
    training_params: TrainingParams,
    trial: optuna.trial.Trial | None = None,
    use_cached: bool = False,
) -> Checkpoint:
    """Execute training pipeline over requested epochs with full logging."""
    best_eval_metrics = {}
    saver = CheckpointSaver()

    training_state = TrainingState(
        classes_states=ClassesObjectiveState(class_count=len(CLASS_ORDER)),
        training_params=training_params,
    )

    if training_params.unfreeze:
        total_blocks = len(model.backbone.get_trainable_blocks())
        first_unfreezable_block = (
            model.cache_prefix_blocks
            if use_cached and model.cache_prefix_blocks is not None
            else 0
        )
        stage_block_count = max(
            0,
            total_blocks - training_params.starting_block - first_unfreezable_block,
        )
        if stage_block_count == 0:
            raise ValueError(
                "Progressive unfreezing has no remaining backbone blocks to add. "
                "Reduce train.progressive_unfreezing.starting_block or"
                " disable progressive unfreezing."
            )
        training_state.stages_states = create_stage_states(
            training_params=training_params,
            trainable_block_count=stage_block_count,
            first_block=first_unfreezable_block,
        )

    log_step_interval = getattr(training_params, "log_step_interval", 10)

    logger.info(
        f"Starting training run: total epochs={training_params.epochs}, "
        f"patience={training_params.stopping_patience}, device={device.type}"
    )

    for epoch in range(training_params.epochs):
        train_loss, train_profile = train_one_epoch(
            epoch,
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            log_step_interval=log_step_interval,
            accumulation_steps=training_params.accumulation_steps,
            use_cached=use_cached,
        )

        t0 = time.perf_counter()
        scheduler.step()
        current_lr = scheduler.get_last_lr()

        epoch_scheduler_time = time.perf_counter() - t0

        if mlflow.active_run():
            for group, lr in zip(optimizer.param_groups, current_lr):
                name = group.get("name")
                if name:
                    metric_name = (
                        "lr/head" if name == "classifier_head" else f"lr/{name}"
                    )
                    mlflow.log_metric(metric_name, float(lr), step=epoch)

        eval_metrics, eval_profile, metrics_profile = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            pos_ratios=training_params.pos_ratios,
            use_cached=use_cached,
        )

        logger.debug(f"Eval metrics: {eval_metrics.pr_norm_excess_per_class()}")

        training_state.patience_counter(
            classes_metric=eval_metrics.pr_norm_excess_per_class(),
            pr_auc_macro=eval_metrics.pr_auc_macro,
        )

        checkpoint_time = None

        if training_state.checkpoint_condition():
            t1 = time.perf_counter()

            # If any class improved, checkpoint
            logger.info(f"Saving checkpoint for epoch {epoch} to {checkpoint_path}")
            best_eval_metrics = eval_metrics
            checkpoint = Checkpoint(
                model=model, optimizer=optimizer, eval_metrics=best_eval_metrics
            )

            saver.save(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                epoch=epoch,
                to_mlflow=False,
                save_optimizer=False,
                async_transfer=True,
            )
            checkpoint_time = time.perf_counter() - t1

        if training_state.stop_condition():
            if training_state.pr_auc_macro_decreased:
                logger.info(
                    f"pr_auc_macro decreased from previous epoch "
                    f"({training_state.prev_pr_auc_macro:.5f} -> "
                    f"{eval_metrics.pr_auc_macro:.5f})."
                )
            else:
                logger.info(
                    f"Pr_excess did not improve. "
                    f"Patience: {training_state.classes_states} / "
                    f"{training_params.stopping_patience}"
                )
            logger.info("Early stopping threshold reached. Terminating training.")
            break

        if training_params.unfreeze:
            last_lr = scheduler.get_last_lr()[0]
            training_state.unfreeze(
                epoch=epoch, model=model, optimizer=optimizer, last_lr=last_lr
            )

        save_log()

        # Optuna Trial
        if trial is not None:
            trial.report(eval_metrics.pr_norm_excess_macro, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Trial pruned at epoch {epoch}")

        epoch_profile = EpochProfiling(
            train=train_profile,
            epoch_scheduler_time=epoch_scheduler_time,
            eval=eval_profile,
            metrics=metrics_profile,
            checkpoint=checkpoint_time,
        )

        epoch_profile.log_to_mlflow(epoch=epoch)

        logger.info(
            f"Epoch {epoch:02d}/{training_params.epochs:02d} "
            f"[{epoch_profile.epoch_duration:.1f}s] - "
            f"pr_norm_excess_macro: {eval_metrics.pr_norm_excess_macro:.5f} | "
            f"ROC-AUC: {eval_metrics.roc_auc_macro:.3f} | "
            f"PR-AUC: {eval_metrics.pr_auc_macro:.3f} "
            f"| Best-F1: {eval_metrics.f1_macro_best:.3f}"
        )

        logger.debug(
            f"Timings -> Train Data: {epoch_profile.train.data_time:.1f}s, "
            f"Compute: {epoch_profile.train.compute_time:.1f}s | "
            f"Eval Data: {epoch_profile.eval.data_time:.1f}s, "
            f"Compute: {epoch_profile.eval.compute_time:.1f}s"
            f"Metrics: {epoch_profile.metrics.total():.1f}s"
        )

    save_log()
    saver.wait()
    checkpoint = Checkpoint.from_file(checkpoint_path, model=model)
    log_best_artifacts(checkpoint.eval_metrics)
    return checkpoint
