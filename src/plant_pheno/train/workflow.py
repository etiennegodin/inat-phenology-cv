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
    compute_batch_attention_entropy,
    compute_metrics,
    log_attention_entropy_records,
    log_best_artifacts,
    log_epoch_metrics,
)
from .output import EvalForwardOutput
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


def _unpack_and_transfer(
    images: tuple[torch.Tensor, list[int]] | list[torch.Tensor],
    device: device,
) -> tuple[torch.Tensor, list[int]]:
    """Transfer a packed or list batch to ``device`` in a single non-blocking copy."""
    non_blocking = device.type == "cuda"
    if (
        isinstance(images, tuple)
        and len(images) == 2
        and isinstance(images[0], torch.Tensor)
    ):
        stacked, image_counts = images
        return stacked.to(device, non_blocking=non_blocking), image_counts

    image_counts = [img.size(0) for img in images]
    stacked = torch.cat(images, dim=0)
    return stacked.to(device, non_blocking=non_blocking), image_counts


def _append_entropy_buffers(
    buffers: dict[str, dict[str, list[np.ndarray]]],
    batch_entropy: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Append per-batch CPU numpy entropy arrays into epoch accumulators."""
    for class_name, (counts_arr, entropy_arr) in batch_entropy.items():
        buffers[class_name]["img_count"].append(counts_arr)
        buffers[class_name]["entropy"].append(entropy_arr)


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
    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    classes_loss_t = torch.zeros(len(CLASS_ORDER), device=device, dtype=torch.float32)
    model.train()

    img_per_batch = []
    obs_per_batch = []
    entropy_buffers: dict[str, dict[str, list[np.ndarray]]] = {
        c: {"img_count": [], "entropy": []} for c in CLASS_ORDER
    }
    logger.debug("")
    logger.debug(f"{'-' * 20} EPOCH {epoch} {'-' * 20} \n")

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d} [Train]",
        leave=False,
        dynamic_ncols=True,
    )

    non_blocking = device.type == "cuda"
    t0 = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)

    n_batches = len(dataloader)
    forward_fn = model.forward_from_embeddings if use_cached else model

    for step, (images, labels, obs_ids) in enumerate(pbar):
        t1 = time.perf_counter()
        data_time += t1 - t0

        inputs, image_counts = _unpack_and_transfer(images, device)
        labels: Tensor = labels.to(device, non_blocking=non_blocking)

        total_img = sum(image_counts)
        obs_per_batch.append(len(image_counts))
        img_per_batch.append(total_img)

        # True if this micro-batch completes an accumulation window,
        # or if it's the final (possibly partial) batch of the epoch.
        is_step_boundary = ((step + 1) % accumulation_steps == 0) or (
            step + 1 == n_batches
        )

        if device.type == "cuda":
            with autocast_mode.autocast(device_type=device.type, dtype=dtype):
                predictions, class_weights = forward_fn(
                    inputs,
                    image_counts=image_counts,
                    return_packed_weights=True,
                )
                raw_loss = criterion(predictions, labels)
                class_loss = torch.mean(raw_loss, dim=0)
                loss = torch.mean(class_loss, dim=0)
                scaled_loss = loss / accumulation_steps

            # Exit autocast before backward & optimizer step (PyTorch AMP best practice)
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
        else:
            predictions, class_weights = forward_fn(
                inputs,
                image_counts=image_counts,
                return_packed_weights=True,
            )
            raw_loss = criterion(predictions, labels)
            class_loss = torch.mean(raw_loss, dim=0)
            loss = torch.mean(class_loss, dim=0)
            scaled_loss = loss / accumulation_steps
            scaled_loss.backward()
            if is_step_boundary:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        # Accumulate losses on-device to avoid per-step CPU-GPU syncs
        total_loss_t += loss.detach().float()
        classes_loss_t += class_loss.detach().float()

        # Compute attention entropy on-device per batch (no GPU tensor retention)
        batch_entropy = compute_batch_attention_entropy(class_weights, image_counts)
        _append_entropy_buffers(entropy_buffers, batch_entropy)

        t0 = time.perf_counter()
        compute_time += t0 - t1

        if log_step_interval > 0 and step % log_step_interval == 0:
            current_loss = float(loss.detach().item())
            avg_loss = float((total_loss_t / (step + 1)).item())
            pbar.set_postfix(
                {
                    "loss": f"{current_loss:.4f}",
                    "avg_loss": f"{avg_loss:.4f}",
                    "imgs/batch": total_img,
                }
            )
            if mlflow.active_run():
                global_step = epoch * n_batches + step
                mlflow.log_metric("train/batch_loss", current_loss, step=global_step)

    if device.type == "cuda":
        t_sync = time.perf_counter()
        torch.cuda.synchronize()
        compute_time += time.perf_counter() - t_sync

    train_loss = float((total_loss_t / n_batches).item())
    classes_loss_vals = (classes_loss_t / n_batches).cpu().tolist()
    if mlflow.active_run():
        train_metrics = {"train/loss": train_loss}
        for c, val in zip(CLASS_ORDER, classes_loss_vals):
            train_metrics[f"train/{c}_loss"] = float(val)
        mlflow.log_metrics(train_metrics, step=epoch)

    logger.debug(
        f"Epoch {epoch} Train: Loss={train_loss:.6f} | "
        f"Total Imgs={np.sum(img_per_batch)} | Total Obs={n_batches}"
    )

    # Attention
    log_attention_entropy_records(epoch, entropy_buffers, prefix="train")

    return train_loss, StepProfiling(data_time, compute_time)


def run_eval_forward(
    model: PhenologyModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: device,
    epoch: int,
    use_cached: bool = False,
) -> EvalForwardOutput:

    entropy_buffers: dict[str, dict[str, list[np.ndarray]]] = {
        c: {"img_count": [], "entropy": []} for c in CLASS_ORDER
    }
    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    classes_loss_t = torch.zeros(len(CLASS_ORDER), device=device, dtype=torch.float32)

    all_labels = []
    all_preds_raw = []
    all_obs_ids = []
    num_photos = []
    data_time = 0.0
    compute_time = 0.0

    non_blocking = device.type == "cuda"
    n_batches = len(dataloader)
    forward_fn = model.forward_from_embeddings if use_cached else model
    t0 = time.perf_counter()

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d} [Val]  ",
        leave=False,
        dynamic_ncols=True,
    )

    model.eval()

    with torch.no_grad():
        for step, (images, labels, obs_ids) in enumerate(pbar):
            t1 = time.perf_counter()
            data_time += t1 - t0

            all_obs_ids.extend(obs_ids)
            inputs, image_counts = _unpack_and_transfer(images, device)
            num_photos.extend(image_counts)

            labels_dev: Tensor = labels.to(device, non_blocking=non_blocking)

            if device.type == "cuda":
                with autocast_mode.autocast(device_type=device.type, dtype=dtype):
                    predictions, class_weights = forward_fn(
                        inputs,
                        image_counts=image_counts,
                        return_packed_weights=True,
                    )
                    raw_loss = criterion(predictions, labels_dev)
                    class_loss = torch.mean(raw_loss, dim=0)
                    loss = torch.mean(class_loss, dim=0)
            else:
                predictions, class_weights = forward_fn(
                    inputs,
                    image_counts=image_counts,
                    return_packed_weights=True,
                )
                raw_loss = criterion(predictions, labels_dev)
                class_loss = torch.mean(raw_loss, dim=0)
                loss = torch.mean(class_loss, dim=0)

            total_loss_t += loss.detach().float()
            classes_loss_t += class_loss.detach().float()

            preds_raw = torch.sigmoid(predictions)
            all_labels.append(labels.float())
            all_preds_raw.append(preds_raw.detach().float().cpu())

            batch_entropy = compute_batch_attention_entropy(class_weights, image_counts)
            _append_entropy_buffers(entropy_buffers, batch_entropy)

            t0 = time.perf_counter()
            compute_time += t0 - t1

    val_loss = float((total_loss_t / n_batches).item())
    classes_loss_vals = (classes_loss_t / n_batches).cpu().tolist()

    all_labels_np = torch.cat(all_labels).numpy()
    all_preds_raw = torch.cat(all_preds_raw)
    all_preds_raw_np = all_preds_raw.numpy()
    probs = torch.sigmoid(all_preds_raw).numpy()

    return EvalForwardOutput(
        obs_ids=all_obs_ids,
        num_photos=np.ndarray(num_photos),
        labels=all_labels_np,
        logits=all_preds_raw_np,
        probs=probs,
        val_loss=val_loss,
        classes_loss_vals=classes_loss_vals,
        entropy_buffers=entropy_buffers,
        step_profiling=StepProfiling(data_time=data_time, compute_time=compute_time),
    )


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

    eval_output = run_eval_forward(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        epoch=epoch,
    )

    if device.type == "cuda":
        t_sync = time.perf_counter()
        torch.cuda.synchronize()
        eval_output.step_profiling.compute_time += time.perf_counter() - t_sync

    if mlflow.active_run():
        val_metrics = {"val/loss": eval_output.val_loss}
        for c, val in zip(CLASS_ORDER, eval_output.classes_loss_vals):
            val_metrics[f"val/{c}_loss"] = float(val)
        mlflow.log_metrics(val_metrics, step=epoch)

    t1 = time.perf_counter()

    eval_metrics = compute_metrics(
        all_preds_raw=eval_output.logits,
        all_labels=eval_output.labels,
        pos_ratios=pos_ratios,
        val_loss=eval_output.val_loss,
        prefix="val",
    )
    compute_metrics_time = time.perf_counter() - t1
    t2 = time.perf_counter()

    log_epoch_metrics(
        metrics=eval_metrics,
        all_preds_raw=eval_output.logits,
        all_labels=eval_output.labels,
        epoch=epoch,
    )
    log_metrics_time = time.perf_counter() - t2
    t2 = time.perf_counter()

    log_attention_entropy_records(epoch, eval_output.entropy_buffers, prefix="val")
    log_attention_metrics_time = time.perf_counter() - t2

    metrics_time = MetricsProfiling(
        compute_metrics_time=compute_metrics_time,
        log_metrics_time=log_metrics_time,
        log_attention_metrics_time=log_attention_metrics_time,
    )

    return eval_metrics, eval_output.step_profiling, metrics_time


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
            lr_metrics = {}
            for group, lr in zip(optimizer.param_groups, current_lr):
                name = group.get("name")
                if name:
                    metric_name = (
                        "lr/head" if name == "classifier_head" else f"lr/{name}"
                    )
                    lr_metrics[metric_name] = float(lr)
            if lr_metrics:
                mlflow.log_metrics(lr_metrics, step=epoch)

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
