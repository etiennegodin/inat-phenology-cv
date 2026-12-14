from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from ..config import Config
from ..core.backbone import BACKBONE_REGISTRY
from ..utils import get_pos_ratios, get_pos_weights
from .dataloader import build_pipeline_dataloaders, collate_fn, collate_fn_cached
from .dataset import build_cached_datasets, build_datasets

if TYPE_CHECKING:
    from ..config.params import OptimizerParams, SchedulerParams

logger = logging.getLogger(__name__)


@dataclass
class DataPipeline:
    datasets: tuple
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    criterion: nn.Module
    pos_ratios: list[float]


def build_data_pipeline(
    configs: Config, backbone_name: str, device, seed: int = 42
) -> DataPipeline:
    """Builds datasets, dataloaders, criterion, and pos_ratios once."""
    # Transforms come directly from the backbone
    # registry without needing the full model
    transforms = BACKBONE_REGISTRY[backbone_name]().get_transforms()
    datasets = build_datasets(configs, transforms, seed=seed)

    pos_weights = get_pos_weights(datasets[0], configs.dataset_params, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction="none")
    pos_ratios = get_pos_ratios(datasets[1])

    train_loader, val_loader, test_loader = build_pipeline_dataloaders(
        datasets, configs.dataloaders_params, seed=seed, collate=collate_fn
    )

    return DataPipeline(
        datasets=datasets,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        pos_ratios=pos_ratios,
    )


def build_cached_data_pipeline(
    configs: Config,
    cache_dir: Path,
    device,
    seed: int = 42,
) -> DataPipeline:
    """Builds datasets, dataloaders, criterion, and pos_ratios from
    pre-computed backbone embeddings."""
    datasets = build_cached_datasets(configs, cache_dir, seed=seed)

    pos_weights = get_pos_weights(datasets[0], configs.dataset_params, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights, reduction="none")
    pos_ratios = get_pos_ratios(datasets[1])

    train_loader, val_loader, test_loader = build_pipeline_dataloaders(
        datasets,
        replace(
            configs.dataloaders_params,
            num_workers=0,
            persistent_workers=False,
        ),
        seed=seed,
        collate=collate_fn_cached,
    )

    return DataPipeline(
        datasets=datasets,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        pos_ratios=pos_ratios,
    )


def build_scheduler(optimizer: optim.Optimizer, params: SchedulerParams, eta_min=1e-7):
    warmup = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=params.warmup_epochs,
    )
    decay = CosineAnnealingLR(
        optimizer,
        T_max=params.total_epoch - params.warmup_epochs,
        eta_min=eta_min,
    )
    return SequentialLR(
        optimizer,
        schedulers=[warmup, decay],
        milestones=[params.warmup_epochs],
    )


def build_pipeline_optimizer(
    model: nn.Module, params: OptimizerParams, backbone_decay: float = 0.9
) -> optim.Optimizer:

    if hasattr(model, "get_attention_params"):
        attention_params = model.get_attention_params()
    else:
        attention_params = itertools.chain.from_iterable(
            branch.attention.parameters() for branch in model.branches
        )

    if hasattr(model, "get_head_params"):
        head_params = model.get_head_params()
    else:
        head_params = itertools.chain.from_iterable(
            branch.head.parameters() for branch in model.branches
        )

    backbone_groups = []
    seen_param_ids: set[int] = set()
    trainable_blocks = (
        model.backbone.get_trainable_blocks()
        if hasattr(model.backbone, "get_trainable_blocks")
        else []
    )
    depth = 0
    for block_idx in range(len(trainable_blocks) - 1, -1, -1):
        block_params = [
            p for p in trainable_blocks[block_idx].parameters() if p.requires_grad
        ]
        if not block_params:
            continue
        seen_param_ids.update(id(p) for p in block_params)
        group_name = "backbone" if depth == 0 else f"backbone_block_{block_idx}"
        backbone_groups.append(
            {
                "name": group_name,
                "params": block_params,
                "lr": params.backbone_lr * (backbone_decay**depth),
            }
        )
        depth += 1

    remaining_backbone_params = [
        p
        for p in model.backbone.encoder.parameters()
        if p.requires_grad and id(p) not in seen_param_ids
    ]
    if remaining_backbone_params:
        if backbone_groups:
            backbone_groups[0]["params"].extend(remaining_backbone_params)
        else:
            backbone_groups.append(
                {
                    "name": "backbone",
                    "params": remaining_backbone_params,
                    "lr": params.backbone_lr,
                }
            )

    # to_do if branches should converge at different rates
    # build 3 separate attention param groups (branch.attention.parameters() per branch
    # each with its own named LR) instead of pooling.
    return optim.Adam(
        [
            *backbone_groups,
            {
                "name": "attention",
                "params": attention_params,
                "lr": params.attention_lr,
            },
            {
                "name": "classifier_head",
                "params": head_params,
                "lr": params.head_lr,
            },
        ]
    )
