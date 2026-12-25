from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
from torch.utils.data import DataLoader

from ..infra.seed import seed_worker
from .batch_sampler import MaxImagesBatchSampler

if TYPE_CHECKING:
    from ..config import DataLoadersParams
    from .dataset import CachedEmbeddingDataset, PhenologyDataset


def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor, int]]):
    images = []
    labels = []
    obs_ids = []
    for images_tensor, label, obs_id in batch:
        labels.append(label)
        images.append(images_tensor)
        obs_ids.append(obs_id)

    return images, torch.stack(labels), obs_ids


def collate_fn_cached(batch: list[tuple[torch.Tensor, torch.Tensor, int]]):
    """Collate for CachedEmbeddingDataset.

    Returns pre-computed embeddings per observation in the first slot instead
    of raw images, maintaining the same signature as collate_fn.
    """
    embeddings = []
    labels = []
    obs_ids = []
    for emb_tensor, label, obs_id in batch:
        embeddings.append(emb_tensor)
        labels.append(label)
        obs_ids.append(obs_id)

    return embeddings, torch.stack(labels), obs_ids


def _set_generator(seed):
    return torch.Generator().manual_seed(seed)


def collate_fn_cached_packed(
    batch: list[tuple[torch.Tensor, torch.Tensor, int]],
) -> tuple[tuple[torch.Tensor, list[int]], torch.Tensor, list[int]]:
    """Packed collate for CachedEmbeddingDataset.

    Concatenates all observation embeddings in the batch into a single
    contiguous tensor inside the DataLoader worker so ``pin_memory=True`` pins
    one tensor and ``workflow.py`` performs a single ``non_blocking=True``
    H2D transfer instead of one transfer per observation.
    """
    embeddings = []
    image_counts = []
    labels = []
    obs_ids = []
    for emb_tensor, label, obs_id in batch:
        embeddings.append(emb_tensor)
        image_counts.append(emb_tensor.size(0))
        labels.append(label)
        obs_ids.append(obs_id)

    stacked = torch.cat(embeddings, dim=0)
    return (stacked, image_counts), torch.stack(labels), obs_ids


def build_single_dataloader(
    params: DataLoadersParams,
    dataset: PhenologyDataset | CachedEmbeddingDataset,
    generator: torch.Generator | None,
    shuffle: bool,
    seed: int | None,
    collate: Callable = collate_fn,
):

    if generator is None and seed is not None:
        generator = _set_generator(seed)

    if params.use_max_images:
        sampler = MaxImagesBatchSampler(
            dataset.bag_sizes,
            max_images=params.max_images,
            shuffle=shuffle,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate,
            num_workers=params.num_workers,
            pin_memory=params.pin_memory,
            persistent_workers=params.persistent_workers and params.num_workers > 0,
            generator=generator,
            worker_init_fn=seed_worker,
        )
    return DataLoader(
        dataset,
        batch_size=params.batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=params.num_workers,
        pin_memory=params.pin_memory,
        persistent_workers=params.persistent_workers and params.num_workers > 0,
        generator=generator,
        worker_init_fn=seed_worker,
    )


def build_train_pipeline_dataloaders(
    datasets: tuple[
        PhenologyDataset | CachedEmbeddingDataset,
        PhenologyDataset | CachedEmbeddingDataset,
        PhenologyDataset | CachedEmbeddingDataset,
    ],
    params: DataLoadersParams,
    seed: int = 42,
    collate: Callable = collate_fn,
) -> tuple[DataLoader, DataLoader, DataLoader]:

    generator = _set_generator(seed)
    loaders = []

    for i, set in enumerate(datasets):
        loaders.append(
            build_single_dataloader(
                dataset=set,
                shuffle=True if i == 0 else False,
                seed=seed if i == 0 else None,
                generator=generator,
                params=params,
                collate=collate,
            )
        )

    return tuple(loaders)
