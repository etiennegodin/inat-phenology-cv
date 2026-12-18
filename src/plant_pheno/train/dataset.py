from __future__ import annotations

import json
import logging
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NewType

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from tqdm import tqdm

from ..config import DatasetParams, HardwareProfile
from ..data import read_parquet
from ..utils import df_img_to_path

if TYPE_CHECKING:
    from torchvision.transforms.v2 import Compose

    from ..config import Config, DatasetParams

logger = logging.getLogger(__name__)

CacheDataset = NewType("CacheDataset", bool)


class PhenologyDataset(Dataset, ABC):
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Compose | Callable[..., Any] | None,
        dataset_params: DatasetParams,
    ) -> None:
        super().__init__()
        self.transform = transform
        self.dataset_params = dataset_params
        self.df = df

        # Create list of photo count per observation
        self.bag_sizes = self.df["path"].str.len().to_list()

    def __len__(self) -> int:
        return len(self.df)

    @classmethod
    def from_profile(
        cls,
        cache: CacheDataset | bool,
        df: pd.DataFrame,
        transform: Compose | Callable[..., Any] | None,
        dataset_params: DatasetParams,
        shared_cache: CacheDatasetdPhenologyDataset | None = None,
    ) -> PhenologyDataset:
        if cache:
            return CacheDatasetdPhenologyDataset(
                df, transform, dataset_params, shared_cache=shared_cache
            )
        return UncachedPhenologyDataset(df, transform, dataset_params)

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        pass

    def get_obs_paths_map(self) -> dict[int, str] | None:
        obs_paths_map = None
        if "path" in self.df.columns:
            idx_col = (
                "observation_id"
                if "observation_id" in self.df.columns
                else self.df.columns[0]
            )
            obs_paths_map = dict(zip(self.df[idx_col], self.df["path"]))
        return obs_paths_map


class UncachedPhenologyDataset(PhenologyDataset):
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Compose | Callable[..., Any] | None,
        dataset_params: DatasetParams,
    ) -> None:
        super().__init__(df, transform, dataset_params)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        obs_id = int(self.df.iat[index, 0])
        paths, target = self.df.iloc[index][["path", self.dataset_params.label_col]]
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
                images.append(image)
        return torch.stack(images), torch.tensor(target, dtype=torch.float32), obs_id


class CacheDatasetdPhenologyDataset(PhenologyDataset):
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Compose | Callable[..., Any] | None,
        dataset_params: DatasetParams,
        shared_cache: CacheDatasetdPhenologyDataset | None = None,
    ) -> None:
        super().__init__(df, transform, dataset_params)
        if shared_cache is None:
            self.images, self.targets = self.preload_images_to_ram(df, dataset_params)
        else:
            self._reuse_shared_cache(shared_cache)

    def _reuse_shared_cache(self, shared_cache: CacheDatasetdPhenologyDataset) -> None:
        cache_indices = {
            int(obs_id): index
            for index, obs_id in enumerate(shared_cache.df[self.dataset_params.idx_col])
        }
        selected_indices = [
            cache_indices[int(obs_id)]
            for obs_id in self.df[self.dataset_params.idx_col]
        ]
        self.images = [shared_cache.images[index] for index in selected_indices]
        self.targets = [shared_cache.targets[index] for index in selected_indices]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        obs_id = int(self.df.iat[index, 0])
        images = self.images[index]
        target = self.targets[index]

        if self.transform is not None:
            images = [self.transform(i) for i in images]
        return torch.stack(images), target, obs_id

    def preload_images_to_ram(
        self, df: pd.DataFrame, params: DatasetParams
    ) -> tuple[list[list[torch.Tensor]], list[torch.Tensor]]:
        preloaded_images = []
        targets = []

        # Simple ToTensor conversion to get images into RAM as bytes/floats
        import torchvision.transforms.v2.functional as F

        print(f"Loading {len(df)} images into RAM... This may take a while...")
        for _, row in tqdm(df.iterrows(), total=len(df)):
            paths, target = (
                row["path"],
                row[params.label_col],
            )  # Adjust indices if your columns are named
            observation_tensors = []
            for path in paths:
                # Read image from local drive
                img = Image.open(path).convert("RGB")
                # Convert to tensor immediately to free PIL memory
                img_tensor = F.to_image(img)  # Keeps it as uint8 to save RAM
                observation_tensors.append(img_tensor)
            targets.append(torch.tensor(target, dtype=torch.float32))
            preloaded_images.append(observation_tensors)
        return preloaded_images, targets


def _prepare_build_dataset(
    configs: Config,
    set_name: str,
    image_dir: str | None = None,
    cache_images: bool = True,
) -> tuple[pd.DataFrame, CacheDataset]:
    """Reusable function to prepare dataframe and cache dataset
    for further datasets creation"""

    path_params = configs.paths_params
    dataset_params = configs.dataset_params

    if image_dir is None:
        image_dir = path_params.image_dir

    # TODO cleanup the set name vs actual file
    df = read_parquet(f"{path_params.data_root}/{set_name}")
    df = df_img_to_path(
        df,
        img_dir=image_dir,
        id_column=dataset_params.idx_col,
        photo_id_column=dataset_params.photo_idx_col,
    )

    if cache_images:
        mean_image_ratio = get_mean_img_ratio(df)
        cache = resolve_cache_decision(
            configs.hardware_profile,
            len(df),
            mean_image_ratio,
            configs.max_img_resolution,
        )
    else:
        cache = CacheDataset(False)

    # Collapse df by observation
    df = (
        df.groupby(configs.dataset_params.idx_col)
        .agg({"path": list, configs.dataset_params.label_col: "first"})
        .reset_index(drop=False)
        .sort_values(by=configs.dataset_params.idx_col)
        .reset_index(drop=True)
    )
    return df, cache


def get_mean_img_ratio(df: pd.DataFrame) -> float:
    ratios = []
    for paths in df["path"]:
        image_paths = paths if isinstance(paths, (list, tuple)) else [paths]
        for path in image_paths:
            try:
                x, y = Image.open(path).size
            except UnidentifiedImageError:
                continue
            if x <= y:
                ratio = y / x
            else:
                ratio = x / y
            ratios.append(round(ratio, 3))
    return float(np.array(ratios).mean())


def resolve_cache_decision(
    hardware_profile: HardwareProfile,
    total_image_count: int,
    img_mean_ratio: float,
    max_resolution: int,
) -> CacheDataset:
    total_pixel = max_resolution * (max_resolution / img_mean_ratio)
    images_data_size = (total_pixel * 3 * total_image_count) / 1073741824
    ram_avail = max(
        hardware_profile.ram * 0.9 - 10.0, 1e-5
    )  # 90% of existing ram with 10 Gb buffer for running pipeline
    if images_data_size > ram_avail:
        return CacheDataset(False)
    return CacheDataset(True)


def reduce_dataset(
    df: pd.DataFrame, fraction: float, params: DatasetParams, seed: int = 42
) -> pd.DataFrame:
    # Sample obs id from fraction
    test_idx = df.sample(frac=fraction, random_state=seed)
    # Keep sampled observations
    df = df[df[params.idx_col].isin(test_idx[params.idx_col])].reset_index(drop=True)
    print(f"Test mode - keeping {fraction * 100:.0f}% of dataset")
    print(f"{test_idx.shape[0]} observations kept")
    return df


def build_full_dataset(
    configs: Config,
    transforms: tuple[Compose, Compose],
    cache_images: bool = False,
    seed: int = 42,
) -> list[tuple[int, UncachedPhenologyDataset]]:
    """Build split-aware streaming datasets for embedding-cache generation.

    Returns ``[(view_idx, dataset), ...]``:
    - ``val`` and ``test`` splits always use deterministic ``val_transform`` (1 view).
    - ``train`` uses ``val_transform`` when ``cache_views <= 1``, or
      ``cache_views`` augmented passes with ``train_transform``
      when ``cache_views > 1``.
    """
    train_df, _ = _prepare_build_dataset(
        configs, configs.dataset_params.train_split, cache_images=cache_images
    )

    if getattr(configs, "test", False):
        train_df = reduce_dataset(
            train_df,
            fraction=configs.test_frac,
            params=configs.dataset_params,
            seed=seed,
        )

    val_df, _ = _prepare_build_dataset(
        configs, configs.dataset_params.val_split, cache_images=cache_images
    )
    test_df, _ = _prepare_build_dataset(
        configs, configs.dataset_params.test_split, cache_images=cache_images
    )

    train_transform, val_transform = transforms
    cache_views = max(1, int(getattr(configs.dataset_params.cache, "cache_views", 1)))

    if cache_views == 1:
        det_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        return [
            (0, UncachedPhenologyDataset(det_df, val_transform, configs.dataset_params))
        ]

    view_datasets: list[tuple[int, UncachedPhenologyDataset]] = [
        (v, UncachedPhenologyDataset(train_df, train_transform, configs.dataset_params))
        for v in range(cache_views)
    ]
    val_test_df = pd.concat([val_df, test_df], ignore_index=True)
    if not val_test_df.empty:
        view_datasets.append(
            (
                0,
                UncachedPhenologyDataset(
                    val_test_df, val_transform, configs.dataset_params
                ),
            )
        )
    return view_datasets


def build_eval_dataset(
    configs: Config,
    set_name: str,
    val_transform: Compose,
    image_dir: str | None,
) -> PhenologyDataset:

    set_file = set_name if set_name.endswith(".parquet") else f"{set_name}.parquet"

    eval_df, eval_cache = _prepare_build_dataset(configs, set_file, image_dir)

    return PhenologyDataset.from_profile(
        eval_cache, eval_df, val_transform, configs.dataset_params
    )


def build_datasets(
    configs: Config, transforms: tuple[Compose, Compose], seed: int = 42
) -> tuple[PhenologyDataset, PhenologyDataset, PhenologyDataset]:

    train_df, cache_train = _prepare_build_dataset(
        configs, configs.dataset_params.train_split
    )
    val_df, cache_val = _prepare_build_dataset(
        configs, configs.dataset_params.val_split
    )
    test_df, cache_test = _prepare_build_dataset(
        configs, configs.dataset_params.test_split
    )

    # Reduce dataset size if testing
    if getattr(configs, "test", False):
        train_df = reduce_dataset(
            train_df,
            fraction=configs.test_frac,
            params=configs.dataset_params,
            seed=seed,
        )

    # Get backbone specific transforms
    train_transform, val_transform = transforms

    train_set = PhenologyDataset.from_profile(
        cache_train, train_df, train_transform, configs.dataset_params
    )
    val_set = PhenologyDataset.from_profile(
        cache_val, val_df, val_transform, configs.dataset_params
    )
    test_set = PhenologyDataset.from_profile(
        cache_test, test_df, val_transform, configs.dataset_params
    )

    logger.debug(f"Dataset type : {type(train_set)}")

    return train_set, val_set, test_set


_CACHE_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass
class CachedObsEntry:
    obs_id: int
    label: torch.Tensor
    n_images: int
    views: list[tuple[int, int, int]]


class CachedEmbeddingDataset(Dataset):
    """Random-access dataset that reads sharded 2-byte memmap embeddings
    from disk using manifest.json + index.parquet."""

    def __init__(
        self,
        cache_dir: Path,
        obs_df: pd.DataFrame,
        dataset_params: DatasetParams,
        shared_cache: CachedEmbeddingDataset | None = None,
        expected_cache_format: str | None = None,
        expected_cache_to_layer: int | None = None,
        random_view: bool = False,
    ) -> None:
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.dataset_params = dataset_params
        self.df = obs_df
        self.expected_cache_format = expected_cache_format
        self.expected_cache_to_layer = expected_cache_to_layer
        self.random_view = random_view
        self._mmaps: dict[int, np.memmap] = {}

        if shared_cache is None:
            self._manifest = self._load_and_validate_manifest(
                self.cache_dir,
                expected_cache_format=expected_cache_format,
                expected_cache_to_layer=expected_cache_to_layer,
            )
            self._token_shape = [int(d) for d in self._manifest["token_shape"]]
            self._torch_dtype = _CACHE_DTYPE_MAP[self._manifest["dtype_name"]]
            self._obs_views = self._load_index(self.cache_dir)
        else:
            self._manifest = shared_cache._manifest
            self._token_shape = shared_cache._token_shape
            self._torch_dtype = shared_cache._torch_dtype
            self._obs_views = shared_cache._obs_views

        self._entries = self._build_entries(obs_df, dataset_params)
        self.bag_sizes = [entry.n_images for entry in self._entries]

    @staticmethod
    def _load_and_validate_manifest(
        cache_dir: Path,
        *,
        expected_cache_format: str | None = None,
        expected_cache_to_layer: int | None = None,
    ) -> dict[str, Any]:
        if not cache_dir.exists():
            raise FileNotFoundError(
                f"Cached embeddings directory does not exist: '{cache_dir}'. "
                "Please run 'python -m plant_pheno command=cache' first."
            )
        manifest_path = cache_dir / "manifest.json"
        index_path = cache_dir / "index.parquet"
        if not manifest_path.is_file() or not index_path.is_file():
            raise FileNotFoundError(
                f"Missing manifest.json or index.parquet in '{cache_dir}'. "
                "Please run 'python -m plant_pheno command=cache' first."
            )

        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        if manifest.get("complete") is not True:
            raise ValueError(
                f"Cache in '{cache_dir}' is incomplete. "
                "Rerun caching to resume and finalize it."
            )
        if manifest.get("schema_version") != "memmap_v1":  # TODO hardcoded
            raise ValueError(
                f"Unsupported cache schema_version={manifest.get('schema_version')!r} "
                f"in '{cache_dir}'. Expected 'memmap_v1'."
            )
        if (
            expected_cache_format == "tokens_v1"
            and manifest.get("model_kind") != "tokens"
        ):
            raise ValueError(
                f"Cache in '{cache_dir}' has model_kind="
                f"{manifest.get('model_kind')!r}, "
                "expected 'tokens'. Set dataset.cache.force_recache=true "
                "and rerun caching."
            )
        if expected_cache_to_layer is not None:
            actual_to_layer = manifest.get("to_layer")
            if actual_to_layer != expected_cache_to_layer:
                raise ValueError(
                    f"Cache in '{cache_dir}' has to_layer={actual_to_layer!r}, "
                    f"expected {expected_cache_to_layer}. "
                    "Set dataset.cache.force_recache=true and rerun caching."
                )
        return manifest

    @staticmethod
    def _load_index(cache_dir: Path) -> dict[int, list[tuple[int, int, int]]]:
        index_df = pd.read_parquet(cache_dir / "index.parquet")
        if index_df.empty:
            return {}
        index_df = index_df.sort_values(["obs_id", "view_idx"])
        obs_views: dict[int, list[tuple[int, int, int]]] = {}
        for row in index_df.itertuples(index=False):
            obs_id = int(row.obs_id)
            obs_views.setdefault(obs_id, []).append(
                (int(row.shard_id), int(row.row_offset), int(row.n_images))
            )
        return obs_views

    def _build_entries(
        self, obs_df: pd.DataFrame, params: DatasetParams
    ) -> list[CachedObsEntry]:
        entries: list[CachedObsEntry] = []
        for obs_id_raw, label_raw in zip(
            obs_df[params.idx_col], obs_df[params.label_col]
        ):
            obs_id = int(obs_id_raw)
            views = self._obs_views.get(obs_id)
            if not views:
                continue
            label = torch.tensor(label_raw, dtype=torch.float32)
            entries.append(
                CachedObsEntry(
                    obs_id=obs_id,
                    label=label,
                    n_images=views[0][2],
                    views=views,
                )
            )
        return entries

    def _get_mmap(self, shard_id: int) -> np.memmap:
        mm = self._mmaps.get(shard_id)
        if mm is None:
            shard_path = self.cache_dir / f"shard_{shard_id:05d}.bin"
            row_elems = int(np.prod(self._token_shape))
            n_rows = shard_path.stat().st_size // (row_elems * 2)
            mm = np.memmap(
                shard_path,
                dtype=np.uint16,
                mode="r",
                shape=(n_rows, *self._token_shape),
            )
            self._mmaps[shard_id] = mm
        return mm

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_mmaps"] = {}
        return state

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        entry = self._entries[index]
        if self.random_view and len(entry.views) > 1:
            shard_id, row_offset, n_images = random.choice(entry.views)
        else:
            shard_id, row_offset, n_images = entry.views[0]
        arr = self._get_mmap(shard_id)[row_offset : row_offset + n_images]
        emb = torch.from_numpy(np.array(arr, copy=True)).view(self._torch_dtype)
        return emb, entry.label, entry.obs_id

    def get_obs_paths_map(self) -> dict[int, str] | None:
        if "path" in self.df.columns:
            idx_col = (
                self.dataset_params.idx_col
                if self.dataset_params.idx_col in self.df.columns
                else self.df.columns[0]
            )
            return dict(zip(self.df[idx_col], self.df["path"]))
        return None


def build_cached_datasets(
    configs: Config, cache_dir: Path, seed: int = 42
) -> tuple[CachedEmbeddingDataset, CachedEmbeddingDataset, CachedEmbeddingDataset]:

    train_df, _ = _prepare_build_dataset(
        configs, configs.dataset_params.train_split, cache_images=False
    )
    val_df, _ = _prepare_build_dataset(
        configs, configs.dataset_params.val_split, cache_images=False
    )
    test_df, _ = _prepare_build_dataset(
        configs, configs.dataset_params.test_split, cache_images=False
    )

    # Reduce dataset size if testing
    if getattr(configs, "test", False):
        train_df = reduce_dataset(
            train_df,
            fraction=configs.test_frac,
            params=configs.dataset_params,
            seed=seed,
        )

    df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    cache_to_layer = configs.dataset_params.cache.cache_to_layer
    expected_cache_format = "tokens_v1" if cache_to_layer > 0 else None
    expected_cache_to_layer = cache_to_layer if cache_to_layer > 0 else None

    full_set = CachedEmbeddingDataset(
        cache_dir,
        df,
        configs.dataset_params,
        expected_cache_format=expected_cache_format,
        expected_cache_to_layer=expected_cache_to_layer,
    )
    train_set = CachedEmbeddingDataset(
        cache_dir,
        train_df,
        configs.dataset_params,
        shared_cache=full_set,
        random_view=True,
    )
    val_set = CachedEmbeddingDataset(
        cache_dir,
        val_df,
        configs.dataset_params,
        shared_cache=full_set,
        random_view=False,
    )
    test_set = CachedEmbeddingDataset(
        cache_dir,
        test_df,
        configs.dataset_params,
        shared_cache=full_set,
        random_view=False,
    )

    logger.debug(
        f"Cached dataset counts: train={len(train_set)},"
        f"val={len(val_set)}, test={len(test_set)}"
    )
    return train_set, val_set, test_set
