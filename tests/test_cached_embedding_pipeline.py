import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from plant_pheno import cache
from plant_pheno.cache import (
    CachedEmbeddingSchema,
    ShardedMemmapWriter,
    compute_backbone_weights_hash,
    compute_dataset_manifest_hash,
    infer_dataset_name,
)
from plant_pheno.cache.helpers import rekey_cached_embeddings
from plant_pheno.cache.utils import collect_dataset_split_metadata
from plant_pheno.config import (
    CacheParams,
    DataLoadersParams,
    DatasetParams,
    ModelParams,
)
from plant_pheno.core import model as model_module
from plant_pheno.core.model import CrossAttentionModel, MilAttentionModel
from plant_pheno.train import dataset as dataset_module
from plant_pheno.train import factory as factory_module
from plant_pheno.train.batch_sampler import MaxImagesBatchSampler
from plant_pheno.train.dataloader import collate_fn_cached, collate_fn_cached_packed
from plant_pheno.train.dataset import (
    CachedEmbeddingDataset,
    UncachedPhenologyDataset,
    build_cached_datasets,
    build_full_dataset,
)


def _write_memmap_cache(
    cache_dir: Path,
    obs_embeddings: list[tuple[int, torch.Tensor]],
    *,
    model_kind: str = "cls",
    to_layer: int = 0,
    dtype_name: str = "bfloat16",
    shard_max_bytes: int = 2 * 1024**3,
    views: int = 1,
) -> CachedEmbeddingSchema:
    schema = CachedEmbeddingSchema(
        model_backbone="tiny",
        to_layer=to_layer,
        views=views,
        layer_tag=str(to_layer) if to_layer > 0 else "full",
        model_kind=model_kind,
        dtype_name=dtype_name,
        dataset_name="test_ds",
        data_root=str(cache_dir),
        weights_hash="pretrained",
        preprocessing_sig="none",
        dataset_manifest_hash="test",
    )
    with ShardedMemmapWriter(
        cache_dir, schema=schema, shard_max_bytes=shard_max_bytes
    ) as writer:
        for obs_id, emb in obs_embeddings:
            writer.append(obs_id=obs_id, view_idx=0, tensor=emb)
        writer.finalize()
    return schema


def test_cached_embedding_dataset_and_collate():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        emb_101 = torch.randn(3, 768, dtype=torch.bfloat16)
        emb_102 = torch.randn(2, 768, dtype=torch.bfloat16)
        emb_103 = torch.randn(4, 768, dtype=torch.bfloat16)
        _write_memmap_cache(tmp_path, [(101, emb_101), (102, emb_102), (103, emb_103)])

        # Create DataFrame with labels (104 is missing from cache)
        df = pd.DataFrame(
            {
                "observation_id": [101, 102, 103, 104],
                "label": [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]],
            }
        )

        dataset_params = DatasetParams(
            idx_col="observation_id",
            label_col="label",
        )

        dataset = CachedEmbeddingDataset(
            cache_dir=tmp_path,
            obs_df=df,
            dataset_params=dataset_params,
        )

        assert len(dataset) == 3
        assert dataset.bag_sizes == [3, 2, 4]

        emb, label, obs_id = dataset[0]
        assert emb.shape == (3, 768)
        assert emb.dtype == torch.bfloat16
        assert torch.equal(emb, emb_101)
        assert obs_id == 101
        assert torch.equal(label, torch.tensor([1.0, 0.0, 0.0]))

        # Test MaxImagesBatchSampler compatibility
        sampler = MaxImagesBatchSampler(
            dataset.bag_sizes,
            max_images=5,
            shuffle=False,
        )
        batches = list(sampler)
        # obs 0 has 3 imgs, obs 1 has 2 imgs -> batch [0, 1] (sum 5)
        # obs 2 has 4 imgs -> batch [2] (sum 4)
        assert batches == [[0, 1], [2]]

        # Test collate_fn_cached
        batch_items = [dataset[i] for i in batches[0]]
        batch_embeddings, batch_labels, batch_obs_ids = collate_fn_cached(batch_items)
        assert len(batch_embeddings) == 2
        assert batch_embeddings[0].shape == (3, 768)
        assert batch_embeddings[1].shape == (2, 768)
        assert batch_labels.shape == (2, 3)
        assert batch_obs_ids == [101, 102]


def test_mil_attention_model_forward_from_embeddings():
    params = ModelParams(backbone="bioclip", architecture="mil_pooling")
    model = MilAttentionModel(params)
    model.eval()

    # Create dummy embeddings for 2 observations
    # obs 1: 2 images, obs 2: 3 images
    embed_dim = model.backbone.output_dim
    embeddings = [torch.randn(2, embed_dim), torch.randn(3, embed_dim)]

    preds, weights = model.forward_from_embeddings(embeddings)
    assert preds.shape == (2, 3)
    assert len(weights) == 3
    for c, w_list in weights.items():
        assert len(w_list) == 2
        assert w_list[0].shape == (2, 1)
        assert w_list[1].shape == (3, 1)


def test_cross_attention_model_forward_from_embeddings():
    params = ModelParams(
        backbone="bioclip",
        architecture="cross_attention",
        proj_dim=64,
        cross_attn_heads=2,
    )
    model = CrossAttentionModel(params)
    model.eval()

    # Pre-computed patch embeddings: shape (N_i, num_patches, patch_dim)
    # BioClip patch_dim is 768, assume 4 patches
    patch_embeddings = [
        torch.randn(2, 4, 768),
        torch.randn(1, 4, 768),
    ]

    preds, weights = model.forward_from_embeddings(patch_embeddings)
    assert preds.shape == (2, 3)
    assert len(weights) == 3


@pytest.mark.parametrize(
    ("architecture", "model_cls"),
    [
        ("mil_pooling", MilAttentionModel),
        ("cross_attention", CrossAttentionModel),
    ],
)
def test_partial_cached_forward_trains_only_uncached_tail(
    monkeypatch, architecture, model_cls
):
    class TinyBackbone(torch.nn.Module):
        output_dim = 4
        patch_dim = 4
        has_patch_support = True
        supports_token_continuation = True
        trainable_block_count = 3

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Module()
            self.encoder.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4) for _ in range(self.trainable_block_count)]
            )

        def get_trainable_blocks(self):
            return self.encoder.blocks

        def continue_intermediate_tokens(self, tokens, start_block, *, use_patches):
            for block in self.get_trainable_blocks()[start_block:]:
                tokens = block(tokens)
            return tokens[:, 1:] if use_patches else tokens[:, 0]

        def log_trainable_blocks(self):
            pass

    monkeypatch.setattr(
        model_module, "build_backbone", lambda *args, **kwargs: TinyBackbone()
    )
    params = ModelParams(
        backbone="test",
        architecture=architecture,
        proj_dim=4,
        cross_attn_heads=2,
    )
    model = model_module.build_pipeline_model(
        torch.device("cpu"), params, cache_to_layer=1
    )
    model.train()
    cached_tokens = [
        torch.randn(2, 3, 4),
        torch.randn(1, 3, 4),
    ]

    predictions, _ = model.forward_from_embeddings(cached_tokens)
    predictions.sum().backward()

    blocks = model.backbone.get_trainable_blocks()
    assert blocks[0].weight.grad is None
    assert blocks[1].weight.grad is None
    assert blocks[2].weight.grad is not None
    assert blocks[2].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("model_cls", [MilAttentionModel, CrossAttentionModel])
def test_partial_cache_rejects_more_trainable_blocks_than_tail(monkeypatch, model_cls):
    class TinyBackbone(torch.nn.Module):
        output_dim = 4
        patch_dim = 4
        has_patch_support = True
        supports_token_continuation = True
        trainable_block_count = 3

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Module()
            self.encoder.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4) for _ in range(self.trainable_block_count)]
            )

        def get_trainable_blocks(self):
            return self.encoder.blocks

    monkeypatch.setattr(
        model_module, "build_backbone", lambda *args, **kwargs: TinyBackbone()
    )
    params = ModelParams(backbone="test")

    with pytest.raises(ValueError, match="exceeds the 1 uncached tail blocks"):
        model_module.build_pipeline_model(
            torch.device("cpu"),
            params,
            cache_to_layer=1,
            progressive_unfreeze=True,
            starting_block=2,
        )


def test_full_depth_cached_model_freezes_backbone(monkeypatch):
    class TinyBackbone(torch.nn.Module):
        output_dim = 4
        trainable_block_count = 2
        supports_token_continuation = False

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Module()
            self.encoder.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4) for _ in range(self.trainable_block_count)]
            )

        def get_trainable_blocks(self):
            return self.encoder.blocks

        def log_trainable_blocks(self):
            pass

    monkeypatch.setattr(
        model_module, "build_backbone", lambda *args, **kwargs: TinyBackbone()
    )
    model = model_module.build_pipeline_model(
        torch.device("cpu"),
        ModelParams(backbone="test"),
        cache_to_layer=0,
        progressive_unfreeze=True,
        starting_block=1,
    )

    assert all(
        not parameter.requires_grad for parameter in model.backbone.encoder.parameters()
    )


def test_cached_dataset_raises_on_nonexistent_or_empty_dir():
    df = pd.DataFrame(
        {
            "observation_id": [101],
            "label": [[1, 0, 0]],
        }
    )
    dataset_params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
    )

    # 1. Non-existent directory
    non_existent_path = Path("/tmp/does_not_exist_cached_emb_12345")
    with pytest.raises(FileNotFoundError, match="directory does not exist"):
        CachedEmbeddingDataset(
            cache_dir=non_existent_path,
            obs_df=df,
            dataset_params=dataset_params,
        )

    # 2. Existing but empty directory (missing manifest.json / index.parquet)
    with tempfile.TemporaryDirectory() as empty_dir:
        with pytest.raises(
            FileNotFoundError, match="Missing manifest.json or index.parquet"
        ):
            CachedEmbeddingDataset(
                cache_dir=Path(empty_dir),
                obs_df=df,
                dataset_params=dataset_params,
            )


def test_cached_dataset_rejects_legacy_partial_cache_format(tmp_path):
    _write_memmap_cache(
        tmp_path,
        [(101, torch.randn(1, 2, 4, dtype=torch.bfloat16))],
        model_kind="cls",
        to_layer=0,
    )
    df = pd.DataFrame({"observation_id": [101], "label": [[1, 0, 0]]})
    params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
    )

    with pytest.raises(ValueError, match="expected 'tokens'.*force_recache"):
        CachedEmbeddingDataset(
            cache_dir=tmp_path,
            obs_df=df,
            dataset_params=params,
            expected_cache_format="tokens_v1",
        )


def test_cached_dataset_rejects_partial_cache_with_wrong_depth(tmp_path):
    _write_memmap_cache(
        tmp_path,
        [(101, torch.randn(1, 2, 4, dtype=torch.bfloat16))],
        model_kind="tokens",
        to_layer=2,
    )
    df = pd.DataFrame({"observation_id": [101], "label": [[1, 0, 0]]})
    params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
    )

    with pytest.raises(ValueError, match="expected 1.*force_recache"):
        CachedEmbeddingDataset(
            cache_dir=tmp_path,
            obs_df=df,
            dataset_params=params,
            expected_cache_format="tokens_v1",
            expected_cache_to_layer=1,
        )


def test_cache_command_writes_intermediate_token_payload(tmp_path, monkeypatch):
    class TinyBackbone(torch.nn.Module):
        trainable_block_count = 3
        supports_token_continuation = True
        has_patch_support = False

        def get_transforms(self):
            return None, None

        def encode_intermediate_tokens(self, images, n_blocks):
            assert n_blocks == 2
            return images.mean(dim=(-2, -1)).unsqueeze(1)

    backbone = TinyBackbone()
    monkeypatch.setattr(cache.main, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        cache.main,
        "build_backbone",
        lambda *args, **kwargs: backbone,
    )
    monkeypatch.setattr(
        cache.main, "build_full_dataset", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        cache.main,
        "build_single_dataloader",
        lambda **kwargs: [
            (
                [torch.randn(2, 3, 4, 4), torch.randn(1, 3, 4, 4)],
                None,
                [101, 102],
            )
        ],
    )
    configs = SimpleNamespace(
        dataset_params=SimpleNamespace(
            cache=SimpleNamespace(cache_to_layer=1, cache_views=1)
        ),
        paths_params=SimpleNamespace(data_root=str(tmp_path)),
        dataloaders_params=DataLoadersParams(
            batch_size=2,
            max_images=4,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            use_max_images=False,
        ),
    )

    cache_dir = cache.execute(
        configs=configs,
        model_params=ModelParams(backbone="tiny"),
        seed=42,
    )

    assert cache_dir.parent.name == "to_layer_1"
    assert cache_dir.parent.parent.name == "tokens"
    assert (cache_dir / "manifest.json").is_file()
    assert (cache_dir / "index.parquet").is_file()
    assert (cache_dir / "shard_00000.bin").is_file()

    df = pd.DataFrame(
        {
            "observation_id": [101, 102],
            "label": [[1, 0, 0], [0, 1, 0]],
        }
    )
    dataset = CachedEmbeddingDataset(
        cache_dir=cache_dir,
        obs_df=df,
        dataset_params=DatasetParams(idx_col="observation_id", label_col="label"),
        expected_cache_format="tokens_v1",
        expected_cache_to_layer=1,
    )
    assert dataset.bag_sizes == [2, 1]
    assert dataset[0][0].shape == (2, 1, 3)
    assert dataset[1][0].shape == (1, 1, 3)


def test_cached_splits_load_embeddings_once_and_share_storage(tmp_path, monkeypatch):
    split_ids = {
        "train.parquet": [0, 1, 2, 3, 4],
        "val.parquet": [5, 6, 7],
        "test.parquet": [8, 9],
    }
    dataset_params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
    )
    split_dfs = {
        split_name: pd.DataFrame(
            {
                "observation_id": ids,
                "label": [[obs_id % 2, 0, 0] for obs_id in ids],
                "path": [[f"{obs_id}.jpg"] for obs_id in ids],
            }
        )
        for split_name, ids in split_ids.items()
    }
    observation_ids = [obs_id for ids in split_ids.values() for obs_id in ids]
    obs_embs = [
        (obs_id, torch.randn(obs_id % 3 + 1, 4, dtype=torch.bfloat16))
        for obs_id in observation_ids
    ]
    _write_memmap_cache(tmp_path, obs_embs, dtype_name="bfloat16")

    index_calls = 0
    original_load_index = CachedEmbeddingDataset._load_index

    def count_index_loads(cache_dir):
        nonlocal index_calls
        index_calls += 1
        return original_load_index(cache_dir)

    monkeypatch.setattr(
        CachedEmbeddingDataset, "_load_index", staticmethod(count_index_loads)
    )

    requested_splits = []

    def prepare_split(configs, split_name, cache_images=True):
        requested_splits.append(split_name)
        return split_dfs[split_name], False

    monkeypatch.setattr(
        dataset_module,
        "_prepare_build_dataset",
        prepare_split,
    )

    train_set, val_set, test_set = build_cached_datasets(
        SimpleNamespace(dataset_params=dataset_params), tmp_path
    )

    datasets = (train_set, val_set, test_set)
    assert index_calls == 1
    assert requested_splits == list(split_ids)
    assert [len(dataset) for dataset in datasets] == [5, 3, 2]
    assert train_set.random_view is True
    assert val_set.random_view is False
    assert test_set.random_view is False
    for dataset, split_name in zip(datasets, split_ids):
        expected_ids = split_ids[split_name]
        assert [entry.obs_id for entry in dataset._entries] == expected_ids
        assert [entry.label.tolist() for entry in dataset._entries] == [
            [obs_id % 2, 0.0, 0.0] for obs_id in expected_ids
        ]
        assert dataset.bag_sizes == [obs_id % 3 + 1 for obs_id in expected_ids]
        assert all(dataset[i][0].dtype == torch.bfloat16 for i in range(len(dataset)))

    split_id_sets = [
        {entry.obs_id for entry in dataset._entries} for dataset in datasets
    ]
    assert split_id_sets[0].isdisjoint(split_id_sets[1])
    assert split_id_sets[0].isdisjoint(split_id_sets[2])
    assert split_id_sets[1].isdisjoint(split_id_sets[2])
    assert set.union(*split_id_sets) == set(observation_ids)


def test_full_dataset_for_embedding_cache_streams_images(monkeypatch):
    dataset_params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
        cache=CacheParams(cache_views=1),
    )
    df = pd.DataFrame(
        {
            "observation_id": [101],
            "label": [[1, 0, 0]],
            "path": [["image.jpg"]],
        }
    )
    prepare_args = {}

    def prepare_dataset(configs, split_name, cache_images=False):
        prepare_args["cache_images"] = cache_images
        return df, False

    monkeypatch.setattr(dataset_module, "_prepare_build_dataset", prepare_dataset)

    view_datasets = build_full_dataset(
        SimpleNamespace(dataset_params=dataset_params), ("train_t", "val_t")
    )

    assert len(view_datasets) == 1
    view_idx, dataset = view_datasets[0]
    assert view_idx == 0
    assert isinstance(dataset, UncachedPhenologyDataset)
    assert dataset.transform == "val_t"
    assert prepare_args["cache_images"] is False


def test_full_dataset_multi_view_uses_train_transform_for_train_and_val_for_eval(
    monkeypatch,
):
    dataset_params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
        cache=CacheParams(cache_views=2),
    )
    splits = {
        "train.parquet": pd.DataFrame(
            {"observation_id": [1], "label": [[1, 0, 0]], "path": [["a.jpg"]]}
        ),
        "val.parquet": pd.DataFrame(
            {"observation_id": [2], "label": [[0, 1, 0]], "path": [["b.jpg"]]}
        ),
        "test.parquet": pd.DataFrame(
            {"observation_id": [3], "label": [[0, 0, 1]], "path": [["c.jpg"]]}
        ),
    }
    monkeypatch.setattr(
        dataset_module,
        "_prepare_build_dataset",
        lambda configs, split_name, cache_images=False: (splits[split_name], False),
    )

    view_datasets = build_full_dataset(
        SimpleNamespace(dataset_params=dataset_params), ("train_t", "val_t")
    )
    assert [(v, ds.transform, len(ds)) for v, ds in view_datasets] == [
        (0, "train_t", 1),
        (1, "train_t", 1),
        (0, "val_t", 2),
    ]


def test_sharded_memmap_rollover_and_crash_resume(tmp_path):
    schema = CachedEmbeddingSchema(
        model_backbone="tiny",
        to_layer=0,
        views=1,
        layer_tag="full",
        model_kind="cls",
        dtype_name="float16",
        dataset_name="gbif_cv_pheno",
        data_root=str(tmp_path),
        weights_hash="pretrained",
        preprocessing_sig="sig",
        dataset_manifest_hash="dmh",
    )
    t1 = torch.randn(3, 4, dtype=torch.float16)  # 24 bytes
    t2 = torch.randn(
        2, 4, dtype=torch.float16
    )  # 16 bytes -> triggers rollover (>32 bytes)
    t3 = torch.randn(2, 4, dtype=torch.float16)  # 16 bytes

    # Simulate partial run before crash (flush t1 & t2, do not finalize)
    with ShardedMemmapWriter(
        tmp_path, schema=schema, shard_max_bytes=32, flush_every=1
    ) as writer:
        writer.append(obs_id=10, view_idx=0, tensor=t1)
        writer.append(obs_id=20, view_idx=0, tensor=t2)

    assert (tmp_path / "shard_00000.bin").is_file()
    assert (tmp_path / "shard_00001.bin").is_file()
    assert not (tmp_path / "index.parquet").is_file()

    # Resume and append t3 (t1, t2 should be skipped)
    with ShardedMemmapWriter(
        tmp_path, schema=schema, shard_max_bytes=32, flush_every=1
    ) as writer:
        assert (10, 0) in writer.existing_keys
        assert (20, 0) in writer.existing_keys
        writer.append(obs_id=10, view_idx=0, tensor=t1)
        writer.append(obs_id=30, view_idx=0, tensor=t3)
        writer.finalize()

    df = pd.DataFrame(
        {"observation_id": [10, 20, 30], "label": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    )
    ds = CachedEmbeddingDataset(
        cache_dir=tmp_path,
        obs_df=df,
        dataset_params=DatasetParams(idx_col="observation_id", label_col="label"),
    )
    assert torch.equal(ds[0][0], t1)
    assert torch.equal(ds[1][0], t2)
    assert torch.equal(ds[2][0], t3)


def test_infer_dataset_name_and_cache_key_invalidation():
    assert infer_dataset_name("/data/datasets/gbif_cv_pheno/exports") == "gbif_cv_pheno"
    assert (
        infer_dataset_name("/data/datasets/gbif_cv_pheno/exports", "custom") == "custom"
    )

    s1 = CachedEmbeddingSchema.from_params(
        CacheParams(cache_to_layer=1, cache_views=1),
        ModelParams(backbone="dinov3_vitb16"),
        weights_hash="w1",
        preprocessing_sig="p1",
        dataset_manifest_hash="d1",
    )
    s2 = CachedEmbeddingSchema.from_params(
        CacheParams(cache_to_layer=1, cache_views=1),
        ModelParams(backbone="dinov3_vitb16"),
        weights_hash="w2",
        preprocessing_sig="p1",
        dataset_manifest_hash="d1",
    )
    assert s1.cache_key != s2.cache_key
    assert s1.model_kind == "tokens"


def test_backbone_weights_hash_only_tracks_dinov3_checkpoint(tmp_path):
    checkpoint_a = tmp_path / "weights-a.pth"
    checkpoint_b = tmp_path / "weights-b.pth"
    checkpoint_a.write_bytes(b"weights a")
    checkpoint_b.write_bytes(b"weights b")

    assert compute_backbone_weights_hash("bioclip", str(checkpoint_a)) == (
        compute_backbone_weights_hash("bioclip", str(checkpoint_b))
    )
    assert compute_backbone_weights_hash("bioclip", None) == (
        compute_backbone_weights_hash("bioclip", str(checkpoint_a))
    )
    assert compute_backbone_weights_hash("dinov3", str(checkpoint_a)) != (
        compute_backbone_weights_hash("dinov3", str(checkpoint_b))
    )


def test_rekey_non_dinov3_cache_moves_directory_without_rewriting_data(tmp_path):
    paths = SimpleNamespace(data_root=str(tmp_path))
    dataset_params = SimpleNamespace(
        name="test_ds",
        cache=CacheParams(cache_to_layer=0, cache_views=1),
        train_split=None,
        val_split=None,
        test_split=None,
    )
    configs = SimpleNamespace(dataset_params=dataset_params, paths_params=paths)
    model_params = ModelParams(backbone="bioclip")
    dataset_hash = compute_dataset_manifest_hash(configs, seed=42)
    old_schema = CachedEmbeddingSchema.from_params(
        dataset_params.cache,
        model_params,
        paths=paths,
        dataset_name=dataset_params.name,
        weights_hash="old-dinov3-hash",
        preprocessing_sig="unchanged-preprocessing",
        dataset_manifest_hash=dataset_hash,
        torch_dtype=torch.bfloat16,
    )
    source_dir = old_schema.resolve_cache_dir(paths)
    with ShardedMemmapWriter(source_dir, schema=old_schema) as writer:
        writer.append(1, 0, torch.ones((1, 4), dtype=torch.bfloat16))
        writer.finalize()

    manifest_path = source_dir / "manifest.json"
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_shard = (source_dir / "shard_00000.bin").read_bytes()
    original_index = (source_dir / "index.parquet").read_bytes()

    preview_target = rekey_cached_embeddings(
        configs, model_params, 42, source_dir, dry_run=True
    )
    assert preview_target != source_dir
    assert source_dir.is_dir()
    assert not preview_target.exists()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original_manifest

    invalid_manifest = {**original_manifest, "model_backbone": "different"}
    manifest_path.write_text(json.dumps(invalid_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="model_backbone"):
        rekey_cached_embeddings(configs, model_params, 42, source_dir)
    manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")

    preview_target.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        rekey_cached_embeddings(configs, model_params, 42, source_dir, dry_run=False)
    preview_target.rmdir()

    target_dir = rekey_cached_embeddings(
        configs, model_params, 42, source_dir, dry_run=False
    )
    updated_manifest = json.loads(
        (target_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert not source_dir.exists()
    assert target_dir == preview_target
    assert updated_manifest["weights_hash"] == "not_applicable"
    assert updated_manifest["cache_key"] == target_dir.name
    assert updated_manifest["cache_dir"] == str(target_dir)
    assert (
        updated_manifest["preprocessing_sig"] == original_manifest["preprocessing_sig"]
    )
    assert (target_dir / "shard_00000.bin").read_bytes() == original_shard
    assert (target_dir / "index.parquet").read_bytes() == original_index


def test_rekey_cached_embeddings_rejects_dinov3(tmp_path):
    configs = SimpleNamespace(
        dataset_params=SimpleNamespace(cache=CacheParams()),
        paths_params=SimpleNamespace(data_root=str(tmp_path)),
    )
    with pytest.raises(ValueError, match="only supported"):
        rekey_cached_embeddings(
            configs,
            ModelParams(backbone="dinov3"),
            42,
            tmp_path / "missing-cache",
        )


def test_dataset_manifest_hash_ignores_test_subset_settings(tmp_path):
    split_path = tmp_path / "train.parquet"
    split_path.write_bytes(b"full split")
    dataset_params = SimpleNamespace(
        train_split="train.parquet",
        val_split=None,
        test_split=None,
    )
    paths_params = SimpleNamespace(data_root=str(tmp_path))
    full_config = SimpleNamespace(
        dataset_params=dataset_params,
        paths_params=paths_params,
        test=False,
        test_frac=1.0,
    )
    test_config = SimpleNamespace(
        dataset_params=dataset_params,
        paths_params=paths_params,
        test=True,
        test_frac=0.1,
    )

    assert compute_dataset_manifest_hash(full_config, seed=42) == (
        compute_dataset_manifest_hash(test_config, seed=123)
    )


def test_collect_dataset_split_metadata_and_manifest_traceability(tmp_path):
    (tmp_path / "v2_train.parquet").write_bytes(b"train-bytes")
    (tmp_path / "v2_val.parquet").write_bytes(b"val")
    configs = SimpleNamespace(
        dataset_params=SimpleNamespace(
            train_split="v2_train.parquet",
            val_split="v2_val.parquet",
            test_split="v2_test.parquet",
        ),
        paths_params=SimpleNamespace(data_root=str(tmp_path)),
    )
    splits = collect_dataset_split_metadata(configs)
    assert splits["train_split"]["path"] == "v2_train.parquet"
    assert splits["train_split"]["size_bytes"] == len(b"train-bytes")
    assert len(splits["train_split"]["sha256"]) == 16
    assert splits["val_split"]["path"] == "v2_val.parquet"
    assert splits["test_split"] == {
        "path": "v2_test.parquet",
        "sha256": "missing",
        "size_bytes": None,
    }

    base_schema = CachedEmbeddingSchema.from_params(
        CacheParams(cache_to_layer=1, cache_views=1),
        ModelParams(backbone="bioclip2", architecture="mil_pooling"),
        dataset_manifest_hash="abc123",
    )
    traced_schema = CachedEmbeddingSchema.from_params(
        CacheParams(cache_to_layer=1, cache_views=1),
        ModelParams(backbone="bioclip2", architecture="mil_pooling"),
        dataset_manifest_hash="abc123",
        dataset_splits=splits,
    )
    assert traced_schema.cache_key == base_schema.cache_key
    manifest = traced_schema.to_manifest_dict(
        token_shape=[1, 1],
        shard_max_bytes=1024,
        num_shards=1,
        total_observations=1,
        total_images=1,
        complete=True,
    )
    assert manifest["dataset_splits"] == splits


def test_cached_data_pipeline_preserves_workers_and_uses_packed_collate(
    monkeypatch, tmp_path
):
    dataset_params = DatasetParams(
        idx_col="observation_id",
        label_col="label",
    )
    loader_params = DataLoadersParams(
        batch_size=256,
        max_images=1024,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        use_max_images=True,
    )
    configs = SimpleNamespace(
        dataset_params=dataset_params,
        dataloaders_params=loader_params,
    )
    datasets = (object(), object(), object())
    seen = {}

    monkeypatch.setattr(
        factory_module, "build_cached_datasets", lambda *args, **kwargs: datasets
    )
    monkeypatch.setattr(
        factory_module, "get_pos_weights", lambda *args, **kwargs: torch.ones(3)
    )
    monkeypatch.setattr(factory_module, "get_pos_ratios", lambda dataset: [])

    def capture_loader_params(datasets, params, **kwargs):
        seen["params"] = params
        seen["collate"] = kwargs.get("collate")
        return "train", "val", "test"

    monkeypatch.setattr(
        factory_module, "build_pipeline_dataloaders", capture_loader_params
    )

    factory_module.build_cached_data_pipeline(configs, tmp_path, device="cpu")

    assert seen["params"].num_workers == 2
    assert seen["params"].persistent_workers is True
    assert seen["collate"] is collate_fn_cached_packed


def test_packed_forward_matches_list_forward_for_mil_and_cross_attention():
    torch.manual_seed(0)

    # 1. MIL Attention equivalence (list vs packed)
    mil_params = ModelParams(backbone="bioclip", architecture="mil_pooling")
    mil_model = MilAttentionModel(mil_params)
    mil_model.eval()
    embed_dim = mil_model.backbone.output_dim
    embs = [
        torch.randn(2, embed_dim),
        torch.randn(3, embed_dim),
        torch.randn(1, embed_dim),
    ]
    stacked = torch.cat(embs, dim=0)
    counts = [2, 3, 1]

    preds_list, weights_list = mil_model.forward_from_embeddings(embs)
    preds_packed, weights_packed = mil_model.forward_from_embeddings(
        stacked, image_counts=counts, return_packed_weights=True
    )
    assert torch.allclose(preds_list, preds_packed, atol=1e-5)
    for class_name in weights_list:
        assert not weights_packed[class_name].requires_grad
        assert torch.allclose(
            torch.cat(weights_list[class_name], dim=0),
            weights_packed[class_name],
            atol=1e-5,
        )

    # 2. Cross-Attention equivalence (list vs packed)
    ca_params = ModelParams(
        backbone="bioclip",
        architecture="cross_attention",
        proj_dim=64,
        cross_attn_heads=2,
    )
    ca_model = CrossAttentionModel(ca_params)
    ca_model.eval()
    patch_embs = [
        torch.randn(2, 4, 768),
        torch.randn(1, 4, 768),
        torch.randn(3, 4, 768),
    ]
    ca_stacked = torch.cat(patch_embs, dim=0)
    ca_counts = [2, 1, 3]

    ca_preds_list, ca_weights_list = ca_model.forward_from_embeddings(patch_embs)
    ca_preds_packed, ca_weights_packed = ca_model.forward_from_embeddings(
        ca_stacked, image_counts=ca_counts, return_packed_weights=True
    )
    assert torch.allclose(ca_preds_list, ca_preds_packed, atol=1e-5)
    assert not ca_weights_packed.requires_grad
    for c_idx, class_name in enumerate(ca_weights_list):
        for obs_idx, count in enumerate(ca_counts):
            assert torch.allclose(
                ca_weights_list[class_name][obs_idx],
                ca_weights_packed[obs_idx, c_idx, : count * 4],
                atol=1e-5,
            )
