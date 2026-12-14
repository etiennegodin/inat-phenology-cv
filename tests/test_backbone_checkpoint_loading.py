from pathlib import Path

import pytest
import torch

from plant_pheno.cache.constants import BACKBONE_WEIGHTS_NOT_APPLICABLE
from plant_pheno.cache.utils import compute_backbone_weights_hash, compute_weights_hash
from plant_pheno.config.params import ModelParams
from plant_pheno.core.backbone import build_backbone
from plant_pheno.core.model import build_pipeline_model


def _make_dinov3_params(**overrides) -> ModelParams:
    defaults = {
        "backbone": "dinov3",
        "architecture": "mil_pooling",
        "start_unfreezed": 0,
    }
    defaults.update(overrides)
    return ModelParams(**defaults)


def test_warm_start_head_requires_backbone_checkpoint_path():
    with pytest.raises(ValueError, match="backbone_checkpoint_path"):
        _make_dinov3_params(warm_start_head=True)


def test_build_backbone_and_pipeline_from_training_pth(tmp_path: Path):
    torch.manual_seed(0)
    src_params = _make_dinov3_params()
    src_model = build_pipeline_model(torch.device("cpu"), src_params, cache_to_layer=1)

    # Perturb backbone encoder and head weights so they differ from fresh init.
    with torch.no_grad():
        for param in src_model.backbone.encoder.parameters():
            param.add_(0.25)
        for param in src_model.branches.parameters():
            param.add_(0.5)

    ckpt_path = tmp_path / "tuned_run.pth"
    torch.save(
        {
            "epoch": 5,
            "run_id": "test_run",
            "model_params": src_params.to_dict(),
            "model_state_dict": src_model.state_dict(),
        },
        ckpt_path,
    )

    # 1. build_backbone loads the tuned encoder weights.
    reloaded_bkb = build_backbone("dinov3", backbone_checkpoint_path=str(ckpt_path))
    for k, v in src_model.backbone.encoder.state_dict().items():
        assert torch.equal(reloaded_bkb.encoder.state_dict()[k], v)

    # 2. build_pipeline_model with cache_to_layer=0 and warm_start_head=False
    #    reloads the tuned backbone, keeps it frozen, and leaves the head fresh.
    fresh_head_params = _make_dinov3_params(
        backbone_checkpoint_path=str(ckpt_path), warm_start_head=False
    )
    reloaded_model = build_pipeline_model(
        torch.device("cpu"), fresh_head_params, cache_to_layer=0
    )
    for k, v in src_model.backbone.encoder.state_dict().items():
        assert torch.equal(reloaded_model.backbone.encoder.state_dict()[k], v)
    assert all(
        not p.requires_grad
        for block in reloaded_model.backbone.get_trainable_blocks()
        for p in block.parameters()
    )
    src_head_sd = src_model.branches.state_dict()
    reloaded_head_sd = reloaded_model.branches.state_dict()
    assert any(
        not torch.equal(src_head_sd[k], reloaded_head_sd[k]) for k in src_head_sd
    )

    # 3. warm_start_head=True also restores the head weights.
    warm_params = _make_dinov3_params(
        backbone_checkpoint_path=str(ckpt_path), warm_start_head=True
    )
    warm_model = build_pipeline_model(
        torch.device("cpu"), warm_params, cache_to_layer=0
    )
    for k, v in src_head_sd.items():
        assert torch.equal(warm_model.branches.state_dict()[k], v)


def test_build_backbone_from_raw_encoder_state_dict(tmp_path: Path):
    src_bkb = build_backbone("dinov3")
    with torch.no_grad():
        for param in src_bkb.encoder.parameters():
            param.add_(0.1)

    raw_path = tmp_path / "encoder_only.pth"
    torch.save(src_bkb.encoder.state_dict(), raw_path)

    reloaded = build_backbone("dinov3", backbone_checkpoint_path=str(raw_path))
    for k, v in src_bkb.encoder.state_dict().items():
        assert torch.equal(reloaded.encoder.state_dict()[k], v)


def test_backbone_checkpoint_validation_errors(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.pth"
    with pytest.raises(FileNotFoundError):
        build_backbone("dinov3", backbone_checkpoint_path=str(missing_path))

    # Mismatched backbone name in checkpoint metadata.
    src_bkb = build_backbone("dinov3")
    bad_ckpt = tmp_path / "wrong_backbone.pth"
    torch.save(
        {
            "model_params": {"backbone": "bioclip", "architecture": "mil_pooling"},
            "model_state_dict": {
                f"backbone.encoder.{k}": v
                for k, v in src_bkb.encoder.state_dict().items()
            },
        },
        bad_ckpt,
    )
    with pytest.raises(ValueError, match="does not match configured backbone"):
        build_backbone("dinov3", backbone_checkpoint_path=str(bad_ckpt))


def test_compute_backbone_weights_hash_with_tuned_checkpoint(tmp_path: Path):
    ckpt_path = tmp_path / "tuned.pth"
    ckpt_path.write_bytes(b"tuned-checkpoint-bytes")

    expected = compute_weights_hash(str(ckpt_path))
    assert (
        compute_backbone_weights_hash(
            "bioclip", None, backbone_checkpoint_path=str(ckpt_path)
        )
        == expected
    )
    assert (
        compute_backbone_weights_hash("bioclip", None)
        == BACKBONE_WEIGHTS_NOT_APPLICABLE
    )
    assert (
        compute_backbone_weights_hash(
            "dinov3", None, backbone_checkpoint_path=str(ckpt_path)
        )
        == expected
    )


def test_prefix_aware_cache_hash_reuses_base_when_prefix_unchanged(tmp_path: Path):
    torch.manual_seed(0)
    base_bkb = build_backbone("dinov3")
    torch.manual_seed(0)
    src_params = _make_dinov3_params(start_unfreezed=1)
    src_model = build_pipeline_model(torch.device("cpu"), src_params, cache_to_layer=1)

    # Simulate a to_layer=1 run: only the last block and head are modified.
    with torch.no_grad():
        for param in src_model.backbone.get_trainable_blocks()[-1].parameters():
            param.add_(0.25)
        for param in src_model.branches.parameters():
            param.add_(0.5)

    ckpt_path = tmp_path / "layer1_run.pth"
    torch.save(
        {
            "model_params": src_params.to_dict(),
            "model_state_dict": src_model.state_dict(),
        },
        ckpt_path,
    )

    base_hash = compute_backbone_weights_hash("dinov3", None)

    # Deeper unfreeze (to_layer=2) and same-depth (to_layer=1) have unmodified prefixes.
    assert (
        compute_backbone_weights_hash(
            "dinov3",
            None,
            backbone_checkpoint_path=str(ckpt_path),
            to_layer=2,
            base_backbone=base_bkb,
        )
        == base_hash
    )
    assert (
        compute_backbone_weights_hash(
            "dinov3",
            None,
            backbone_checkpoint_path=str(ckpt_path),
            to_layer=1,
            base_backbone=base_bkb,
        )
        == base_hash
    )

    # Full-backbone caching (to_layer=0)
    #  includes the modified last block, so it must miss.
    full_hash = compute_backbone_weights_hash(
        "dinov3",
        None,
        backbone_checkpoint_path=str(ckpt_path),
        to_layer=0,
        base_backbone=base_bkb,
    )
    assert full_hash != base_hash
    assert full_hash.startswith("prefix:")


def test_prefix_aware_cache_hash_head_only_and_tail_invariance(tmp_path: Path):
    torch.manual_seed(0)
    base_bkb = build_backbone("dinov3")
    torch.manual_seed(0)
    src_params = _make_dinov3_params(start_unfreezed=0)
    src_model = build_pipeline_model(torch.device("cpu"), src_params, cache_to_layer=0)

    # Head-only change should still reuse the base hash even at to_layer=0.
    with torch.no_grad():
        for param in src_model.branches.parameters():
            param.add_(0.5)

    head_only_ckpt = tmp_path / "head_only.pth"
    torch.save(
        {
            "model_params": src_params.to_dict(),
            "model_state_dict": src_model.state_dict(),
        },
        head_only_ckpt,
    )
    base_hash = compute_backbone_weights_hash("dinov3", None)
    assert (
        compute_backbone_weights_hash(
            "dinov3",
            None,
            backbone_checkpoint_path=str(head_only_ckpt),
            to_layer=0,
            base_backbone=base_bkb,
        )
        == base_hash
    )

    # Modify block[-2] (in to_layer=1 prefix) and save ckpt_a; then modify block[-1]
    # and head (outside to_layer=1 prefix) and save ckpt_b.
    with torch.no_grad():
        for param in src_model.backbone.get_trainable_blocks()[-2].parameters():
            param.add_(0.1)
    ckpt_a = tmp_path / "ckpt_a.pth"
    torch.save({"model_state_dict": src_model.state_dict()}, ckpt_a)

    with torch.no_grad():
        for param in src_model.backbone.get_trainable_blocks()[-1].parameters():
            param.add_(0.3)
        for param in src_model.branches.parameters():
            param.add_(0.7)
    ckpt_b = tmp_path / "ckpt_b.pth"
    torch.save({"model_state_dict": src_model.state_dict()}, ckpt_b)

    hash_a = compute_backbone_weights_hash(
        "dinov3",
        None,
        backbone_checkpoint_path=str(ckpt_a),
        to_layer=1,
        base_backbone=base_bkb,
    )
    hash_b = compute_backbone_weights_hash(
        "dinov3",
        None,
        backbone_checkpoint_path=str(ckpt_b),
        to_layer=1,
        base_backbone=base_bkb,
    )
    assert hash_a.startswith("prefix:")
    assert hash_a == hash_b
