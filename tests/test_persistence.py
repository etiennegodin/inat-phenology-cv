import torch

from plant_pheno.config import DinoV3Params, ModelParams, OptimizerParams
from plant_pheno.core import build_pipeline_model
from plant_pheno.train.checkpoint import Checkpoint, CheckpointSaver
from plant_pheno.train.factory import (
    build_pipeline_optimizer,
)
from plant_pheno.train.metrics import EpochMetrics


def create_dummy_model():
    device = torch.device("cpu")
    model_params = ModelParams(
        backbone="efficientnet",
        dinov3=DinoV3Params(),
        head_neurons=32,
        head_outputs=3,
        head_dropout_prob=0.1,
        attention_neurons=16,
        attention_dropout_prob=0.1,
    )
    return build_pipeline_model(device, model_params)


def create_dummy_metrics() -> EpochMetrics:
    return EpochMetrics(
        roc_auc_macro=0.88,
        pr_auc_macro=0.75,
        pr_norm_excess_macro=0.30,
        f1_macro_best=0.80,
        f1_macro_05=0.78,
        f1_micro_05=0.79,
        f1_weighted_05=0.79,
        exact_match_ratio=0.60,
        hamming_loss=0.15,
        val_loss=0.42,
        roc_auc={"c1": 0.88},
        pr_auc={"c1": 0.75},
        pr_norm_excess={"c1": 0.30},
        best_thresh={"c1": 0.5},
        best_f1={"c1": 0.80},
        best_prec={"c1": 0.82},
        best_recall={"c1": 0.78},
        f1_05={"c1": 0.78},
        precision_05={"c1": 0.80},
        recall_05={"c1": 0.76},
        support_pos={"c1": 50},
        support_neg={"c1": 50},
    )


def test_save_and_load_full_checkpoint(tmp_path):
    model = create_dummy_model()
    optimizer = build_pipeline_optimizer(model, OptimizerParams())
    metrics = create_dummy_metrics()

    ckpt = Checkpoint(model=model, optimizer=optimizer, eval_metrics=metrics)

    ckpt_dir = str(tmp_path)
    ckpt.save(ckpt_dir, epoch=2, save_optimizer=True)

    # Reload checkpoint
    reloaded_ckpt = Checkpoint.from_file(
        checkpoint_path=ckpt_dir,
        model=model,
        optimizer=optimizer,
    )

    assert reloaded_ckpt.model is not None
    assert reloaded_ckpt.optimizer is not None
    assert isinstance(reloaded_ckpt.eval_metrics, EpochMetrics)
    assert reloaded_ckpt.eval_metrics.val_loss == 0.42
    assert reloaded_ckpt.eval_metrics.roc_auc_macro == 0.88


def test_save_and_load_checkpoint_no_optimizer(tmp_path):
    model = create_dummy_model()
    metrics = create_dummy_metrics()

    ckpt = Checkpoint(model=model, optimizer=None, eval_metrics=metrics)

    ckpt_dir = str(tmp_path)
    ckpt.save(ckpt_dir, epoch=2)

    # Reload checkpoint without passing optimizer
    reloaded_ckpt = Checkpoint.from_file(
        checkpoint_path=ckpt_dir,
        model=model,
    )

    assert reloaded_ckpt.model is not None
    assert reloaded_ckpt.optimizer is None
    assert isinstance(reloaded_ckpt.eval_metrics, EpochMetrics)
    assert reloaded_ckpt.eval_metrics.val_loss == 0.42


def test_save_and_load_checkpoint_no_metrics(tmp_path):
    model = create_dummy_model()
    optimizer = build_pipeline_optimizer(model, OptimizerParams())

    ckpt = Checkpoint(model=model, optimizer=optimizer, eval_metrics=None)

    ckpt_dir = str(tmp_path)
    ckpt.save(ckpt_dir, epoch=2, save_optimizer=True)

    # Reload checkpoint
    reloaded_ckpt = Checkpoint.from_file(
        checkpoint_path=ckpt_dir,
        model=model,
        optimizer=optimizer,
    )

    assert reloaded_ckpt.model is not None
    assert reloaded_ckpt.optimizer is not None
    assert reloaded_ckpt.eval_metrics is None


def test_save_and_load_dict_metrics(tmp_path):
    model = create_dummy_model()
    dict_metrics = {"val_loss": 0.42, "roc_auc_macro": 0.88}

    ckpt = Checkpoint(model=model, optimizer=None, eval_metrics=dict_metrics)

    ckpt_dir = str(tmp_path)
    ckpt.save(ckpt_dir, epoch=2)

    reloaded_ckpt = Checkpoint.from_file(
        checkpoint_path=ckpt_dir,
        model=model,
    )

    assert reloaded_ckpt.eval_metrics == dict_metrics


def test_checkpoint_from_file_instantiates_model(tmp_path):
    model = create_dummy_model()
    ckpt = Checkpoint(model=model, optimizer=None, eval_metrics=None)

    ckpt_dir = str(tmp_path)
    ckpt.save(ckpt_dir, epoch=1)

    # Reload checkpoint without passing pre-instantiated model
    reloaded_ckpt = Checkpoint.from_file(
        checkpoint_path=ckpt_dir,
    )

    assert reloaded_ckpt.model is not None
    assert hasattr(reloaded_ckpt.model, "backbone")
    assert isinstance(reloaded_ckpt.model.params.dinov3, DinoV3Params)


def test_checkpoint_to_dict(tmp_path):
    model = create_dummy_model()
    optimizer = build_pipeline_optimizer(model, OptimizerParams())
    metrics = create_dummy_metrics()

    ckpt = Checkpoint(model=model, optimizer=optimizer, eval_metrics=metrics)
    d_no_opt = ckpt.to_dict(save_optimizer=False)
    assert "model_state_dict" in d_no_opt
    assert "model_params" in d_no_opt
    assert "eval_metrics" in d_no_opt
    assert "optimizer_state_dict" not in d_no_opt

    d_with_opt = ckpt.to_dict(save_optimizer=True)
    assert "optimizer_state_dict" in d_with_opt


def test_checkpoint_saver_async(tmp_path):
    model = create_dummy_model()
    optimizer = build_pipeline_optimizer(model, OptimizerParams())
    metrics = create_dummy_metrics()

    ckpt = Checkpoint(model=model, optimizer=optimizer, eval_metrics=metrics)
    saver = CheckpointSaver()
    ckpt_dir = str(tmp_path)

    saver.save(
        checkpoint=ckpt,
        checkpoint_path=ckpt_dir,
        epoch=1,
        save_optimizer=False,
        async_transfer=True,
    )
    saver.wait()

    reloaded = Checkpoint.from_file(ckpt_dir, model=model)
    assert reloaded.model is not None
    assert reloaded.eval_metrics.val_loss == 0.42


def test_checkpoint_size_reduction(tmp_path):
    model = create_dummy_model()
    optimizer = build_pipeline_optimizer(model, OptimizerParams())
    # Perform a dummy step so optimizer populates state dict
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    optimizer.step()

    metrics = create_dummy_metrics()
    ckpt = Checkpoint(model=model, optimizer=optimizer, eval_metrics=metrics)

    dir_opt = tmp_path / "with_opt"
    dir_no_opt = tmp_path / "no_opt"

    ckpt.save(str(dir_opt), epoch=1, save_optimizer=True)
    ckpt.save(str(dir_no_opt), epoch=1, save_optimizer=False)

    files_opt = list(dir_opt.glob("*.pth"))
    files_no_opt = list(dir_no_opt.glob("*.pth"))

    assert len(files_opt) == 1
    assert len(files_no_opt) == 1

    size_opt = files_opt[0].stat().st_size
    size_no_opt = files_no_opt[0].stat().st_size

    assert size_no_opt < size_opt


def test_checkpoint_from_file_ignores_missing_backbone_checkpoint_path(tmp_path):
    model = create_dummy_model()
    ckpt_dict = Checkpoint(model=model, optimizer=None, eval_metrics=None).to_dict()
    ckpt_dict["model_params"]["backbone_checkpoint_path"] = "/content/data/backbone.pth"
    ckpt_dict["model_params"]["warm_start_head"] = True

    run_id = "test_run"
    torch.save(ckpt_dict, tmp_path / f"{run_id}.pth")

    reloaded = Checkpoint.from_file(
        checkpoint_path=str(tmp_path),
        run_id=run_id,
        device=torch.device("cpu"),
    )

    assert reloaded.model.params.backbone_checkpoint_path is None
    assert reloaded.model.params.warm_start_head is False
