from __future__ import annotations

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from plant_pheno.config import CONFIG_DIR
from plant_pheno.infra import mlflow_helpers
from plant_pheno.infra.mlflow_helpers import (
    resolve_mlflow_experiment,
    resolve_resume_run,
)


def compose_config(*overrides: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def test_resolve_mlflow_experiment():
    cfg = compose_config("command=train", "model.backbone=dinov3")
    experiment = resolve_mlflow_experiment(cfg)
    assert experiment.name == "dinov3_mil_pooling_train"


def test_resolve_mlflow_experiment_test():
    cfg = compose_config("command=train", "model.backbone=dinov3", "test=True")
    experiment = resolve_mlflow_experiment(cfg)
    assert experiment.name == "dinov3_mil_pooling_train_test"


def test_resolve_resume_run_requires_name():
    with pytest.raises(ValueError):
        resolve_resume_run("123")


def test_resolve_resume_run_returns_run_id(monkeypatch):
    def fake_search_runs(**kwargs):
        assert kwargs == {
            "experiment_ids": ["123"],
            "filter_string": "tags.mlflow.runName = 'baseline'",
            "output_format": "pandas",
        }
        return pd.DataFrame([{"run_id": "run-abc"}])

    monkeypatch.setattr(mlflow_helpers.mlflow, "search_runs", fake_search_runs)

    assert mlflow_helpers.resolve_resume_run("123", "baseline") == "run-abc"


def test_resolve_resume_run_can_search_all_experiments(monkeypatch):
    def fake_search_runs(**kwargs):
        assert kwargs == {
            "filter_string": "tags.mlflow.runName = 'baseline'",
            "output_format": "pandas",
            "search_all_experiments": True,
        }
        return pd.DataFrame([{"run_id": "run-abc"}])

    monkeypatch.setattr(mlflow_helpers.mlflow, "search_runs", fake_search_runs)

    assert mlflow_helpers.resolve_resume_run(None, "baseline") == "run-abc"


def test_resolve_resume_run_raises_when_no_run_matches(monkeypatch):
    monkeypatch.setattr(
        mlflow_helpers.mlflow,
        "search_runs",
        lambda **kwargs: pd.DataFrame(),
    )

    with pytest.raises(ValueError):
        mlflow_helpers.resolve_resume_run("123", "missing")


def test_run_training_logs_backbone_group_lrs_without_collision(monkeypatch):
    from types import SimpleNamespace

    import torch

    from plant_pheno.config import (
        ModelParams,
        OptimizerParams,
        SchedulerParams,
        TrainingParams,
    )
    from plant_pheno.train import runner

    logged_params: dict[str, str] = {}

    def fake_log_params(params: dict):
        for key, value in params.items():
            str_val = str(value)
            if key in logged_params and logged_params[key] != str_val:
                raise AssertionError(
                    f"Duplicate param {key!r} with differing values: "
                    f"{logged_params[key]!r} vs {str_val!r}"
                )
            logged_params[key] = str_val

    monkeypatch.setattr(runner.mlflow, "active_run", lambda: True)
    monkeypatch.setattr(runner.mlflow, "log_params", fake_log_params)
    monkeypatch.setattr(runner.mlflow, "log_dict", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner, "log_experiment_metadata", lambda **_kwargs: None)
    monkeypatch.setattr(runner, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        runner,
        "build_pipeline_model",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )

    param_a = torch.nn.Parameter(torch.zeros(2))
    param_b = torch.nn.Parameter(torch.zeros(2))
    optim_params = OptimizerParams(base_lr=1e-4)

    def fake_build_optimizer(_model, params, backbone_decay=0.9):
        return torch.optim.Adam(
            [
                {"name": "backbone", "params": [param_a], "lr": params.backbone_lr},
                {
                    "name": "backbone_block_10",
                    "params": [param_b],
                    "lr": params.backbone_lr * backbone_decay,
                },
            ]
        )

    monkeypatch.setattr(runner, "build_pipeline_optimizer", fake_build_optimizer)
    monkeypatch.setattr(runner.workflow, "execute", lambda **_kwargs: None)

    data = SimpleNamespace(
        datasets=[SimpleNamespace(), SimpleNamespace()],
        train_loader=[],
        val_loader=[],
        criterion=None,
        pos_ratios=[0.5],
    )
    cfg = SimpleNamespace(paths_params=SimpleNamespace(checkpoint_path="checkpoint.pt"))
    runner.run_training(
        configs=cfg,
        model_params=ModelParams(backbone="dinov3"),
        optim_params=optim_params,
        scheduler_params=SchedulerParams(),
        training_params=TrainingParams(
            epochs=1,
            stopping_patience=1,
            unfreeze=False,
            unfreezing_patience=1,
            unfreezing_cooldown=0,
            starting_block=0,
            max_stages=1,
            block_per_stage=1,
            best_objective=0.0,
        ),
        data=data,
    )

    assert logged_params["backbone_lr"] == str(1e-5)
    assert logged_params["backbone_group_lr"] == str(1e-5)
    assert logged_params["backbone_block_10_group_lr"] == str(1e-5 * 0.9)
