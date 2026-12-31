from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import torch
from torch import nn

from plant_pheno import evaluation
from plant_pheno.config import CLASS_ORDER, DatasetParams, EvalParams
from plant_pheno.data import (
    get_model_evaluations,
    log_model_evaluation,
    save_eval_predictions,
)
from plant_pheno.train.workflow import EvalForwardOutput, evaluate, run_eval_forward


class _DummyEvalModel(nn.Module):
    """Minimal deterministic model matching PhenologyModel's packed forward."""

    def __init__(self, logits_per_obs: torch.Tensor):
        super().__init__()
        self._logits = logits_per_obs
        self.used_cached = False
        self.backbone = SimpleNamespace(get_transforms=lambda: (None, None))
        self._cursor = 0

    def _next_batch(self, image_counts: list[int]):
        batch_size = len(image_counts)
        logits = self._logits[self._cursor : self._cursor + batch_size]
        self._cursor += batch_size
        total_images = sum(image_counts)
        weights = {c: torch.ones(total_images, 1) for c in CLASS_ORDER}
        return logits, weights

    def forward(self, inputs, image_counts, return_packed_weights=True):
        self.used_cached = False
        return self._next_batch(image_counts)

    def forward_from_embeddings(self, inputs, image_counts, return_packed_weights=True):
        self.used_cached = True
        return self._next_batch(image_counts)


def _make_dummy_loader():
    # Two batches: batch 0 has 2 obs (sizes 2, 1); batch 1 has 2 obs (sizes 3, 1)
    batch0 = (
        [torch.zeros(2, 3, 4, 4), torch.zeros(1, 3, 4, 4)],
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
        [101, 102],
    )
    batch1 = (
        [torch.zeros(3, 3, 4, 4), torch.zeros(1, 3, 4, 4)],
        torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        [103, 104],
    )
    return [batch0, batch1]


def test_run_eval_forward_and_evaluate_outputs():
    raw_logits = torch.tensor(
        [
            [2.0, -1.5, -2.0],
            [-1.0, 1.5, 0.8],
            [1.2, 2.1, -0.7],
            [-2.2, -1.0, 1.9],
        ],
        dtype=torch.float32,
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    device = torch.device("cpu")

    model = _DummyEvalModel(raw_logits)
    fwd = run_eval_forward(
        model=model,
        dataloader=_make_dummy_loader(),
        criterion=criterion,
        device=device,
        epoch=0,
        use_cached=True,
    )

    assert isinstance(fwd, EvalForwardOutput)
    assert model.used_cached is True
    assert fwd.obs_ids == [101, 102, 103, 104]
    assert fwd.num_photos.tolist() == [2, 1, 3, 1]
    assert np.allclose(fwd.logits, raw_logits.numpy(), atol=1e-6)
    assert np.allclose(fwd.probs, torch.sigmoid(raw_logits).numpy(), atol=1e-6)

    # evaluate() must preserve its 3-tuple return signature and forward use_cached
    model2 = _DummyEvalModel(raw_logits)
    metrics, step_prof, metrics_prof = evaluate(
        model=model2,
        dataloader=_make_dummy_loader(),
        criterion=criterion,
        device=device,
        epoch=0,
        pos_ratios=[0.5, 0.5, 0.5],
        use_cached=True,
    )
    assert model2.used_cached is True
    assert metrics.val_loss == fwd.val_loss
    assert 0.0 <= metrics.pr_auc_macro <= 1.0
    assert step_prof.compute_time >= 0.0
    assert metrics_prof.compute_metrics_time >= 0.0


def test_save_eval_predictions_and_duckdb_migration(tmp_path: Path):
    db_path = tmp_path / "model_evaluations.duckdb"
    # Simulate an older DB created before predictions_path existed
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            CREATE TABLE model_evaluations (
                eval_id VARCHAR PRIMARY KEY,
                timestamp TIMESTAMP,
                model_name VARCHAR,
                model_version VARCHAR,
                run_id VARCHAR,
                split VARCHAR,
                dataset_file VARCHAR,
                dataset_path VARCHAR,
                dataset_table VARCHAR,
                seed INTEGER,
                is_test_mode BOOLEAN,
                roc_auc_macro DOUBLE,
                pr_auc_macro DOUBLE,
                pr_norm_excess_macro DOUBLE,
                f1_macro_best DOUBLE,
                f1_macro_05 DOUBLE,
                f1_micro_05 DOUBLE,
                f1_weighted_05 DOUBLE,
                exact_match_ratio DOUBLE,
                hamming_loss DOUBLE,
                val_loss DOUBLE,
                per_class_metrics_json VARCHAR
            )
            """
        )

    eval_id = "11111111-2222-3333-4444-555555555555"
    preds_path = tmp_path / "eval_predictions" / "test_preds.parquet"
    logits = np.array([[1.0, -2.0, 0.5], [-0.5, 2.0, -1.0]], dtype=np.float32)
    probs = 1.0 / (1.0 + np.exp(-logits))
    labels = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    written = save_eval_predictions(
        output_path=preds_path,
        eval_id=eval_id,
        obs_ids=[10, 20],
        num_photos=[2, 1],
        labels=labels,
        logits=logits,
        probs=probs,
        idx_col="gbifID",
    )
    assert written == preds_path
    df = pd.read_parquet(preds_path)
    assert list(df["eval_id"]) == [eval_id, eval_id]
    assert list(df["gbifID"]) == [10, 20]
    assert list(df["num_photos"]) == [2, 1]
    for i, c in enumerate(CLASS_ORDER):
        assert np.allclose(df[f"y_true_{c}"].to_numpy(), labels[:, i])
        assert np.allclose(df[f"y_logit_{c}"].to_numpy(), logits[:, i])
        assert np.allclose(df[f"y_prob_{c}"].to_numpy(), probs[:, i])

    returned_id = log_model_evaluation(
        eval_db_path=db_path,
        model_name="plant_pheno_bioclip2",
        model_version=2,
        run_id="abcdef123456",
        split="test_species",
        dataset_path="/content/data/test_species.parquet",
        dataset_table="test_species",
        seed=42,
        is_test_mode=False,
        metrics={"roc_auc_macro": 0.9, "pr_auc_macro": 0.8},
        eval_id=eval_id,
        predictions_path="eval_predictions/test_preds.parquet",
    )
    assert returned_id == eval_id

    evals_df = get_model_evaluations(db_path)
    assert len(evals_df) == 1
    assert evals_df.loc[0, "eval_id"] == eval_id
    assert evals_df.loc[0, "predictions_path"] == "eval_predictions/test_preds.parquet"


def test_evaluation_execute_save_flags(tmp_path: Path, monkeypatch):
    raw_logits = torch.tensor(
        [
            [2.0, -1.5, -2.0],
            [-1.0, 1.5, 0.8],
            [1.2, 2.1, -0.7],
            [-2.2, -1.0, 1.9],
        ],
        dtype=torch.float32,
    )
    fake_pipeline = SimpleNamespace(
        loader=_make_dummy_loader(),
        criterion=nn.BCEWithLogitsLoss(reduction="none"),
        pos_ratios=[0.5, 0.5, 0.5],
    )
    monkeypatch.setattr(
        evaluation, "build_eval_data_pipeline", lambda *args, **kwargs: fake_pipeline
    )

    db_path = tmp_path / "model_evaluations.duckdb"
    configs = SimpleNamespace(
        paths_params=SimpleNamespace(
            eval_db_path=str(db_path),
            data_root=str(tmp_path),
        ),
        dataset_params=DatasetParams(idx_col="gbifID"),
        test=False,
    )
    training_params = SimpleNamespace(seed=42)
    device = torch.device("cpu")

    # 1. Default: writes Parquet next to eval_db_path and logs relative path in DuckDB
    evaluation.execute(
        configs=configs,
        model=_DummyEvalModel(raw_logits),
        training_params=training_params,
        eval_params=EvalParams(
            split="test_species",
            model_name="plant_pheno_bioclip2",
            model_version=2,
            run_id="13a2c0e39013484599814efb261dcc52",
        ),
        device=device,
    )
    evals_df = get_model_evaluations(db_path)
    assert len(evals_df) == 1
    rel_path = evals_df.loc[0, "predictions_path"]
    assert rel_path.startswith("eval_predictions/plant_pheno_bioclip2_v2_13a2c0e3_")
    assert (db_path.parent / rel_path).is_file()

    # 2. no_db=True without predictions_dir: side-effect free
    existing_parquets = set((db_path.parent / "eval_predictions").iterdir())
    evaluation.execute(
        configs=configs,
        model=_DummyEvalModel(raw_logits),
        training_params=training_params,
        eval_params=EvalParams(split="test_species", no_db=True),
        device=device,
    )
    assert len(get_model_evaluations(db_path)) == 1
    assert set((db_path.parent / "eval_predictions").iterdir()) == existing_parquets

    # 3. no_db=True with explicit predictions_dir: writes Parquet only
    custom_dir = tmp_path / "custom_preds"
    evaluation.execute(
        configs=configs,
        model=_DummyEvalModel(raw_logits),
        training_params=training_params,
        eval_params=EvalParams(
            split="test_geo_1",
            no_db=True,
            predictions_dir=str(custom_dir),
        ),
        device=device,
    )
    assert len(get_model_evaluations(db_path)) == 1
    assert len(list(custom_dir.glob("*.parquet"))) == 1
