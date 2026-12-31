import numpy as np
import pytest
import torch
import torch.nn as nn

from plant_pheno.train import metrics
from plant_pheno.train.metrics import (
    compute_attention_values,
    compute_batch_attention_entropy,
    compute_metrics,
    find_optimal_threshold,
    generate_metric_plots,
)


def test_compute_attention_metrics():
    w1 = np.array([0.8, 0.2])
    w2 = np.array([0.33, 0.33, 0.34])
    w3 = np.array([1.0])

    res = compute_attention_values([w1, w2, w3])
    assert "img_count" in res
    assert "entropy" in res
    assert res["img_count"] == [2, 3]
    assert res["entropy"] == [
        np.float64(0.7219280948844771),
        np.float64(0.9999092749813393),
    ]


def test_compute_batch_attention_entropy_matches_legacy():
    w1 = torch.tensor([[0.8], [0.2]], dtype=torch.float32)
    w2 = torch.tensor([[0.33], [0.33], [0.34]], dtype=torch.float32)
    w3 = torch.tensor([[1.0]], dtype=torch.float32)
    packed = torch.cat([w1, w2, w3], dim=0)

    legacy = compute_attention_values([w1, w2, w3])
    fast = compute_batch_attention_entropy({"Flowering": packed}, [2, 3, 1])

    counts_arr, ent_arr = fast["Flowering"]
    assert counts_arr.tolist() == legacy["img_count"]
    assert np.allclose(ent_arr, legacy["entropy"], atol=1e-5)

    # Cross-attention packed tensor: B=2, C=3, max_tokens=4 (num_patches=2, imgs=[2, 1])
    attn = torch.zeros((2, 3, 4), dtype=torch.float32)
    attn[0, :, :4] = torch.tensor([0.25, 0.25, 0.25, 0.25])
    attn[1, :, :2] = torch.tensor([0.8, 0.2])
    ca_fast = compute_batch_attention_entropy(attn, [2, 1])
    counts_ca, ent_ca = ca_fast["Flowering"]
    assert counts_ca.tolist() == [4, 2]
    assert np.allclose(ent_ca, [1.0, 0.72192809], atol=1e-5)


def test_find_optimal_threshold():
    labels = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    preds_raw = np.array([0.9, 0.85, 0.7, 0.2, 0.1, 0.4, 0.65, 0.3])

    best_thresh, max_f1, prec, recall, threshs, f1s = find_optimal_threshold(
        labels, preds_raw
    )
    assert 0.4 <= best_thresh <= 0.7
    assert max_f1 == pytest.approx(1.0)
    assert prec == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)


def test_compute_metrics():
    np.random.seed(42)
    N = 50
    C = 3

    all_labels = np.random.randint(0, 2, size=(N, C))
    all_preds_raw = np.clip(
        all_labels * 0.7 + np.random.uniform(0, 0.3, size=(N, C)), 0.01, 0.99
    )
    pos_ratios = [0.5, 0.5, 0.5]

    metrics = compute_metrics(
        all_preds_raw, all_labels, pos_ratios=pos_ratios, prefix="val"
    )

    assert 0.0 <= metrics.roc_auc_macro <= 1.0
    assert 0.0 <= metrics.pr_auc_macro <= 1.0
    assert metrics.f1_macro_fixed is None
    assert metrics.fixed_thresh is None


def test_compute_metrics_with_fixed_thresholds():
    all_labels = np.array(
        [
            [1, 0, 1],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    all_preds_raw = np.array(
        [
            [0.8, 0.2, 0.35],
            [0.7, 0.6, 0.10],
            [0.2, 0.55, 0.20],
            [0.1, 0.1, 0.40],
        ],
        dtype=np.float64,
    )
    fixed = {"Flowering": 0.45, "Fruiting": 0.50, "Flower_Budding": 0.30}

    res = compute_metrics(
        all_preds_raw,
        all_labels,
        pos_ratios=[0.5, 0.5, 0.5],
        prefix="test",
        fixed_thresholds=fixed,
    )

    assert res.f1_macro_fixed == pytest.approx(1.0)
    assert res.fixed_thresh == fixed
    assert res.fixed_f1 == {"Flowering": 1.0, "Fruiting": 1.0, "Flower_Budding": 1.0}
    scalars = res.scalar_dict()
    assert scalars["test/f1_macro_fixed"] == pytest.approx(1.0)
    assert scalars["test/fixed_f1/flower_budding"] == pytest.approx(1.0)

    # Sequence form matches mapping form
    res_seq = compute_metrics(
        all_preds_raw,
        all_labels,
        pos_ratios=[0.5, 0.5, 0.5],
        prefix="test",
        fixed_thresholds=[0.45, 0.50, 0.30],
    )
    assert res_seq.f1_macro_fixed == pytest.approx(res.f1_macro_fixed)


def test_generate_metric_plots():
    N = 30
    C = 3
    all_labels = np.random.randint(0, 2, size=(N, C))
    all_preds_raw = np.random.uniform(0.1, 0.9, size=(N, C))
    pos_ratios = [0.5, 0.5, 0.5]

    metrics = compute_metrics(
        all_preds_raw, all_labels, pos_ratios=pos_ratios, prefix="val"
    )
    figures = generate_metric_plots(all_preds_raw, all_labels, metrics.best_thresh)

    assert "roc_curves" in figures
    assert "pr_curves" in figures
    assert "threshold_f1" in figures
    assert "confusion_matrices" in figures


def test_log_experiment_metadata_supports_branchless_model(monkeypatch):
    class BranchlessModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(2, 2, bias=False)
            self.attention = nn.Linear(2, 1, bias=False)
            self.classifier = nn.Linear(1, 1, bias=True)
            self.backbone.weight.requires_grad_(False)

        def get_attention_params(self):
            return self.attention.parameters()

        def get_head_params(self):
            return self.classifier.parameters()

    logged_params = []
    logged_dicts = []
    monkeypatch.setattr(metrics.mlflow, "active_run", lambda: object())
    monkeypatch.setattr(metrics.mlflow, "log_params", logged_params.append)
    monkeypatch.setattr(
        metrics.mlflow, "log_dict", lambda data, name: logged_dicts.append((data, name))
    )

    metrics.log_experiment_metadata(BranchlessModel(), object(), object())

    model_summary = logged_params[0]
    assert model_summary["total"] == {
        "total_params": 8,
        "trainable_params": 4,
        "frozen_params": 4,
        "trainable_percent": 50.0,
    }
    assert model_summary["attention_architecture"] == {
        "params": 2,
        "trainable_params": 2,
        "frozen_params": 0,
        "trainable_percent": 100.0,
    }
    assert model_summary["classifier_architecture"] == {
        "params": 2,
        "trainable_params": 2,
        "frozen_params": 0,
        "trainable_percent": 100.0,
    }
    assert len(logged_dicts) == 2
    assert logged_dicts[0] == (model_summary, "model_summary.json")
    assert logged_dicts[1] == ({"train": {}, "val": {}}, "dataset_summary.json")
