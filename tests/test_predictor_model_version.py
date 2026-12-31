import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from plant_pheno.config import PredictParams
from plant_pheno.inference.checkpoint_model import ModelLoadError
from plant_pheno.inference.predictor import PhenologyPredictor


class _FakeMlflowException(Exception):
    pass


def _make_fake_mlflow(client_cls: Mock, load_model: Mock | None = None) -> ModuleType:
    fake_mlflow = ModuleType("mlflow")
    fake_mlflow.MlflowClient = client_cls  # type: ignore[attr-defined]
    fake_mlflow.MlflowException = _FakeMlflowException  # type: ignore[attr-defined]
    fake_mlflow.set_tracking_uri = Mock()  # type: ignore[attr-defined]
    fake_mlflow.pyfunc = SimpleNamespace(  # type: ignore[attr-defined]
        load_model=load_model or Mock()
    )
    return fake_mlflow


def test_predict_defaults_to_latest_registered_model_version(
    monkeypatch: pytest.MonkeyPatch,
):
    client = Mock()
    client.search_model_versions.return_value = [
        SimpleNamespace(version="10"),
        SimpleNamespace(version="4"),
        SimpleNamespace(version="2"),
    ]
    load_model = Mock()
    fake_mlflow = _make_fake_mlflow(Mock(return_value=client), load_model=load_model)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    predictor = PhenologyPredictor("cv_inat", None, "inference.duckdb")
    predictor._load_model()

    client.search_model_versions.assert_called_once_with(
        "name='cv_inat'",
        max_results=1,
        order_by=["version_number DESC"],
    )
    assert predictor.model_version == 10
    assert predictor.model_uri == "models:/cv_inat/10"
    load_model.assert_called_once_with("models:/cv_inat/10")


def test_predict_preserves_explicit_model_version(monkeypatch: pytest.MonkeyPatch):
    client_cls = Mock()
    fake_mlflow = _make_fake_mlflow(client_cls)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    predictor = PhenologyPredictor("cv_inat", 3, "inference.duckdb")
    predictor._load_model()

    client_cls.assert_not_called()
    assert predictor.model_version == 3
    assert predictor.model_uri == "models:/cv_inat/3"


def test_predict_errors_when_model_has_no_registered_versions(
    monkeypatch: pytest.MonkeyPatch,
):
    client = Mock()
    client.search_model_versions.return_value = []
    fake_mlflow = _make_fake_mlflow(Mock(return_value=client))
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    with pytest.raises(ModelLoadError, match="No registered versions.*cv_inat"):
        PhenologyPredictor("cv_inat", None, "inference.duckdb")._load_model()


def test_predict_config_defaults_to_latest_but_accepts_version_override():
    default_config = PredictParams()
    explicit_config = PredictParams(model_name="cv_inat_v2", model_version=3)

    assert default_config.model_name == "plant_pheno_bioclip2"
    assert default_config.model_version is None
    assert explicit_config.model_name == "cv_inat_v2"
    assert explicit_config.model_version == 3
