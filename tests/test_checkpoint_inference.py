from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from plant_pheno.app import (
    AppSettings,
    ModelSpec,
    create_app,
    list_configured_models,
    load_settings,
)
from plant_pheno.config import CLASS_ORDER, InferenceParams
from plant_pheno.inference.calibration import CalibrationParams
from plant_pheno.inference.checkpoint_model import (
    ModelLoadError,
    resolve_checkpoint_and_calibration,
)


def test_calibration_params_json_roundtrip_and_apply(tmp_path: Path):
    cal = CalibrationParams(
        scales=np.array([2.0, 0.5, 1.0]),
        biases=np.array([-0.5, 0.25, 0.0]),
        thresholds=np.array([0.4, 0.6, 0.5]),
        method="platt",
    )
    out_path = cal.to_json(tmp_path / "calibration.json")
    loaded = CalibrationParams.from_json(out_path)

    assert loaded.method == "platt"
    assert np.allclose(loaded.scales, cal.scales)
    assert np.allclose(loaded.biases, cal.biases)
    assert np.allclose(loaded.thresholds, cal.thresholds)

    logits = np.array([[0.25, 0.5, -0.2]], dtype=np.float32)
    probs, preds = loaded.apply(logits)
    expected_z = np.array([[2.0 * 0.25 - 0.5, 0.5 * 0.5 + 0.25, -0.2]])
    expected_probs = 1.0 / (1.0 + np.exp(-expected_z))
    assert np.allclose(probs, expected_probs, atol=1e-6)
    assert preds.tolist() == [[1, 1, 0]]


def test_calibration_params_rejects_missing_class(tmp_path: Path):
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps({"classes": {CLASS_ORDER[0]: {"threshold": 0.5}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing class"):
        CalibrationParams.from_json(bad_path)


def test_resolve_prefers_local_checkpoint_and_discovers_sibling_calibration(
    tmp_path: Path,
):
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"fake-ckpt")
    cal = tmp_path / "calibration.json"
    cal.write_text("{}", encoding="utf-8")

    resolved_ckpt, resolved_cal, uri = resolve_checkpoint_and_calibration(
        checkpoint_path=ckpt,
        hf_repo_id="user/should-not-be-called",
        hf_filename="remote.pth",
    )

    assert resolved_ckpt == ckpt
    assert resolved_cal == cal
    assert uri == f"file://{ckpt.resolve()}"


def test_resolve_prefers_stem_matched_calibration_over_generic_sibling(tmp_path: Path):
    ckpt = tmp_path / "13a2c0e3.pth"
    ckpt.write_bytes(b"fake-ckpt")
    generic_cal = tmp_path / "calibration.json"
    generic_cal.write_text("{}", encoding="utf-8")
    stem_cal = tmp_path / "13a2c0e3.calibration.json"
    stem_cal.write_text("{}", encoding="utf-8")

    resolved_ckpt, resolved_cal, _ = resolve_checkpoint_and_calibration(
        checkpoint_path=ckpt,
    )

    assert resolved_ckpt == ckpt
    assert resolved_cal == stem_cal


def test_resolve_falls_back_to_hf_hub_and_handles_missing_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    remote_ckpt = tmp_path / "hf_cached.pth"
    remote_ckpt.write_bytes(b"remote-weights")

    class FakeEntryNotFoundError(Exception):
        pass

    calls: list[tuple[str, str]] = []

    def fake_hf_hub_download(repo_id, filename, revision=None, token=None):
        calls.append((repo_id, filename))
        if filename == "calibration.json":
            raise FakeEntryNotFoundError("not uploaded yet")
        return str(remote_ckpt)

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = fake_hf_hub_download  # type: ignore[attr-defined]
    fake_errors = ModuleType("huggingface_hub.errors")
    fake_errors.EntryNotFoundError = FakeEntryNotFoundError  # type: ignore[attr-defined]
    fake_errors.RemoteEntryNotFoundError = FakeEntryNotFoundError  # type: ignore[attr-defined]
    fake_errors.LocalEntryNotFoundError = FakeEntryNotFoundError  # type: ignore[attr-defined]
    fake_errors.HfHubHTTPError = FakeEntryNotFoundError  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", fake_errors)

    ckpt, cal, uri = resolve_checkpoint_and_calibration(
        checkpoint_path=tmp_path / "does_not_exist.pth",
        hf_repo_id="etiennegodin/plant-phenology-bioclip2",
        hf_filename="model.pth",
        hf_calibration_filename="calibration.json",
    )

    assert ckpt == remote_ckpt
    assert cal is None
    assert uri == "hf://etiennegodin/plant-phenology-bioclip2/model.pth"
    assert calls == [
        ("etiennegodin/plant-phenology-bioclip2", "model.pth"),
        ("etiennegodin/plant-phenology-bioclip2", "calibration.json"),
    ]


def test_resolve_raises_when_neither_local_nor_hf_available(tmp_path: Path):
    with pytest.raises(ModelLoadError):
        resolve_checkpoint_and_calibration(
            checkpoint_path=tmp_path / "missing.pth",
        )


def test_load_settings_parses_hf_and_multi_model_json(tmp_path: Path):
    settings = load_settings(
        {
            "INAT_APP_MODEL_NAME": "plant_pheno_bioclip2",
            "INAT_APP_MODEL_VERSION": "2",
            "INAT_APP_CHECKPOINT_PATH": str(tmp_path / "bio.pth"),
            "INAT_APP_HF_REPO_ID": "etiennegodin/plant-phenology-bioclip2",
            "INAT_APP_HF_FILENAME": "model.pth",
            "INAT_APP_DB_PATH": str(tmp_path / "serving.duckdb"),
            "INAT_APP_PHOTO_CACHE_DIR": str(tmp_path / "photos"),
        }
    )

    assert len(settings.model_specs) == 1
    spec = settings.model_specs[0]
    assert spec.name == "plant_pheno_bioclip2"
    assert spec.version == 2
    assert spec.checkpoint_path == str(tmp_path / "bio.pth")
    assert spec.hf_repo_id == "etiennegodin/plant-phenology-bioclip2"
    assert spec.hf_filename == "model.pth"
    assert spec.hf_calibration_filename == "calibration.json"

    models = list_configured_models(
        (
            ModelSpec(
                name="plant_pheno_bioclip2",
                version=2,
                description="BioCLIP 2",
                hf_repo_id="etiennegodin/plant-phenology-bioclip2",
            ),
            ModelSpec(
                name="plant_pheno_dinov3",
                version=1,
                description="DINOv3",
                hf_repo_id="etiennegodin/plant-phenology-dinov3",
            ),
        )
    )
    assert [m.name for m in models] == ["plant_pheno_bioclip2", "plant_pheno_dinov3"]
    assert models[0].hf_repo_id == "etiennegodin/plant-phenology-bioclip2"
    assert (
        models[0].hf_url
        == "https://huggingface.co/etiennegodin/plant-phenology-bioclip2"
    )


def test_predict_endpoint_maps_model_load_error_to_404(tmp_path: Path):
    class FailingPipeline:
        def __init__(self) -> None:
            self.predictor = SimpleNamespace(
                model_name="missing-model",
                model_version=1,
                model_uri="hf://missing/model.pth",
                class_thresholds=np.array([0.5, 0.5, 0.5]),
            )

        def execute(self, _url, _params):
            raise ModelLoadError("Checkpoint not found on Hub")

    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    settings = AppSettings(
        inference_params=InferenceParams(
            model_name="missing-model",
            model_version=1,
            db_path=str(tmp_path / "inference.duckdb"),
            photo_target_dir=str(photo_dir),
            sql_dir="queries",
        ),
        photo_cache_dir=photo_dir,
        model_specs=(ModelSpec(name="missing-model", version=1),),
    )
    app = create_app(settings=settings, pipeline=FailingPipeline())

    with TestClient(app) as client:
        resp = client.post(
            "/api/predict",
            json={"url": "https://www.inaturalist.org/observations/42"},
        )
        models_resp = client.get("/api/models")

    assert resp.status_code == 404
    assert "Checkpoint not found" in resp.json()["detail"]
    assert models_resp.status_code == 200
    assert models_resp.json()["models"][0]["name"] == "missing-model"


def test_checkpoint_inference_model_to_updates_device():
    import torch

    from plant_pheno.inference.checkpoint_model import CheckpointInferenceModel

    moved: list[torch.device] = []

    class DummyModule:
        def to(self, *, device: torch.device):
            moved.append(device)
            return self

    wrapper = CheckpointInferenceModel.__new__(CheckpointInferenceModel)
    wrapper.model = DummyModule()  # type: ignore[assignment]
    wrapper.device = torch.device("cpu")

    returned = wrapper.to("cpu")

    assert returned is wrapper
    assert wrapper.device == torch.device("cpu")
    assert moved == [torch.device("cpu")]
