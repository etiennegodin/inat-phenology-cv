import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from plant_pheno.config import DinoV3Params, ModelParams
from plant_pheno.core import build_pipeline_model
from plant_pheno.core.pyfunc import PhenologyPyfunc


class DeviceCheckingModel:
    def __init__(self, device):
        self.device = device

    def forward(self, image_bags):
        assert all(images.device == self.device for images in image_bags)
        predictions = torch.tensor([[2.0]])
        weights = {"class": torch.tensor([[[0.4], [0.6]]])}
        return predictions, weights


def test_predict_moves_image_bags_to_model_device():
    pyfunc = PhenologyPyfunc()
    pyfunc.device = torch.device("meta")
    pyfunc.model = DeviceCheckingModel(pyfunc.device)
    pyfunc.class_thresholds = np.array([0.5])
    pyfunc._load_image = lambda _: torch.ones(3, 2, 2)

    predictions, _, _ = pyfunc.predict(
        None,
        pd.DataFrame([{"observation_id": 1, "paths": ["image.jpg"]}]),
    )

    np.testing.assert_array_equal(predictions, np.array([[1]]))


def test_load_context_ignores_missing_backbone_checkpoint_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    params = ModelParams(
        backbone="efficientnet",
        dinov3=DinoV3Params(),
        head_neurons=32,
        head_outputs=1,
        head_dropout_prob=0.1,
        attention_neurons=16,
        attention_dropout_prob=0.1,
    )
    model = build_pipeline_model(torch.device("cpu"), params)

    params_dict = params.to_dict()
    params_dict["backbone_checkpoint_path"] = "/content/data/backbone.pth"
    params_dict["warm_start_head"] = True

    model_params_path = tmp_path / "model_params.json"
    model_params_path.write_text(json.dumps(params_dict), encoding="utf-8")

    thresholds_path = tmp_path / "class_thresholds.json"
    thresholds_path.write_text(json.dumps({"flower": 0.5}), encoding="utf-8")

    state_dict_path = tmp_path / "model_state_dict.pt"
    torch.save(model.state_dict(), state_dict_path)

    context = SimpleNamespace(
        artifacts={
            "model_params": str(model_params_path),
            "class_thresholds": str(thresholds_path),
            "model_state_dict": str(state_dict_path),
        }
    )

    pyfunc = PhenologyPyfunc()
    pyfunc.load_context(context)

    assert pyfunc.model_params.backbone_checkpoint_path is None
    assert pyfunc.model_params.warm_start_head is False


def test_load_context_ignores_legacy_unknown_model_params(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    params = ModelParams(
        backbone="efficientnet",
        dinov3=DinoV3Params(),
        head_neurons=32,
        head_outputs=1,
        head_dropout_prob=0.1,
        attention_neurons=16,
        attention_dropout_prob=0.1,
    )
    model = build_pipeline_model(torch.device("cpu"), params)

    params_dict = params.to_dict()
    params_dict["start_unfreezed"] = 3
    params_dict["unknown_legacy_field"] = "value"

    model_params_path = tmp_path / "model_params.json"
    model_params_path.write_text(json.dumps(params_dict), encoding="utf-8")

    thresholds_path = tmp_path / "class_thresholds.json"
    thresholds_path.write_text(json.dumps({"flower": 0.5}), encoding="utf-8")

    state_dict_path = tmp_path / "model_state_dict.pt"
    torch.save(model.state_dict(), state_dict_path)

    context = SimpleNamespace(
        artifacts={
            "model_params": str(model_params_path),
            "class_thresholds": str(thresholds_path),
            "model_state_dict": str(state_dict_path),
        }
    )

    pyfunc = PhenologyPyfunc()
    pyfunc.load_context(context)

    assert pyfunc.model_params.backbone == "efficientnet"


def test_load_context_falls_back_to_cpu_on_cuda_oom(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    params = ModelParams(
        backbone="efficientnet",
        dinov3=DinoV3Params(),
        head_neurons=32,
        head_outputs=1,
        head_dropout_prob=0.1,
        attention_neurons=16,
        attention_dropout_prob=0.1,
    )
    model_params_path = tmp_path / "model_params.json"
    model_params_path.write_text(json.dumps(params.to_dict()), encoding="utf-8")

    thresholds_path = tmp_path / "class_thresholds.json"
    thresholds_path.write_text(json.dumps({"flower": 0.5}), encoding="utf-8")

    state_dict_path = tmp_path / "model_state_dict.pt"
    state_dict_path.write_bytes(b"placeholder")

    context = SimpleNamespace(
        artifacts={
            "model_params": str(model_params_path),
            "class_thresholds": str(thresholds_path),
            "model_state_dict": str(state_dict_path),
        }
    )

    pyfunc = PhenologyPyfunc()
    attempted_devices: list[str] = []

    def fake_load_on_device(_path: str, device: torch.device) -> None:
        attempted_devices.append(device.type)
        if device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        pyfunc.model = DeviceCheckingModel(device)

    monkeypatch.setattr(pyfunc, "_load_model_on_device", fake_load_on_device)
    pyfunc.load_context(context)

    assert attempted_devices == ["cuda", "cpu"]
    assert pyfunc.device == torch.device("cpu")
    assert isinstance(pyfunc.model, DeviceCheckingModel)


def test_predict_falls_back_to_cpu_on_cuda_oom(monkeypatch):
    monkeypatch.setenv("MODEL_DEVICE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *_args, **_kwargs: self)

    class OomThenCpuModel:
        def __init__(self) -> None:
            self.device = torch.device("cuda")

        def to(self, device: torch.device):
            self.device = device
            return self

        def forward(self, _image_bags):
            if self.device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return torch.tensor([[2.0]]), {"class": torch.tensor([[[1.0]]])}

    pyfunc = PhenologyPyfunc()
    pyfunc.device = torch.device("cuda")
    pyfunc.model = OomThenCpuModel()
    pyfunc.class_thresholds = np.array([0.5])
    pyfunc._load_image = lambda _: torch.ones(3, 2, 2)

    predictions, _, _ = pyfunc.predict(
        None,
        pd.DataFrame([{"observation_id": 1, "paths": ["image.jpg"]}]),
    )

    assert pyfunc.device == torch.device("cpu")
    np.testing.assert_array_equal(predictions, np.array([[1]]))
