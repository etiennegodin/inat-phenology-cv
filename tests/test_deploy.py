from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]


def _install_modal_stub(monkeypatch) -> None:
    """Install a minimal ``modal`` stub so ``deploy/modal_app.py`` can be imported."""
    modal_mod = types.ModuleType("modal")

    class _FakeImage:
        @classmethod
        def debian_slim(cls, **_kwargs):
            return cls()

        def __getattr__(self, _name):
            def _chain(*_args, **_kwargs):
                return self

            return _chain

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def cls(self, **_kwargs):
            def _decorator(target):
                return target

            return _decorator

        def function(self, **_kwargs):
            def _decorator(target):
                return target

            return _decorator

    def _passthrough_decorator(*_args, **_kwargs):
        def _decorator(target):
            return target

        return _decorator

    modal_mod.Image = _FakeImage  # type: ignore[attr-defined]
    modal_mod.App = _FakeApp  # type: ignore[attr-defined]
    modal_mod.Volume = SimpleNamespace(from_name=lambda *_a, **_kw: object())  # type: ignore[attr-defined]
    modal_mod.Secret = SimpleNamespace(from_name=lambda *_a, **_kw: object())  # type: ignore[attr-defined]
    modal_mod.concurrent = _passthrough_decorator  # type: ignore[attr-defined]
    modal_mod.enter = _passthrough_decorator  # type: ignore[attr-defined]
    modal_mod.asgi_app = _passthrough_decorator  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "modal", modal_mod)


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_modal_app_models_config_parses_cleanly(monkeypatch):
    _install_modal_stub(monkeypatch)
    modal_app = _load_module_from_path(
        "test_modal_app_cfg", ROOT_DIR / "deploy" / "modal_app.py"
    )

    from plant_pheno.app import _parse_model_specs

    specs = _parse_model_specs(
        {"INAT_APP_MODELS_JSON": json.dumps(modal_app.MODELS_CONFIG)},
        default_name="plant_pheno_bioclip2",
        default_version=2,
    )
    assert len(specs) == len(modal_app.MODELS_CONFIG)
    by_name = {spec.name: spec for spec in specs}
    assert set(by_name) == {"plant_pheno_bioclip2", "plant_pheno_dinov3"}
    assert by_name["plant_pheno_bioclip2"].version == 2
    assert by_name["plant_pheno_bioclip2"].hf_repo_id == (
        "etiennegodin/plant-phenology-bioclip2"
    )
    assert by_name["plant_pheno_dinov3"].version == 1
    assert by_name["plant_pheno_dinov3"].hf_repo_id == (
        "etiennegodin/plant-phenology-dinov3"
    )
    assert all(spec.hf_filename == "model.pth" for spec in specs)
    assert all(spec.hf_calibration_filename == "calibration.json" for spec in specs)


def test_modal_app_lifecycle_smoke(monkeypatch, tmp_path: Path):
    """Exercise load_to_cpu -> move_to_gpu -> web() to catch startup import bugs."""
    _install_modal_stub(monkeypatch)
    modal_app = _load_module_from_path(
        "test_modal_app_lifecycle", ROOT_DIR / "deploy" / "modal_app.py"
    )

    import plant_pheno.app as app_module

    monkeypatch.setenv("INAT_APP_DB_PATH", str(tmp_path / "inference.duckdb"))
    monkeypatch.setenv("INAT_APP_PHOTO_CACHE_DIR", str(tmp_path / "photos"))
    monkeypatch.setenv("INAT_APP_SQL_DIR", str(ROOT_DIR / "queries"))
    monkeypatch.setenv("INAT_APP_MODELS_JSON", json.dumps(modal_app.MODELS_CONFIG))

    class _FakeModel:
        def __init__(self) -> None:
            self.moved_to: list[str] = []

        def to(self, device: str):
            self.moved_to.append(device)
            return self

    class _FakePredictor:
        def __init__(self, name: str, version: int | None) -> None:
            self.model_name = name
            self.model_version = version or 1
            self.model_uri = f"hf://fake/{name}"
            self.class_thresholds = np.array([0.5, 0.5, 0.5])
            self.model = _FakeModel()
            self.loaded = False

        def _load_model(self) -> None:
            self.loaded = True

    monkeypatch.setattr(
        app_module,
        "_build_predictor_for_spec",
        lambda name, version, _db_path, _specs: _FakePredictor(name, version),
    )

    service = modal_app.PhenologyWebApp()
    service.load_to_cpu()
    assert service.predictor.loaded is True

    service.move_to_gpu()
    fastapi_app = service.web()

    with TestClient(fastapi_app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok"}

        models_res = client.get("/api/models")
        assert models_res.status_code == 200
        model_names = {m["name"] for m in models_res.json()["models"]}
        assert model_names == {"plant_pheno_bioclip2", "plant_pheno_dinov3"}


def test_deploy_hf_space_stages_valid_bundle(tmp_path: Path):
    deploy_hf = _load_module_from_path(
        "test_deploy_hf_space", ROOT_DIR / "scripts" / "deploy_hf_space.py"
    )

    out_dir = tmp_path / "hf_space"
    api_base = "https://example.modal.run/"
    staged = deploy_hf.build_static_bundle(api_base=api_base, out_dir=out_dir)

    index_html = (staged / "index.html").read_text(encoding="utf-8")
    assert '<meta name="inat-api-base" content="https://example.modal.run" />' in (
        index_html
    )
    assert 'href="static/styles.css"' in index_html
    assert 'src="static/app.js"' in index_html
    assert (staged / "static" / "styles.css").is_file()
    assert (staged / "static" / "app.js").is_file()
    assert (staged / "README.md").is_file()


def test_upload_model_hf_commits_model_calibration_and_metadata(
    tmp_path: Path, monkeypatch
):
    from plant_pheno.inference.calibration import CalibrationParams

    upload_mod = _load_module_from_path(
        "test_upload_model_hf", ROOT_DIR / "scripts" / "upload_model_hf.py"
    )

    run_id = "13a2c0e39013484599814efb261dcc52"
    ckpt_dir = tmp_path / "checkpoints"
    cal_dir = tmp_path / "calibration"
    ckpt_dir.mkdir()
    cal_dir.mkdir()
    ckpt_file = ckpt_dir / f"{run_id}.pth"
    ckpt_file.write_bytes(b"fake-weights")
    cal_file = CalibrationParams(
        scales=np.array([1.0, 1.0, 1.0]),
        biases=np.array([0.0, -1.0, -1.5]),
        thresholds=np.array([0.45, 0.50, 0.33]),
        method="platt",
    ).to_json(cal_dir / f"{run_id}.calibration.json")

    events: dict[str, object] = {}

    class _FakeOp:
        def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            events["token"] = token

        def create_repo(self, **kwargs):
            events["create_repo"] = kwargs

        def create_commit(self, **kwargs):
            events["commit_paths"] = [op.path_in_repo for op in kwargs["operations"]]
            events["commit_repo"] = kwargs["repo_id"]
            return SimpleNamespace(commit_url="https://huggingface.co/fake/commit/1")

        def create_tag(self, **kwargs):
            events["tag"] = kwargs["tag"]

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    fake_hf.CommitOperationAdd = _FakeOp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    resolved_ckpt, resolved_cal = upload_mod.resolve_local_artifacts(
        run_id=run_id,
        checkpoint_dir=ckpt_dir,
        calibration_dir=cal_dir,
    )
    assert resolved_ckpt == ckpt_file
    assert resolved_cal == cal_file

    readme_file = tmp_path / "card.md"
    readme_file.write_text("# Model Card\n", encoding="utf-8")

    meta = upload_mod.upload_model_artifacts(
        run_id=run_id,
        repo_id="etiennegodin/plant-phenology-bioclip2",
        model_name="plant_pheno_bioclip2",
        model_version=2,
        checkpoint_path=resolved_ckpt,
        calibration_path=resolved_cal,
        readme_path=readme_file,
        tag="v2",
    )
    assert meta["run_id"] == run_id
    assert meta["model_version"] == 2
    assert events["commit_repo"] == "etiennegodin/plant-phenology-bioclip2"
    assert events["commit_paths"] == [
        "model.pth",
        "calibration.json",
        "metadata.json",
        "README.md",
    ]
    assert events["tag"] == "v2"
