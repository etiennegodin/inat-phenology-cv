from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir

from plant_pheno import cli
from plant_pheno.config import CHECKPOINT_SHA256_TAG, CONFIG_DIR
from plant_pheno.infra import mlflow_helpers
from plant_pheno.train.checkpoint import CheckpointSaver
from plant_pheno.utils import file_sha256


def _compose_eval_cfg(extra_overrides: list[str] | None = None):
    overrides = [
        "command=eval",
        "eval.device=cpu",
        "eval.model_name=pheno_model",
        "eval.model_version=3",
        "eval.split=test_species",
        *(extra_overrides or []),
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _setup_eval_stubs(
    monkeypatch,
    tmp_path: Path,
    *,
    run_id: str | None = "run-abc",
    run_tags: dict[str, str] | None = None,
    model_versions: list[SimpleNamespace] | None = None,
    search_error: Exception | None = None,
):
    local_model = SimpleNamespace(source="local")
    registry_model = SimpleNamespace(source="registry")
    calls = {
        "local_loads": [],
        "registry_loads": [],
        "mlflow_client_inits": 0,
        "search_model_versions": [],
        "executed": [],
    }

    runtime = SimpleNamespace(
        paths_params=SimpleNamespace(checkpoint_path=str(tmp_path)),
    )
    monkeypatch.setattr(cli, "cfg_to_runtime", lambda _cfg: runtime)
    monkeypatch.setattr(cli, "set_device", lambda _dev: torch.device("cpu"))
    monkeypatch.setattr(cli, "resolve_uri", lambda: "file:///tmp/mlruns")
    monkeypatch.setattr(mlflow_helpers, "resolve_uri", lambda: "file:///tmp/mlruns")
    monkeypatch.setattr(cli.mlflow, "set_tracking_uri", lambda _uri: None)

    def fake_from_file(checkpoint_path, run_id, device):
        calls["local_loads"].append((checkpoint_path, run_id, device))
        return SimpleNamespace(model=local_model, run_id=run_id)

    monkeypatch.setattr(cli.Checkpoint, "from_file", staticmethod(fake_from_file))

    def fake_pytorch_load(model_uri, map_location=None):
        calls["registry_loads"].append((model_uri, map_location))
        return SimpleNamespace(to=lambda _d: None, source="registry")

    monkeypatch.setattr(cli.mlflow.pytorch, "load_model", fake_pytorch_load)

    def fake_search_model_versions(filter_string):
        calls["search_model_versions"].append(filter_string)
        if search_error is not None:
            raise search_error
        return model_versions if model_versions is not None else []

    def fake_client(_uri):
        calls["mlflow_client_inits"] += 1
        return SimpleNamespace(
            get_model_version=lambda _name, _ver: SimpleNamespace(run_id=run_id),
            get_run=lambda _rid: SimpleNamespace(
                data=SimpleNamespace(tags=run_tags or {})
            ),
            search_model_versions=fake_search_model_versions,
        )

    monkeypatch.setattr(cli, "MlflowClient", fake_client)
    monkeypatch.setattr(mlflow_helpers, "MlflowClient", fake_client)

    def fake_execute(rt, model, training_params, eval_params, device):
        calls["executed"].append((rt, model, training_params, eval_params, device))

    monkeypatch.setattr(cli.evaluation, "execute", fake_execute)
    return calls, local_model, registry_model


def test_file_sha256_matches_hashlib_across_chunks(tmp_path: Path) -> None:
    target = tmp_path / "payload.bin"
    payload = b"plant-phenology-checkpoint-bytes" * 7
    target.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert file_sha256(target, chunk_size=16) == expected


def test_checkpoint_saver_sets_sha256_tag_matching_saved_file(
    tmp_path: Path, monkeypatch
) -> None:
    logged_tags: list[tuple[str, str]] = []
    dummy_ckpt = SimpleNamespace(
        to_dict=lambda save_optimizer=False: {"weights": torch.tensor([1.0, 2.0])}
    )

    monkeypatch.setattr(
        "plant_pheno.train.checkpoint.get_mlflow_run_id", lambda: "run-xyz"
    )
    monkeypatch.setattr("plant_pheno.train.checkpoint.mlflow.active_run", lambda: True)
    monkeypatch.setattr(
        "plant_pheno.train.checkpoint.mlflow.set_tag",
        lambda key, value: logged_tags.append((key, value)),
    )

    saver = CheckpointSaver()
    saver.save(
        checkpoint=dummy_ckpt,
        checkpoint_path=str(tmp_path),
        epoch=5,
        async_transfer=False,
    )

    saved_file = tmp_path / "run-xyz.pth"
    assert saved_file.is_file()
    assert logged_tags == [(CHECKPOINT_SHA256_TAG, file_sha256(saved_file))]


def test_eval_cli_direct_run_id_resolves_registered_model_info(
    tmp_path: Path, monkeypatch
) -> None:
    calls, local_model, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        model_versions=[
            SimpleNamespace(
                name="actual_model",
                version="1",
                creation_timestamp=100,
            ),
            SimpleNamespace(
                name="actual_model",
                version="7",
                creation_timestamp=200,
            ),
        ],
    )
    cfg = _compose_eval_cfg(["eval.run_id=direct-run-123"])

    cli.val_cmd(cfg)

    assert calls["mlflow_client_inits"] == 1
    assert calls["search_model_versions"] == ["run_id='direct-run-123'"]
    assert len(calls["local_loads"]) == 1
    assert calls["local_loads"][0][1] == "direct-run-123"
    assert calls["registry_loads"] == []
    assert calls["executed"][0][1] is local_model
    eval_params = calls["executed"][0][3]
    assert eval_params.run_id == "direct-run-123"
    assert eval_params.model_name == "actual_model"
    assert eval_params.model_version == 7


def test_eval_cli_direct_run_id_clears_model_info_when_unregistered(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    calls, local_model, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        model_versions=[],
    )
    cfg = _compose_eval_cfg(["eval.run_id=unregistered-run-456"])

    cli.val_cmd(cfg)

    captured = capsys.readouterr().out
    assert "No registered model version found" in captured
    assert calls["executed"][0][1] is local_model
    eval_params = calls["executed"][0][3]
    assert eval_params.run_id == "unregistered-run-456"
    assert eval_params.model_name is None
    assert eval_params.model_version is None


def test_eval_cli_direct_run_id_clears_model_info_when_mlflow_unreachable(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    calls, local_model, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        search_error=RuntimeError("connection refused"),
    )
    cfg = _compose_eval_cfg(["eval.run_id=offline-run-789"])

    cli.val_cmd(cfg)

    captured = capsys.readouterr().out
    assert "Failed to query MLflow model info" in captured
    assert calls["executed"][0][1] is local_model
    eval_params = calls["executed"][0][3]
    assert eval_params.run_id == "offline-run-789"
    assert eval_params.model_name is None
    assert eval_params.model_version is None


def test_eval_cli_registered_model_uses_local_when_sha256_matches(
    tmp_path: Path, monkeypatch
) -> None:
    ckpt_file = tmp_path / "run-abc.pth"
    ckpt_file.write_bytes(b"valid-checkpoint-contents")
    expected_sha = file_sha256(ckpt_file)

    calls, local_model, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        run_id="run-abc",
        run_tags={CHECKPOINT_SHA256_TAG: expected_sha},
    )
    cfg = _compose_eval_cfg()

    cli.val_cmd(cfg)

    assert calls["mlflow_client_inits"] == 2
    assert len(calls["local_loads"]) == 1
    assert calls["registry_loads"] == []
    assert calls["executed"][0][1] is local_model
    assert calls["executed"][0][3].run_id == "run-abc"


def test_eval_cli_registered_model_falls_back_on_sha256_mismatch(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ckpt_file = tmp_path / "run-abc.pth"
    ckpt_file.write_bytes(b"corrupted-or-stale-checkpoint")

    calls, _, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        run_id="run-abc",
        run_tags={CHECKPOINT_SHA256_TAG: "0" * 64},
    )
    cfg = _compose_eval_cfg()

    cli.val_cmd(cfg)

    captured = capsys.readouterr().out
    assert "SHA-256 mismatch" in captured
    assert calls["local_loads"] == []
    assert calls["registry_loads"] == [("models:/pheno_model/3", torch.device("cpu"))]
    assert calls["executed"][0][1].source == "registry"


def test_eval_cli_registered_model_falls_back_when_local_missing(
    tmp_path: Path, monkeypatch
) -> None:
    calls, _, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        run_id="run-missing",
        run_tags={CHECKPOINT_SHA256_TAG: "a" * 64},
    )
    cfg = _compose_eval_cfg()

    cli.val_cmd(cfg)

    assert calls["local_loads"] == []
    assert calls["registry_loads"] == [("models:/pheno_model/3", torch.device("cpu"))]
    assert calls["executed"][0][1].source == "registry"


def test_eval_cli_registered_model_uses_local_when_legacy_run_has_no_tag(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    ckpt_file = tmp_path / "run-legacy.pth"
    ckpt_file.write_bytes(b"legacy-checkpoint")

    calls, local_model, _ = _setup_eval_stubs(
        monkeypatch,
        tmp_path,
        run_id="run-legacy",
        run_tags={},
    )
    cfg = _compose_eval_cfg()

    cli.val_cmd(cfg)

    captured = capsys.readouterr().out
    assert f"No {CHECKPOINT_SHA256_TAG} tag" in captured
    assert len(calls["local_loads"]) == 1
    assert calls["registry_loads"] == []
    assert calls["executed"][0][1] is local_model
