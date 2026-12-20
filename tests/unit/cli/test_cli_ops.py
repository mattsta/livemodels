"""Operator CLI: config, init/status, doctor, adapters."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from livemodels.cli.main import cli


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LIVEMODELS_STORAGE__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LIVEMODELS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(*args: str) -> object:
    return CliRunner().invoke(cli, list(args), catch_exceptions=False)


def test_config_init_validate_show(env: Path) -> None:
    assert run("config", "init").exit_code == 0
    assert (env / "livemodels.yaml").exists()
    assert run("config", "validate", "livemodels.yaml").exit_code == 0
    shown = json.loads(run("config", "show", "--json", "-s", "model").stdout)
    assert "model" in shown and shown["model"]["device"] == "auto"
    (env / "bad.yaml").write_text("model:\n  modle_path: x\n")
    assert run("config", "validate", "bad.yaml").exit_code == 1


def test_invalid_config_exits_cleanly(env: Path) -> None:
    (env / "bad.yaml").write_text("training:\n  precision: fp8\n")
    result = run("-c", "bad.yaml", "status")
    assert result.exit_code == 2
    assert "Invalid configuration" in result.output


def test_init_status_and_adapters(env: Path) -> None:
    assert run("init").exit_code == 0
    status = json.loads(run("status", "--json").stdout)
    assert status["conversations_total"] == 0 and status["active_adapter"] is None
    adapter = env / "data" / "loras" / "a1"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "x"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"")
    (adapter / "livemodels_eval.json").write_text(json.dumps({"passed": True}))
    assert run("adapters", "promote", str(adapter)).exit_code == 0
    listing = json.loads(run("adapters", "list", "--json").stdout)
    assert listing[0]["active"] is True and listing[0]["eval"] == "pass"
    assert run("adapters", "rollback").exit_code == 0
    assert json.loads(run("adapters", "current", "--json").stdout)["active"] is None


def test_doctor_json(env: Path) -> None:
    run("init")
    result = run("doctor", "--json")
    data = json.loads(result.stdout)
    areas = {c["area"] for c in data["checks"]}
    assert {"python", "packages", "device", "config", "storage"} <= areas
