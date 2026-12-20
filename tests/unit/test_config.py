"""Configuration loading, validation, precedence and migration."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from livemodels.config import (
    DEFAULT_MODEL,
    APIConfig,
    Config,
    ModelConfig,
    StorageConfig,
    _migrate_legacy,
    load_config,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in list(os.environ):
        if key.startswith("LIVEMODELS_"):
            monkeypatch.delenv(key)


def test_defaults_are_laptop_friendly() -> None:
    config = Config()
    assert config.model.model_path == DEFAULT_MODEL
    assert config.model.device == "auto"
    assert config.model.dtype == "auto"
    assert config.model.trust_remote_code is False
    assert config.training.chat_format == "auto"
    assert config.training.quantization == "none"
    assert config.evaluation.enabled and config.evaluation.gate_promotion
    assert config.memory.enabled is False and config.memory_training.enabled is False
    assert config.experimental_features() == []


def test_storage_paths_derive_from_data_dir(tmp_path: Path) -> None:
    storage = StorageConfig(data_dir=tmp_path / "state")
    assert storage.loras_dir == tmp_path / "state" / "loras"
    assert storage.models_dir == tmp_path / "state" / "models"
    assert storage.db_url == f"sqlite+aiosqlite:///{tmp_path / 'state' / 'livemodels.db'}"


def test_explicit_storage_paths_win(tmp_path: Path) -> None:
    storage = StorageConfig(
        data_dir=tmp_path, loras_dir=tmp_path / "custom", db_url="sqlite+aiosqlite:///x.db"
    )
    assert storage.loras_dir == tmp_path / "custom"
    assert storage.db_url == "sqlite+aiosqlite:///x.db"


@pytest.mark.parametrize(
    ("section", "values"),
    [
        ("model", {"dtype": "float64"}),
        ("model", {"engine": "llamacpp"}),
        ("model", {"temperature": 3.0}),
        ("vllm", {"gpu_memory_utilization": 1.5}),
        ("training", {"chat_format": "mystery"}),
        ("training", {"trigger_type": "sometimes"}),
        ("training", {"preference_similarity_backend": "magic"}),
        ("training", {"precision": "fp8"}),
        ("training", {"quantization": "2bit"}),
        ("filter", {"pii_action": "shred"}),
        ("selection", {"backend": "magic"}),
        ("selection", {"unselected_action": "explode"}),
        ("memory", {"consolidation_strategy": "random"}),
        ("memory_training", {"block_order": "sideways"}),
        ("memory_training", {"max_blocks_per_run": 0}),
        ("policy", {"mode": "sometimes"}),
        ("policy", {"policy_type": "other"}),
        ("sambear", {"embedding_backend": "magic"}),
        ("multistream", {"selection_mode": "best"}),
        ("multistream", {"max_streams": 0}),
        ("extensions", {"inference_engine_version": "1"}),
        ("logging", {"format": "xml"}),
    ],
)
def test_invalid_values_are_rejected(section: str, values: dict) -> None:
    with pytest.raises(ValidationError):
        Config(**{section: values})


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Config(model={"model_pth": "typo"})
    with pytest.raises(ValidationError):
        Config(trainng={})


def test_policy_full_requires_checkpoint() -> None:
    with pytest.raises(ValidationError, match="checkpoint_path"):
        Config(policy={"enabled": True, "mode": "full"})
    Config(policy={"enabled": True, "mode": "compat"})  # ok without a checkpoint


def test_quantization_rejected_on_cpu() -> None:
    with pytest.raises(ValidationError, match="CUDA"):
        Config(model={"device": "cpu"}, training={"quantization": "4bit"})


def test_api_requires_keys_when_enabled() -> None:
    with pytest.raises(ValidationError, match="api_keys is empty"):
        APIConfig(require_api_key=True)
    assert APIConfig(require_api_key=True, api_keys=[" k1 ", ""]).api_keys == ["k1"]


def test_yaml_loading(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"model": {"model_path": "m/x"}, "training": {"epochs": 7}}))
    config = load_config(path)
    assert config.model.model_path == "m/x"
    assert config.training.epochs == 7


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"model": {"model_path": "from-yaml", "max_tokens": 100}}))
    monkeypatch.setenv("LIVEMODELS_MODEL__MODEL_PATH", "from-env")
    config = load_config(path)
    assert config.model.model_path == "from-env"  # env wins
    assert config.model.max_tokens == 100  # yaml still applies to other keys


def test_bare_env_vars_do_not_leak_into_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("TEMPERATURE", "1.9")
    config = Config()
    assert config.model.device == "auto"
    assert config.model.temperature == 0.7


def test_config_env_var_selects_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"training": {"epochs": 9}}))
    monkeypatch.setenv("LIVEMODELS_CONFIG", str(path))
    assert load_config().training.epochs == 9


def test_legacy_keys_are_migrated() -> None:
    data = {
        "training": {"load_in_4bit": True, "validation_sample_size": 7},
        "rehearsal": {"enabled": True},
        "consolidation": {"use_ewc": True},
    }
    notes = _migrate_legacy(data)
    assert data["training"]["quantization"] == "4bit"
    assert data["evaluation"]["smoke_sample_size"] == 7
    assert "rehearsal" not in data
    assert "use_ewc" not in data["consolidation"]
    assert len(notes) == 4


def test_ensure_directories(tmp_path: Path) -> None:
    config = Config(storage={"data_dir": str(tmp_path / "d")})
    config.ensure_directories()
    assert (tmp_path / "d" / "loras").is_dir()
    assert (tmp_path / "d" / "models").is_dir()


def test_redacted_dict_masks_keys() -> None:
    config = Config(api={"api_keys": ["secret"], "admin_api_keys": ["admin"]})
    data = config.redacted_dict()
    assert data["api"]["api_keys"] == ["***"]
    assert data["api"]["admin_api_keys"] == ["***"]


def test_experimental_features_listed() -> None:
    config = Config(memory={"enabled": True}, multistream={"enabled": True})
    assert config.experimental_features() == ["memory", "multistream"]


def test_model_config_custom() -> None:
    cfg = ModelConfig(model_path="x", device="cpu", dtype="float32", max_tokens=64)
    assert (cfg.device, cfg.dtype, cfg.max_tokens) == ("cpu", "float32", 64)
