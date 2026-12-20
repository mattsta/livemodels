"""Tests for worker CLI commands."""

from __future__ import annotations

import asyncio
from pathlib import Path

from click.testing import CliRunner

from livemodels.cli.worker import worker
from livemodels.config import Config, ModelConfig, StorageConfig, TrainingConfig
from livemodels.storage.training_state import TrainingStateRepository


def _build_config(tmp_path: Path) -> Config:
    storage = StorageConfig(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'worker-cli-test.db'}",
        models_dir=tmp_path / "models",
        loras_dir=tmp_path / "loras",
        conversations_dir=tmp_path / "conversations",
    )
    return Config(
        model=ModelConfig(model_path="stub", engine="transformers"),
        storage=storage,
        training=TrainingConfig(min_examples_for_training=7),
    )


def test_worker_trigger_force_persists_manual_trigger(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    runner = CliRunner()

    result = runner.invoke(worker, ["trigger", "--force"], obj={"config": config})
    assert result.exit_code == 0

    repo = TrainingStateRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        trigger = asyncio.run(repo.get_manual_trigger())
        assert trigger is not None
        assert trigger["force"] is True
        assert trigger["source"] == "cli.worker trigger"
    finally:
        asyncio.run(repo.close())


def test_worker_trigger_non_force_requires_confirmation_and_persists(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    runner = CliRunner()

    result = runner.invoke(worker, ["trigger"], input="y\n", obj={"config": config})
    assert result.exit_code == 0
    assert "Force mode: no" in result.output

    repo = TrainingStateRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        trigger = asyncio.run(repo.get_manual_trigger())
        assert trigger is not None
        assert trigger["force"] is False
    finally:
        asyncio.run(repo.close())


def test_worker_status_shows_manual_trigger_pending(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    runner = CliRunner()

    repo = TrainingStateRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        asyncio.run(repo.set_manual_trigger(force=False, source="test"))
    finally:
        asyncio.run(repo.close())

    result = runner.invoke(worker, ["status"], obj={"config": config})
    assert result.exit_code == 0
    assert "Manual Trigger Pending" in result.output
    assert "yes" in result.output
