"""Tests for experiment CLI reporting commands."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

from click.testing import CliRunner

from livemodels.cli.experiments import experiments
from livemodels.config import Config, ModelConfig, StorageConfig, TrainingConfig
from livemodels.core.conversation import Conversation
from livemodels.experiments.replay_artifacts import write_policy_replay_artifact
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_state import TrainingStateRepository


def _build_config(tmp_path: Path) -> Config:
    storage = StorageConfig(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'experiments-cli-test.db'}",
        models_dir=tmp_path / "models",
        loras_dir=tmp_path / "loras",
        conversations_dir=tmp_path / "conversations",
    )
    return Config(
        model=ModelConfig(model_path="stub", engine="transformers"),
        storage=storage,
        training=TrainingConfig(),
    )


def test_experiments_report_namespace_table(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    repo = TrainingStateRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        asyncio.run(
            repo.set_state(
                "lora_experiment:exp1",
                {
                    "algorithm": "fixed_hash_split_v1",
                    "variants": ["baseline", "new"],
                    "observations": {
                        "baseline": {"count": 4, "reward_sum": 1.0},
                        "new": {"count": 4, "reward_sum": 3.0},
                    },
                },
            )
        )
    finally:
        asyncio.run(repo.close())

    runner = CliRunner()
    result = runner.invoke(experiments, ["report", "--namespace", "lora"], obj={"config": config})
    assert result.exit_code == 0
    assert "Namespace Report" in result.output
    assert "exp1" in result.output
    assert "Total observations: 8" in result.output


def test_experiments_report_single_json(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    repo = TrainingStateRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        asyncio.run(
            repo.set_state(
                "lora_experiment:exp2",
                {
                    "algorithm": "thompson_beta_bernoulli",
                    "variants": ["a", "b"],
                    "arms": {
                        "a": {"alpha": 3.0, "beta": 2.0},
                        "b": {"alpha": 1.0, "beta": 3.0},
                    },
                },
            )
        )
    finally:
        asyncio.run(repo.close())

    runner = CliRunner()
    result = runner.invoke(
        experiments,
        ["report", "--namespace", "lora", "--experiment-id", "exp2", "--json"],
        obj={"config": config},
    )
    assert result.exit_code == 0
    assert '"experiment_id": "exp2"' in result.output
    assert '"algorithm": "thompson_beta_bernoulli"' in result.output


def test_experiments_replay_policy_json(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    repo = ConversationRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        conv = Conversation(id="conv-1", outcome="resolved")
        conv.add_message("user", "hello", timestamp=datetime(2026, 2, 1, 12, 0, 0))
        conv.add_message(
            "assistant",
            "world",
            timestamp=datetime(2026, 2, 1, 12, 0, 1),
            metadata={"policy": {"policy_action": "speak", "policy_confidence": 0.92}},
            feedback="positive",
        )
        asyncio.run(repo.save(conv))
    finally:
        asyncio.run(repo.close())

    runner = CliRunner()
    result = runner.invoke(
        experiments,
        [
            "replay-policy",
            "--json",
            "--candidate-min-confidence",
            "0.8",
            "--candidate-allow-action",
            "speak",
        ],
        obj={"config": config},
    )
    assert result.exit_code == 0
    assert '"record_count": 1' in result.output
    assert '"candidate"' in result.output
    assert '"selected_records": 1' in result.output


def test_experiments_replay_policy_persists_artifact_and_compares(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    repo = ConversationRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        conv = Conversation(id="conv-1", outcome="resolved")
        conv.add_message("user", "hello", timestamp=datetime(2026, 2, 1, 12, 0, 0))
        conv.add_message(
            "assistant",
            "world",
            timestamp=datetime(2026, 2, 1, 12, 0, 1),
            metadata={"policy": {"policy_action": "speak", "policy_confidence": 0.9}},
            feedback="positive",
        )
        asyncio.run(repo.save(conv))
    finally:
        asyncio.run(repo.close())

    artifacts_dir = tmp_path / "replay-artifacts"
    runner = CliRunner()

    baseline = runner.invoke(
        experiments,
        [
            "replay-policy",
            "--artifact-dir",
            str(artifacts_dir),
            "--label",
            "baseline",
            "--json",
        ],
        obj={"config": config},
    )
    assert baseline.exit_code == 0
    assert '"artifact"' in baseline.output

    compared = runner.invoke(
        experiments,
        [
            "replay-policy",
            "--artifact-dir",
            str(artifacts_dir),
            "--label",
            "candidate-run",
            "--compare-to",
            "latest",
            "--json",
        ],
        obj={"config": config},
    )
    assert compared.exit_code == 0
    assert '"comparison"' in compared.output
    assert '"mean_reward_delta"' in compared.output


def test_experiments_replay_history_and_diff_commands(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "replay-artifacts"
    artifact_dir.mkdir(parents=True)

    write_policy_replay_artifact(
        report={
            "generated_at": "2026-02-10T00:00:00+00:00",
            "conversation_count": 2,
            "record_count": 2,
            "baseline": {
                "records": 2,
                "mean_reward": 0.5,
                "mean_confidence": 0.4,
                "actions": [
                    {"action": "speak", "count": 2, "mean_reward": 0.5, "mean_confidence": 0.4}
                ],
                "trend": {"direction": "stable", "slope": 0.0},
            },
        },
        artifact_dir=artifact_dir,
        label="first",
    )
    write_policy_replay_artifact(
        report={
            "generated_at": "2026-02-11T00:00:00+00:00",
            "conversation_count": 3,
            "record_count": 3,
            "baseline": {
                "records": 3,
                "mean_reward": 0.8,
                "mean_confidence": 0.6,
                "actions": [
                    {"action": "speak", "count": 3, "mean_reward": 0.8, "mean_confidence": 0.6}
                ],
                "trend": {"direction": "improving", "slope": 0.05},
            },
        },
        artifact_dir=artifact_dir,
        label="second",
    )

    config = _build_config(tmp_path)
    runner = CliRunner()

    history = runner.invoke(
        experiments,
        ["replay-history", "--artifact-dir", str(artifact_dir), "--json"],
        obj={"config": config},
    )
    assert history.exit_code == 0
    assert '"label": "second"' in history.output
    assert '"label": "first"' in history.output

    diff = runner.invoke(
        experiments,
        [
            "replay-diff",
            "--artifact-dir",
            str(artifact_dir),
            "--base",
            "previous",
            "--target",
            "latest",
            "--json",
        ],
        obj={"config": config},
    )
    assert diff.exit_code == 0
    assert '"mean_reward_delta"' in diff.output
    assert '"record_count_delta": 1' in diff.output
