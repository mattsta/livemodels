"""Tests for training lineage artifact helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from livemodels.training.lineage import (
    LINEAGE_FILENAME,
    LINEAGE_SCHEMA_VERSION,
    build_training_lineage_artifact,
    load_training_lineage_artifact,
    write_training_lineage_artifact,
)


def test_build_training_lineage_artifact_fields() -> None:
    completed_at = datetime(2026, 2, 10, 12, 0, 0)
    artifact = build_training_lineage_artifact(
        run_id="run-123",
        run_type="sft",
        status="completed",
        base_model_path="base-model",
        output_path="/tmp/lora-out",
        trigger_reason="manual_trigger",
        examples_total=120,
        examples_used=100,
        metrics={"loss": 0.42},
        validation_metrics={"passed": True},
        extra_metadata={"source": "unit-test"},
        completed_at=completed_at,
    )

    assert artifact["schema_version"] == LINEAGE_SCHEMA_VERSION
    assert artifact["run"]["id"] == "run-123"
    assert artifact["run"]["type"] == "sft"
    assert artifact["run"]["status"] == "completed"
    assert artifact["run"]["examples_total"] == 120
    assert artifact["run"]["examples_used"] == 100
    assert artifact["run"]["completed_at"] == completed_at.isoformat()
    assert artifact["metrics"]["loss"] == 0.42
    assert artifact["validation"]["passed"] is True
    assert artifact["metadata"]["source"] == "unit-test"


def test_write_and_load_training_lineage_artifact(tmp_path: Path) -> None:
    artifact = build_training_lineage_artifact(
        run_id="run-abc",
        run_type="dpo",
        status="completed",
        base_model_path="base-model",
        output_path=str(tmp_path / "lora"),
        pairs_total=45,
    )
    out_dir = tmp_path / "lineage-out"
    path = write_training_lineage_artifact(out_dir, artifact)

    assert path.name == LINEAGE_FILENAME
    assert path.exists()

    loaded = load_training_lineage_artifact(path)
    assert loaded["run"]["id"] == "run-abc"
    assert loaded["run"]["type"] == "dpo"
    assert loaded["run"]["pairs_total"] == 45
