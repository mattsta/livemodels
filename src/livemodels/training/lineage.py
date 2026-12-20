"""
Training lineage artifact helpers.

Lineage artifacts provide a portable, file-based audit trail for training runs.
They are written next to produced adapters/models and can be consumed by
operators and automation without direct database access.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

LINEAGE_SCHEMA_VERSION = "1.0"
LINEAGE_FILENAME = "training_lineage.json"


def build_training_lineage_artifact(
    *,
    run_id: str,
    run_type: str,
    status: str,
    base_model_path: str | None,
    output_path: str | None,
    trigger_reason: str | None = None,
    examples_total: int | None = None,
    examples_used: int | None = None,
    pairs_total: int | None = None,
    metrics: dict[str, Any] | None = None,
    validation_metrics: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
    started_at: datetime | None = None,
    completed_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable lineage artifact document."""
    return {
        "schema_version": LINEAGE_SCHEMA_VERSION,
        "generated_at": datetime.now().isoformat(),
        "run": {
            "id": run_id,
            "type": run_type,
            "status": status,
            "started_at": started_at.isoformat() if started_at else None,
            "completed_at": completed_at.isoformat() if completed_at else None,
            "base_model_path": base_model_path,
            "output_path": output_path,
            "trigger_reason": trigger_reason,
            "examples_total": examples_total,
            "examples_used": examples_used,
            "pairs_total": pairs_total,
        },
        "metrics": dict(metrics or {}),
        "validation": dict(validation_metrics or {}),
        "metadata": dict(extra_metadata or {}),
    }


def write_training_lineage_artifact(
    output_dir: Path,
    artifact: dict[str, Any],
    *,
    filename: str = LINEAGE_FILENAME,
) -> Path:
    """Write lineage artifact JSON to disk and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / filename
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact_path


def load_training_lineage_artifact(path: Path) -> dict[str, Any]:
    """Load a lineage artifact from disk."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("training lineage artifact must be a JSON object")
    return cast(dict[str, Any], payload)
