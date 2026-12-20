"""Persistence and comparison helpers for policy replay artifacts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ARTIFACT_SCHEMA_VERSION = "1.0"
_FILENAME_TIME_FORMAT = "%Y%m%dT%H%M%S%fZ"
_LABEL_SANITIZER = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass(frozen=True)
class ReplayArtifact:
    """Replay artifact metadata + payload."""

    payload: dict[str, Any]
    path: Path | None = None
    label: str | None = None
    created_at: str | None = None


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _normalize_label(label: str | None) -> str | None:
    if label is None:
        return None
    text = str(label).strip()
    if not text:
        return None
    sanitized = _LABEL_SANITIZER.sub("-", text).strip("-_.")
    return sanitized or None


def _mean_reward(report: dict[str, Any]) -> float | None:
    baseline = report.get("baseline")
    baseline_data = baseline if isinstance(baseline, dict) else {}
    return _to_float(baseline_data.get("mean_reward"))


def _mean_confidence(report: dict[str, Any]) -> float | None:
    baseline = report.get("baseline")
    baseline_data = baseline if isinstance(baseline, dict) else {}
    return _to_float(baseline_data.get("mean_confidence"))


def _trend(report: dict[str, Any]) -> dict[str, Any]:
    baseline = report.get("baseline")
    baseline_data = baseline if isinstance(baseline, dict) else {}
    trend = baseline_data.get("trend")
    return trend if isinstance(trend, dict) else {}


def _record_count(report: dict[str, Any]) -> int:
    reported = report.get("record_count")
    if reported is not None:
        return _to_int(reported)
    baseline = report.get("baseline")
    baseline_data = baseline if isinstance(baseline, dict) else {}
    return _to_int(baseline_data.get("records"))


def _action_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    baseline = report.get("baseline")
    baseline_data = baseline if isinstance(baseline, dict) else {}
    action_rows = baseline_data.get("actions")
    if not isinstance(action_rows, list):
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for row in action_rows:
        if not isinstance(row, dict):
            continue
        action = str(row.get("action", "")).strip().lower()
        if not action:
            continue
        rows[action] = row
    return rows


def _delta(base: float | None, target: float | None) -> float | None:
    if base is None or target is None:
        return None
    return target - base


def list_policy_replay_artifacts(artifact_dir: str | Path) -> list[Path]:
    """List replay artifact files sorted by filename."""
    directory = Path(artifact_dir)
    if not directory.exists():
        return []
    paths = [path for path in directory.glob("*.json") if path.is_file()]
    return sorted(paths, key=lambda path: path.name)


def resolve_policy_replay_artifact_reference(
    reference: str,
    *,
    artifact_dir: str | Path | None = None,
    exclude_path: str | Path | None = None,
) -> Path:
    """
    Resolve artifact reference to a file path.

    Supports:
    - absolute/relative paths
    - filenames relative to `artifact_dir`
    - `latest` and `previous` aliases when `artifact_dir` is provided
    """
    token = str(reference or "").strip()
    if not token:
        raise ValueError("artifact reference must be non-empty")

    directory = Path(artifact_dir) if artifact_dir is not None else None
    exclude = Path(exclude_path).resolve() if exclude_path is not None else None

    if token in {"latest", "previous"}:
        if directory is None:
            raise ValueError(
                "artifact_dir is required when using 'latest' or 'previous' references"
            )
        candidates = list_policy_replay_artifacts(directory)
        if exclude is not None:
            candidates = [path for path in candidates if path.resolve() != exclude]
        if token == "latest":  # noqa: S105 - artifact selector, not a credential
            if not candidates:
                raise FileNotFoundError("No replay artifacts available in artifact_dir")
            return candidates[-1]
        if len(candidates) < 2:
            raise FileNotFoundError("Need at least two replay artifacts for 'previous'")
        return candidates[-2]

    direct = Path(token).expanduser()
    if direct.exists():
        return direct
    if directory is not None:
        candidate = directory / token
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Replay artifact not found: {reference}")


def write_policy_replay_artifact(
    *,
    report: dict[str, Any],
    artifact_dir: str | Path,
    label: str | None = None,
) -> ReplayArtifact:
    """Persist one policy replay report artifact to disk."""
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC)
    created_at = timestamp.isoformat()
    label_norm = _normalize_label(label)
    stem = timestamp.strftime(_FILENAME_TIME_FORMAT)
    filename = f"{stem}.json" if label_norm is None else f"{stem}-{label_norm}.json"
    path = directory / filename

    payload = {
        "schema_version": _ARTIFACT_SCHEMA_VERSION,
        "artifact_type": "policy_replay",
        "created_at": created_at,
        "label": label_norm,
        "report": report,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return ReplayArtifact(
        payload=report,
        path=path,
        label=label_norm,
        created_at=created_at,
    )


def read_policy_replay_artifact(path: str | Path) -> ReplayArtifact:
    """Read one replay artifact from disk."""
    artifact_path = Path(path)
    raw = json.loads(artifact_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Replay artifact payload must be a JSON object: {artifact_path}")

    label = raw.get("label")
    created_at = raw.get("created_at")
    if isinstance(raw.get("report"), dict):
        report = raw["report"]
    else:
        # Backward-compatible fallback for raw replay payload files.
        report = raw
        if created_at is None:
            created_at = report.get("generated_at")
        label = None if not isinstance(label, str) else label

    return ReplayArtifact(
        payload=report,
        path=artifact_path,
        label=label if isinstance(label, str) else None,
        created_at=created_at if isinstance(created_at, str) else None,
    )


def summarize_policy_replay_artifact(artifact: ReplayArtifact) -> dict[str, Any]:
    """Build a compact summary row for one replay artifact."""
    trend = _trend(artifact.payload)
    return {
        "path": str(artifact.path) if artifact.path is not None else None,
        "filename": artifact.path.name if artifact.path is not None else None,
        "label": artifact.label,
        "created_at": artifact.created_at or artifact.payload.get("generated_at"),
        "generated_at": artifact.payload.get("generated_at"),
        "conversation_count": _to_int(artifact.payload.get("conversation_count")),
        "record_count": _record_count(artifact.payload),
        "mean_reward": _mean_reward(artifact.payload),
        "mean_confidence": _mean_confidence(artifact.payload),
        "trend_direction": trend.get("direction"),
        "trend_slope": _to_float(trend.get("slope")),
    }


def diff_policy_replay_reports(
    *,
    base_report: dict[str, Any],
    target_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute summary/action deltas between two replay reports."""
    base_trend = _trend(base_report)
    target_trend = _trend(target_report)

    base_records = _record_count(base_report)
    target_records = _record_count(target_report)
    base_mean_reward = _mean_reward(base_report)
    target_mean_reward = _mean_reward(target_report)
    base_mean_confidence = _mean_confidence(base_report)
    target_mean_confidence = _mean_confidence(target_report)
    base_slope = _to_float(base_trend.get("slope"))
    target_slope = _to_float(target_trend.get("slope"))

    base_actions = _action_map(base_report)
    target_actions = _action_map(target_report)
    action_names = sorted(set(base_actions) | set(target_actions))
    action_rows: list[dict[str, Any]] = []
    for action in action_names:
        base_row = base_actions.get(action, {})
        target_row = target_actions.get(action, {})
        base_count = _to_int(base_row.get("count"))
        target_count = _to_int(target_row.get("count"))
        base_action_reward = _to_float(base_row.get("mean_reward"))
        target_action_reward = _to_float(target_row.get("mean_reward"))
        base_action_confidence = _to_float(base_row.get("mean_confidence"))
        target_action_confidence = _to_float(target_row.get("mean_confidence"))
        action_rows.append(
            {
                "action": action,
                "base_count": base_count,
                "target_count": target_count,
                "count_delta": target_count - base_count,
                "base_mean_reward": base_action_reward,
                "target_mean_reward": target_action_reward,
                "mean_reward_delta": _delta(base_action_reward, target_action_reward),
                "base_mean_confidence": base_action_confidence,
                "target_mean_confidence": target_action_confidence,
                "mean_confidence_delta": _delta(base_action_confidence, target_action_confidence),
            }
        )

    return {
        "base": {
            "generated_at": base_report.get("generated_at"),
            "conversation_count": _to_int(base_report.get("conversation_count")),
            "record_count": base_records,
        },
        "target": {
            "generated_at": target_report.get("generated_at"),
            "conversation_count": _to_int(target_report.get("conversation_count")),
            "record_count": target_records,
        },
        "summary": {
            "record_count_delta": target_records - base_records,
            "mean_reward_base": base_mean_reward,
            "mean_reward_target": target_mean_reward,
            "mean_reward_delta": _delta(base_mean_reward, target_mean_reward),
            "mean_reward_improved": _improved(_delta(base_mean_reward, target_mean_reward)),
            "mean_confidence_base": base_mean_confidence,
            "mean_confidence_target": target_mean_confidence,
            "mean_confidence_delta": _delta(base_mean_confidence, target_mean_confidence),
            "trend_direction_base": base_trend.get("direction"),
            "trend_direction_target": target_trend.get("direction"),
            "trend_direction_changed": base_trend.get("direction") != target_trend.get("direction"),
            "trend_slope_base": base_slope,
            "trend_slope_target": target_slope,
            "trend_slope_delta": _delta(base_slope, target_slope),
        },
        "actions": action_rows,
    }


def diff_policy_replay_artifacts(
    *,
    base: ReplayArtifact,
    target: ReplayArtifact,
) -> dict[str, Any]:
    """Compute diff payload between two replay artifacts."""
    payload = diff_policy_replay_reports(
        base_report=base.payload,
        target_report=target.payload,
    )
    payload["base"].update(
        {
            "path": str(base.path) if base.path is not None else None,
            "label": base.label,
            "created_at": base.created_at,
        }
    )
    payload["target"].update(
        {
            "path": str(target.path) if target.path is not None else None,
            "label": target.label,
            "created_at": target.created_at,
        }
    )
    return payload


def _improved(delta: float | None) -> bool | None:
    return None if delta is None else delta > 0
