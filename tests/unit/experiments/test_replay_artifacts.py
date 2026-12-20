from __future__ import annotations

import json
from pathlib import Path

import pytest

from livemodels.experiments.replay_artifacts import (
    diff_policy_replay_artifacts,
    diff_policy_replay_reports,
    list_policy_replay_artifacts,
    read_policy_replay_artifact,
    resolve_policy_replay_artifact_reference,
    summarize_policy_replay_artifact,
    write_policy_replay_artifact,
)


def _report(
    *,
    generated_at: str,
    record_count: int,
    mean_reward: float,
    mean_confidence: float,
    trend_direction: str,
    trend_slope: float,
    actions: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "conversation_count": 3,
        "record_count": record_count,
        "baseline": {
            "records": record_count,
            "mean_reward": mean_reward,
            "mean_confidence": mean_confidence,
            "actions": actions,
            "trend": {
                "direction": trend_direction,
                "slope": trend_slope,
            },
        },
    }


def test_write_read_and_list_replay_artifacts(tmp_path: Path) -> None:
    artifact = write_policy_replay_artifact(
        report=_report(
            generated_at="2026-02-10T00:00:00+00:00",
            record_count=2,
            mean_reward=0.5,
            mean_confidence=0.7,
            trend_direction="stable",
            trend_slope=0.0,
            actions=[{"action": "speak", "count": 2, "mean_reward": 0.5, "mean_confidence": 0.7}],
        ),
        artifact_dir=tmp_path,
        label="Nightly Replay",
    )

    assert artifact.path is not None
    assert artifact.path.exists()
    assert artifact.label == "Nightly-Replay"

    loaded = read_policy_replay_artifact(artifact.path)
    assert loaded.path == artifact.path
    assert loaded.payload["record_count"] == 2

    listed = list_policy_replay_artifacts(tmp_path)
    assert listed == [artifact.path]

    summary = summarize_policy_replay_artifact(loaded)
    assert summary["record_count"] == 2
    assert summary["mean_reward"] == 0.5
    assert summary["trend_direction"] == "stable"


def test_diff_policy_replay_reports_and_artifacts(tmp_path: Path) -> None:
    base_report = _report(
        generated_at="2026-02-10T00:00:00+00:00",
        record_count=2,
        mean_reward=0.4,
        mean_confidence=0.5,
        trend_direction="stable",
        trend_slope=0.01,
        actions=[{"action": "speak", "count": 2, "mean_reward": 0.4, "mean_confidence": 0.5}],
    )
    target_report = _report(
        generated_at="2026-02-11T00:00:00+00:00",
        record_count=4,
        mean_reward=0.7,
        mean_confidence=0.6,
        trend_direction="improving",
        trend_slope=0.04,
        actions=[
            {"action": "speak", "count": 3, "mean_reward": 0.8, "mean_confidence": 0.7},
            {"action": "clarify", "count": 1, "mean_reward": 0.5, "mean_confidence": 0.3},
        ],
    )

    report_diff = diff_policy_replay_reports(base_report=base_report, target_report=target_report)
    assert report_diff["summary"]["record_count_delta"] == 2
    assert report_diff["summary"]["mean_reward_delta"] == pytest.approx(0.3)
    assert report_diff["summary"]["trend_direction_changed"] is True

    base_artifact = write_policy_replay_artifact(
        report=base_report, artifact_dir=tmp_path, label="base"
    )
    target_artifact = write_policy_replay_artifact(
        report=target_report,
        artifact_dir=tmp_path,
        label="target",
    )
    artifact_diff = diff_policy_replay_artifacts(base=base_artifact, target=target_artifact)
    assert artifact_diff["base"]["path"] is not None
    assert artifact_diff["target"]["path"] is not None
    actions = artifact_diff["actions"]
    assert any(row["action"] == "clarify" for row in actions)


def test_resolve_replay_artifact_reference_aliases(tmp_path: Path) -> None:
    first = write_policy_replay_artifact(
        report=_report(
            generated_at="2026-02-10T00:00:00+00:00",
            record_count=1,
            mean_reward=0.5,
            mean_confidence=0.5,
            trend_direction="stable",
            trend_slope=0.0,
            actions=[],
        ),
        artifact_dir=tmp_path,
        label="first",
    )
    second = write_policy_replay_artifact(
        report=_report(
            generated_at="2026-02-10T00:10:00+00:00",
            record_count=2,
            mean_reward=0.6,
            mean_confidence=0.6,
            trend_direction="improving",
            trend_slope=0.02,
            actions=[],
        ),
        artifact_dir=tmp_path,
        label="second",
    )

    latest = resolve_policy_replay_artifact_reference("latest", artifact_dir=tmp_path)
    assert latest == second.path

    latest_excluding_second = resolve_policy_replay_artifact_reference(
        "latest",
        artifact_dir=tmp_path,
        exclude_path=second.path,
    )
    assert latest_excluding_second == first.path

    previous = resolve_policy_replay_artifact_reference("previous", artifact_dir=tmp_path)
    assert previous == first.path

    direct = resolve_policy_replay_artifact_reference(str(first.path))
    assert direct == first.path


def test_read_replay_artifact_accepts_raw_report_payload(tmp_path: Path) -> None:
    path = tmp_path / "raw-report.json"
    payload = _report(
        generated_at="2026-02-10T00:00:00+00:00",
        record_count=1,
        mean_reward=0.5,
        mean_confidence=0.6,
        trend_direction="stable",
        trend_slope=0.0,
        actions=[],
    )
    path.write_text(json.dumps(payload), encoding="utf-8")

    artifact = read_policy_replay_artifact(path)
    assert artifact.payload["record_count"] == 1
    assert artifact.created_at == "2026-02-10T00:00:00+00:00"
