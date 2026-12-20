"""
Offline replay evaluator for policy quality trends.

Uses persisted conversation logs to build deterministic policy scorecards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from livemodels.core.conversation import Conversation, Message


@dataclass(frozen=True)
class ReplayEvaluationConfig:
    """Configuration for policy replay extraction and scoring."""

    require_policy_metadata: bool = True
    min_confidence: float | None = None
    resolved_outcome_reward: float = 0.7
    abandoned_outcome_reward: float = 0.25
    ongoing_outcome_reward: float | None = None
    trend_slope_threshold: float = 0.01


@dataclass(frozen=True)
class ReplayCandidatePolicy:
    """Candidate policy profile evaluated over replay records."""

    name: str = "candidate"
    min_confidence: float | None = None
    allowed_actions: tuple[str, ...] = ()
    blocked_actions: tuple[str, ...] = ()

    def normalized_allowed_actions(self) -> set[str]:
        return {action.strip().lower() for action in self.allowed_actions if action.strip()}

    def normalized_blocked_actions(self) -> set[str]:
        return {action.strip().lower() for action in self.blocked_actions if action.strip()}


@dataclass(frozen=True)
class PolicyReplayRecord:
    """Replay record extracted from one assistant message."""

    conversation_id: str
    message_id: str
    timestamp: datetime
    action: str
    confidence: float | None
    reward: float
    outcome: str | None
    feedback: str | None
    has_correction: bool


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp_reward(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _reward_for_message(
    message: Message,
    *,
    conversation_outcome: str | None,
    config: ReplayEvaluationConfig,
) -> float | None:
    if message.correction and message.correction.strip():
        return 0.0
    if message.feedback == "positive":
        return 1.0
    if message.feedback == "negative":
        return 0.0
    if conversation_outcome == "resolved":
        return _clamp_reward(config.resolved_outcome_reward)
    if conversation_outcome == "abandoned":
        return _clamp_reward(config.abandoned_outcome_reward)
    if conversation_outcome == "ongoing" and config.ongoing_outcome_reward is not None:
        return _clamp_reward(config.ongoing_outcome_reward)
    return None


def extract_policy_replay_records(
    conversations: Sequence[Conversation],
    *,
    config: ReplayEvaluationConfig | None = None,
) -> list[PolicyReplayRecord]:
    """Extract deterministic policy replay records from conversations."""
    cfg = config or ReplayEvaluationConfig()
    records: list[PolicyReplayRecord] = []

    for conversation in conversations:
        outcome = conversation.outcome
        for message in conversation.messages:
            if message.role != "assistant":
                continue

            policy_blob = message.metadata.get("policy")
            if not isinstance(policy_blob, dict):
                if cfg.require_policy_metadata:
                    continue
                action = "unknown"
                confidence = None
            else:
                action_raw = policy_blob.get("policy_action")
                action = str(action_raw).strip().lower() if action_raw else "unknown"
                confidence = _to_float(policy_blob.get("policy_confidence"))

            if cfg.min_confidence is not None and (
                confidence is None or confidence < cfg.min_confidence
            ):
                continue

            reward = _reward_for_message(
                message,
                conversation_outcome=outcome,
                config=cfg,
            )
            if reward is None:
                continue

            records.append(
                PolicyReplayRecord(
                    conversation_id=conversation.id,
                    message_id=message.id,
                    timestamp=message.timestamp,
                    action=action,
                    confidence=confidence,
                    reward=reward,
                    outcome=outcome,
                    feedback=message.feedback,
                    has_correction=bool(message.correction and message.correction.strip()),
                )
            )

    records.sort(key=lambda item: item.timestamp)
    return records


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _build_action_rows(records: Sequence[PolicyReplayRecord]) -> list[dict[str, Any]]:
    grouped: dict[str, list[PolicyReplayRecord]] = {}
    for record in records:
        grouped.setdefault(record.action, []).append(record)

    rows: list[dict[str, Any]] = []
    for action in sorted(grouped):
        action_records = grouped[action]
        rewards = [item.reward for item in action_records]
        confidences = [item.confidence for item in action_records if item.confidence is not None]
        rows.append(
            {
                "action": action,
                "count": len(action_records),
                "mean_reward": _mean(rewards),
                "mean_confidence": _mean([float(value) for value in confidences]),
            }
        )
    return rows


def _build_reward_trend(
    records: Sequence[PolicyReplayRecord],
    *,
    slope_threshold: float,
) -> dict[str, Any]:
    by_day: dict[str, list[float]] = {}
    for record in records:
        day = record.timestamp.astimezone(UTC).date().isoformat()
        by_day.setdefault(day, []).append(record.reward)

    points: list[dict[str, Any]] = []
    for day in sorted(by_day):
        rewards = by_day[day]
        points.append({"day": day, "count": len(rewards), "mean_reward": _mean(rewards)})

    slope = 0.0
    if len(points) >= 2:
        xs = [float(idx) for idx in range(len(points))]
        ys = [float(point["mean_reward"] or 0.0) for point in points]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
        denominator = sum((x - x_mean) ** 2 for x in xs)
        slope = (numerator / denominator) if denominator > 0 else 0.0

    if slope >= slope_threshold:
        direction = "improving"
    elif slope <= -slope_threshold:
        direction = "declining"
    else:
        direction = "stable"

    return {
        "points": points,
        "slope": slope,
        "direction": direction,
        "threshold": slope_threshold,
    }


def build_policy_replay_scorecard(
    records: Sequence[PolicyReplayRecord],
    *,
    trend_slope_threshold: float = 0.01,
) -> dict[str, Any]:
    """Build a baseline scorecard from replay records."""
    rewards = [record.reward for record in records]
    confidences = [record.confidence for record in records if record.confidence is not None]

    return {
        "records": len(records),
        "mean_reward": _mean(rewards),
        "mean_confidence": _mean([float(value) for value in confidences]),
        "actions": _build_action_rows(records),
        "trend": _build_reward_trend(records, slope_threshold=trend_slope_threshold),
    }


def _candidate_accepts(record: PolicyReplayRecord, candidate: ReplayCandidatePolicy) -> bool:
    allowed = candidate.normalized_allowed_actions()
    blocked = candidate.normalized_blocked_actions()

    if candidate.min_confidence is not None and (
        record.confidence is None or record.confidence < candidate.min_confidence
    ):
        return False

    if allowed and record.action not in allowed:
        return False

    return not (blocked and record.action in blocked)


def evaluate_candidate_policy(
    records: Sequence[PolicyReplayRecord],
    *,
    candidate: ReplayCandidatePolicy,
    baseline_mean_reward: float | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate policy profile over replay records."""
    selected = [record for record in records if _candidate_accepts(record, candidate)]
    rejected = [record for record in records if not _candidate_accepts(record, candidate)]

    selected_rewards = [record.reward for record in selected]
    rejected_rewards = [record.reward for record in rejected]
    selected_mean = _mean(selected_rewards)
    rejected_mean = _mean(rejected_rewards)
    baseline = (
        baseline_mean_reward
        if baseline_mean_reward is not None
        else _mean([record.reward for record in records])
    )

    delta_vs_baseline = None
    if selected_mean is not None and baseline is not None:
        delta_vs_baseline = selected_mean - baseline

    return {
        "name": candidate.name,
        "selected_records": len(selected),
        "rejected_records": len(rejected),
        "selection_rate": (len(selected) / len(records)) if records else 0.0,
        "mean_reward_selected": selected_mean,
        "mean_reward_rejected": rejected_mean,
        "delta_vs_baseline": delta_vs_baseline,
        "actions": _build_action_rows(selected),
        "config": {
            "min_confidence": candidate.min_confidence,
            "allowed_actions": sorted(candidate.normalized_allowed_actions()),
            "blocked_actions": sorted(candidate.normalized_blocked_actions()),
        },
    }


def evaluate_policy_replay_from_conversations(
    conversations: Sequence[Conversation],
    *,
    config: ReplayEvaluationConfig | None = None,
    candidate: ReplayCandidatePolicy | None = None,
) -> dict[str, Any]:
    """Evaluate baseline (and optional candidate) over conversation replay logs."""
    cfg = config or ReplayEvaluationConfig()
    records = extract_policy_replay_records(conversations, config=cfg)
    baseline = build_policy_replay_scorecard(
        records, trend_slope_threshold=cfg.trend_slope_threshold
    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "conversation_count": len(conversations),
        "record_count": len(records),
        "config": asdict(cfg),
        "baseline": baseline,
    }
    if candidate is not None:
        payload["candidate"] = evaluate_candidate_policy(
            records,
            candidate=candidate,
            baseline_mean_reward=baseline.get("mean_reward"),
        )
    return payload
