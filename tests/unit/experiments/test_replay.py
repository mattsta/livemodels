from __future__ import annotations

from datetime import datetime

from livemodels.core.conversation import Conversation
from livemodels.experiments.replay import (
    ReplayCandidatePolicy,
    ReplayEvaluationConfig,
    evaluate_candidate_policy,
    evaluate_policy_replay_from_conversations,
    extract_policy_replay_records,
)


def _conversation_with_assistant(
    *,
    conversation_id: str,
    timestamp: datetime,
    action: str,
    confidence: float,
    feedback: str | None = None,
    correction: str | None = None,
    outcome: str | None = None,
) -> Conversation:
    conversation = Conversation(id=conversation_id, outcome=outcome)
    conversation.add_message("user", "hello", timestamp=timestamp)
    conversation.add_message(
        "assistant",
        "response",
        timestamp=timestamp,
        metadata={"policy": {"policy_action": action, "policy_confidence": confidence}},
        feedback=feedback,
        correction=correction,
    )
    return conversation


def test_extract_policy_replay_records_with_reward_mapping() -> None:
    conv1 = _conversation_with_assistant(
        conversation_id="c1",
        timestamp=datetime(2026, 2, 1, 12, 0, 0),
        action="speak",
        confidence=0.9,
        feedback=None,
        outcome="resolved",
    )
    conv2 = _conversation_with_assistant(
        conversation_id="c2",
        timestamp=datetime(2026, 2, 1, 13, 0, 0),
        action="clarify",
        confidence=0.4,
        feedback="negative",
    )
    conv3 = _conversation_with_assistant(
        conversation_id="c3",
        timestamp=datetime(2026, 2, 1, 14, 0, 0),
        action="think",
        confidence=0.6,
        correction="fixed answer",
    )

    records = extract_policy_replay_records([conv1, conv2, conv3])
    assert len(records) == 3
    assert records[0].reward == 0.7
    assert records[1].reward == 0.0
    assert records[2].reward == 0.0


def test_extract_policy_replay_records_respects_min_confidence() -> None:
    conv1 = _conversation_with_assistant(
        conversation_id="c1",
        timestamp=datetime(2026, 2, 1, 12, 0, 0),
        action="speak",
        confidence=0.9,
        feedback="positive",
    )
    conv2 = _conversation_with_assistant(
        conversation_id="c2",
        timestamp=datetime(2026, 2, 1, 13, 0, 0),
        action="clarify",
        confidence=0.3,
        feedback="positive",
    )
    records = extract_policy_replay_records(
        [conv1, conv2],
        config=ReplayEvaluationConfig(min_confidence=0.5),
    )
    assert len(records) == 1
    assert records[0].action == "speak"


def test_evaluate_policy_replay_includes_trend_and_candidate() -> None:
    conv1 = _conversation_with_assistant(
        conversation_id="c1",
        timestamp=datetime(2026, 2, 1, 12, 0, 0),
        action="clarify",
        confidence=0.4,
        feedback="negative",
    )
    conv2 = _conversation_with_assistant(
        conversation_id="c2",
        timestamp=datetime(2026, 2, 2, 12, 0, 0),
        action="speak",
        confidence=0.8,
        feedback="positive",
    )
    conv3 = _conversation_with_assistant(
        conversation_id="c3",
        timestamp=datetime(2026, 2, 3, 12, 0, 0),
        action="speak",
        confidence=0.9,
        feedback="positive",
    )

    payload = evaluate_policy_replay_from_conversations(
        [conv1, conv2, conv3],
        candidate=ReplayCandidatePolicy(
            name="high-confidence-speak",
            min_confidence=0.7,
            allowed_actions=("speak",),
        ),
    )

    baseline = payload["baseline"]
    assert baseline["records"] == 3
    assert baseline["trend"]["direction"] == "improving"

    candidate = payload["candidate"]
    assert candidate["name"] == "high-confidence-speak"
    assert candidate["selected_records"] == 2
    assert candidate["selection_rate"] == 2 / 3
    assert candidate["mean_reward_selected"] == 1.0
    assert candidate["delta_vs_baseline"] is not None


def test_evaluate_candidate_policy_filters_actions() -> None:
    conv1 = _conversation_with_assistant(
        conversation_id="c1",
        timestamp=datetime(2026, 2, 1, 12, 0, 0),
        action="wait",
        confidence=0.9,
        feedback="negative",
    )
    conv2 = _conversation_with_assistant(
        conversation_id="c2",
        timestamp=datetime(2026, 2, 1, 13, 0, 0),
        action="speak",
        confidence=0.9,
        feedback="positive",
    )
    records = extract_policy_replay_records([conv1, conv2])
    candidate = evaluate_candidate_policy(
        records,
        candidate=ReplayCandidatePolicy(name="no-wait", blocked_actions=("wait",)),
    )
    assert candidate["selected_records"] == 1
    assert candidate["rejected_records"] == 1
    assert candidate["mean_reward_selected"] == 1.0
