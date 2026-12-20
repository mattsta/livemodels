"""Experiment updates: idempotency, rating changes, strategy safety, concurrency."""

import asyncio
from pathlib import Path

import pytest

from livemodels.core.conversation import Conversation
from livemodels.experiments.feedback import record_experiment_feedback
from livemodels.experiments.variant import StrategyMismatchError, build_experiment
from livemodels.storage.training_state import TrainingStateRepository


async def _store(tmp_path: Path) -> TrainingStateRepository:
    store = TrainingStateRepository(f"sqlite+aiosqlite:///{tmp_path / 's.db'}")
    await store.initialize()
    return store


@pytest.mark.asyncio
async def test_repeated_feedback_is_idempotent_and_changes_replace(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    exp = build_experiment(
        namespace="personality",
        experiment_id="e",
        variants=["a", "b"],
        strategy="bandit",
        store=store,
    )
    assert await exp.update("a", 1.0, event_id="msg-1")
    assert not await exp.update("a", 1.0, event_id="msg-1")  # duplicate
    arms = (await exp.snapshot())["arms"]
    assert arms["a"] == {"alpha": 2.0, "beta": 1.0}
    assert await exp.update("a", 0.0, event_id="msg-1")  # good -> bad replaces
    arms = (await exp.snapshot())["arms"]
    assert arms["a"] == {"alpha": 1.0, "beta": 2.0}
    await store.close()


@pytest.mark.asyncio
async def test_concurrent_updates_are_not_lost(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    exp = build_experiment(
        namespace="lora", experiment_id="e", variants=["a", "b"], strategy="split", store=store
    )
    await asyncio.gather(*(exp.update("a", 1.0, event_id=f"m{i}") for i in range(20)))
    snap = await exp.snapshot()
    assert snap["observations"]["a"]["count"] == 20
    await store.close()


@pytest.mark.asyncio
async def test_strategy_mismatch_is_rejected(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    bandit = build_experiment(
        namespace="lora", experiment_id="e", variants=["a", "b"], strategy="bandit", store=store
    )
    await bandit.update("a", 1.0)
    split = build_experiment(
        namespace="lora", experiment_id="e", variants=["a", "b"], strategy="split", store=store
    )
    with pytest.raises(StrategyMismatchError):
        await split.update("a", 1.0)
    await store.close()


@pytest.mark.asyncio
async def test_feedback_recorder_only_counts_rated_assistant_messages(tmp_path: Path) -> None:
    store = await _store(tmp_path)
    conv = Conversation(
        metadata={
            "persona_experiment": "p",
            "persona": "concise",
            "persona_variants": ["concise", "thorough"],
            "persona_experiment_strategy": "bandit",
        }
    )
    user = conv.add_message("user", "hi")
    reply = conv.add_message("assistant", "hello")
    assert await record_experiment_feedback(conv, reply, store) == []  # no rating yet
    user.feedback = "positive"
    assert await record_experiment_feedback(conv, user, store) == []  # not an assistant turn
    reply.feedback = "positive"
    assert await record_experiment_feedback(conv, reply, store) == ["personality"]
    assert await record_experiment_feedback(conv, reply, store) == []  # idempotent
    await store.close()


def test_report_ranks_by_posterior_not_raw_mean() -> None:
    from livemodels.experiments.report import summarize_experiment_state

    state = {
        "algorithm": "thompson_beta_bernoulli",
        "arms": {"lucky": {"alpha": 2.0, "beta": 1.0}, "proven": {"alpha": 901.0, "beta": 101.0}},
    }
    assert summarize_experiment_state(state)["best_variant"] == "proven"
