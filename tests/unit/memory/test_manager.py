"""Memory manager: sealing, upsert-by-id, turn boundaries, concurrency."""

import asyncio
from pathlib import Path

import pytest

from livemodels.core.conversation import Message
from livemodels.memory.manager import MemoryManager
from livemodels.memory.policy import TieredMemoryPolicy
from livemodels.memory.store import SQLiteMemoryStore


def _policy(max_tokens: int = 2) -> TieredMemoryPolicy:
    return TieredMemoryPolicy(
        max_tokens_per_block=max_tokens,
        max_seconds_per_block=None,
        high_resolution_blocks=2,
        consolidation_factor=2,
        consolidation_strategy="merge",
        consolidation_max_messages=None,
        pruning_enabled=False,
        pruning_max_tokens=None,
        pruning_max_blocks=None,
        pruning_max_age_seconds=None,
        pruning_keep_min_blocks=1,
    )


async def _manager(tmp_path: Path, max_tokens: int = 2) -> MemoryManager:
    store = SQLiteMemoryStore(f"sqlite+aiosqlite:///{tmp_path / 'mem.db'}")
    await store.initialize()
    return MemoryManager(store=store, policy=_policy(max_tokens), token_counter=lambda _: 1)


@pytest.mark.asyncio
async def test_seals_after_assistant_turn(tmp_path: Path) -> None:
    manager = await _manager(tmp_path)
    await manager.record_message("c", Message(role="user", content="hello"))
    await manager.record_message("c", Message(role="assistant", content="world"))
    chain = await manager.get_chain("c")
    assert chain is not None and chain.total_blocks() == 1
    roles = [m.role for m in chain.historical_blocks[0].messages]
    assert roles == ["user", "assistant"]


@pytest.mark.asyncio
async def test_never_seals_between_user_and_reply(tmp_path: Path) -> None:
    manager = await _manager(tmp_path, max_tokens=1)
    await manager.record_message("c", Message(role="user", content="q1"))
    await manager.record_message("c", Message(role="user", content="q2"))
    chain = await manager.get_chain("c")
    assert chain is not None and chain.total_blocks() == 0  # user turns alone never seal


@pytest.mark.asyncio
async def test_feedback_updates_message_in_place(tmp_path: Path) -> None:
    manager = await _manager(tmp_path, max_tokens=100)
    reply = Message(role="assistant", content="answer")
    await manager.record_message("c", Message(role="user", content="question"))
    await manager.record_message("c", reply)
    reply.feedback = "positive"
    reply.correction = "better answer"
    await manager.record_message("c", reply)

    chain = await manager.get_chain("c")
    assert chain is not None
    ids = [m.message_id for m in chain.active.messages]
    assert ids.count(reply.id) == 1
    assert chain.active.tokens_processed == 2
    stored = next(m for m in chain.active.messages if m.message_id == reply.id)
    assert stored.feedback == "positive" and stored.correction == "better answer"


@pytest.mark.asyncio
async def test_concurrent_records_are_not_lost(tmp_path: Path) -> None:
    manager = await _manager(tmp_path, max_tokens=1000)
    messages = [Message(role="user", content=f"m{i}") for i in range(10)]
    await asyncio.gather(*(manager.record_message("c", m) for m in messages))
    chain = await manager.get_chain("c")
    assert chain is not None
    assert {m.message_id for m in chain.active.messages} == {m.id for m in messages}
