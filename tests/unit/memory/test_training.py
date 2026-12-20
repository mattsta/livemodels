"""
Tests for memory training source.
"""

from datetime import datetime

import pytest

from livemodels.memory.adapter import MemoryTrainingAdapter
from livemodels.memory.state import MemoryBlock, MemoryChain, MemoryMessage
from livemodels.memory.store import SQLiteMemoryStore
from livemodels.memory.training import MemoryTrainingOptions, MemoryTrainingSource
from livemodels.training.formatter import TrainingFormatter


def _message(role: str, content: str, msg_id: str) -> MemoryMessage:
    return MemoryMessage(
        role=role,
        content=content,
        message_id=msg_id,
        timestamp=datetime.now(),
        token_count=len(content.split()),
    )


@pytest.mark.asyncio
async def test_memory_training_selects_consolidated_blocks() -> None:
    store = SQLiteMemoryStore("sqlite+aiosqlite:///:memory:")
    await store.initialize()

    consolidated = MemoryBlock(
        messages=[_message("user", "Q1", "u1"), _message("assistant", "A1", "a1")],
        tokens_processed=3,
        is_consolidated=True,
        num_original_blocks=2,
    )
    high_res = MemoryBlock(
        messages=[_message("user", "Q2", "u2"), _message("assistant", "A2", "a2")],
        tokens_processed=3,
        is_consolidated=False,
        num_original_blocks=1,
    )
    chain = MemoryChain(conversation_id="conv-1", historical_blocks=[high_res, consolidated])
    await store.save_chain(chain)

    adapter = MemoryTrainingAdapter(TrainingFormatter())
    source = MemoryTrainingSource(
        store=store,
        adapter=adapter,
        options=MemoryTrainingOptions(
            max_blocks_per_run=2,
            include_consolidated=True,
            include_high_res=False,
        ),
    )

    batch = await source.load_examples()
    assert batch.blocks_selected == 1
    assert all(example.metadata["memory_is_consolidated"] for example in batch.examples)


@pytest.mark.asyncio
async def test_memory_training_respects_reuse_window() -> None:
    store = SQLiteMemoryStore("sqlite+aiosqlite:///:memory:")
    await store.initialize()

    block = MemoryBlock(
        messages=[_message("user", "Q1", "u1"), _message("assistant", "A1", "a1")],
        tokens_processed=3,
        is_consolidated=True,
        num_original_blocks=1,
        metadata={"last_used_at": datetime.now().isoformat()},
    )
    chain = MemoryChain(conversation_id="conv-2", historical_blocks=[block])
    await store.save_chain(chain)

    adapter = MemoryTrainingAdapter(TrainingFormatter())
    source = MemoryTrainingSource(
        store=store,
        adapter=adapter,
        options=MemoryTrainingOptions(
            max_blocks_per_run=2,
            include_consolidated=True,
            include_high_res=False,
            min_reuse_seconds=60 * 60,
        ),
    )

    batch = await source.load_examples()
    assert batch.blocks_selected == 0
    assert batch.examples == []
