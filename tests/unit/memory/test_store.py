"""
Tests for memory store persistence.
"""

import pytest

from livemodels.memory.state import MemoryChain
from livemodels.memory.store import SQLiteMemoryStore


@pytest.mark.asyncio
async def test_memory_store_roundtrip() -> None:
    store = SQLiteMemoryStore("sqlite+aiosqlite:///:memory:")
    await store.initialize()

    chain = MemoryChain(conversation_id="conv-1")
    await store.save_chain(chain)

    loaded = await store.get_chain("conv-1")
    assert loaded is not None
    assert loaded.conversation_id == chain.conversation_id


@pytest.mark.asyncio
async def test_memory_store_list_and_delete() -> None:
    store = SQLiteMemoryStore("sqlite+aiosqlite:///:memory:")
    await store.initialize()

    await store.save_chain(MemoryChain(conversation_id="conv-1"))
    await store.save_chain(MemoryChain(conversation_id="conv-2"))

    summaries = await store.list_chains()
    ids = {summary.conversation_id for summary in summaries}
    assert {"conv-1", "conv-2"}.issubset(ids)

    deleted = await store.delete_chain("conv-1")
    assert deleted is True
    assert await store.get_chain("conv-1") is None
