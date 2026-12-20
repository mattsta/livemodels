"""
Tests for training queue.

Tests cover:
- FIFO ordering
- Priority handling
- Batch operations
- Statistics
"""

import pytest

from livemodels.training.formatter import TrainingExample
from livemodels.training.queue import SQLiteTrainingQueue


@pytest.fixture
async def queue() -> SQLiteTrainingQueue:
    """Create an in-memory queue for testing."""
    q = SQLiteTrainingQueue("sqlite+aiosqlite:///:memory:")
    await q.initialize()
    try:
        yield q
    finally:
        await q.close()


@pytest.fixture
def sample_examples() -> list[TrainingExample]:
    """Create sample training examples."""
    return [
        TrainingExample(f"prompt {i}", f"completion {i}", f"conv-{i}", f"msg-{i}")
        for i in range(10)
    ]


class TestSQLiteTrainingQueue:
    """Tests for SQLiteTrainingQueue."""

    async def test_enqueue_and_dequeue(self, queue: SQLiteTrainingQueue) -> None:
        """Test basic enqueue and dequeue."""
        example = TrainingExample("prompt", "completion", "conv-1", "msg-1")

        await queue.enqueue(example)
        assert await queue.size() == 1

        batch = await queue.dequeue_batch(1)
        assert len(batch) == 1
        assert batch[0].prompt == "prompt"
        assert await queue.size() == 0

    async def test_fifo_ordering(
        self,
        queue: SQLiteTrainingQueue,
        sample_examples: list[TrainingExample],
    ) -> None:
        """Test that queue is FIFO within same priority."""
        # Enqueue in order
        for ex in sample_examples[:5]:
            await queue.enqueue(ex)

        # Dequeue - should come out in same order
        batch = await queue.dequeue_batch(5)

        assert len(batch) == 5
        for i, ex in enumerate(batch):
            assert ex.message_id == f"msg-{i}"

    async def test_priority_ordering(self, queue: SQLiteTrainingQueue) -> None:
        """Test that high priority examples come first."""
        ex_low = TrainingExample("p", "c", "conv-1", "msg-low")
        ex_normal = TrainingExample("p", "c", "conv-1", "msg-normal")
        ex_high = TrainingExample("p", "c", "conv-1", "msg-high")

        # Enqueue in reverse priority order
        await queue.enqueue(ex_low, priority="low")
        await queue.enqueue(ex_normal, priority="normal")
        await queue.enqueue(ex_high, priority="high")

        # Dequeue - high should come first
        batch = await queue.dequeue_batch(3)

        assert batch[0].message_id == "msg-high"
        assert batch[1].message_id == "msg-normal"
        assert batch[2].message_id == "msg-low"

    async def test_batch_smaller_than_size(self, queue: SQLiteTrainingQueue) -> None:
        """Test dequeue when queue has fewer items than requested."""
        ex1 = TrainingExample("p1", "c1", "conv-1", "msg-1")
        ex2 = TrainingExample("p2", "c2", "conv-1", "msg-2")

        await queue.enqueue(ex1)
        await queue.enqueue(ex2)

        # Request 10 but only 2 available
        batch = await queue.dequeue_batch(10)

        assert len(batch) == 2

    async def test_dequeue_empty_queue(self, queue: SQLiteTrainingQueue) -> None:
        """Test dequeuing from empty queue returns empty list."""
        batch = await queue.dequeue_batch(10)
        assert batch == []

    async def test_peek(
        self,
        queue: SQLiteTrainingQueue,
        sample_examples: list[TrainingExample],
    ) -> None:
        """Test peeking at examples without removing."""
        for ex in sample_examples[:3]:
            await queue.enqueue(ex)

        # Peek at examples
        peeked = await queue.peek(2)
        assert len(peeked) == 2

        # Queue size unchanged
        assert await queue.size() == 3

        # Peeked examples match what we'd dequeue
        batch = await queue.dequeue_batch(2)
        assert batch[0].message_id == peeked[0].message_id
        assert batch[1].message_id == peeked[1].message_id

    async def test_size(
        self,
        queue: SQLiteTrainingQueue,
        sample_examples: list[TrainingExample],
    ) -> None:
        """Test size tracking."""
        assert await queue.size() == 0

        for i, ex in enumerate(sample_examples[:5], 1):
            await queue.enqueue(ex)
            assert await queue.size() == i

    async def test_clear(
        self,
        queue: SQLiteTrainingQueue,
        sample_examples: list[TrainingExample],
    ) -> None:
        """Test clearing queue."""
        for ex in sample_examples[:5]:
            await queue.enqueue(ex)

        assert await queue.size() == 5

        cleared = await queue.clear()
        assert cleared == 5
        assert await queue.size() == 0

    async def test_get_stats(self, queue: SQLiteTrainingQueue) -> None:
        """Test queue statistics."""
        # Add examples with different priorities
        await queue.enqueue(TrainingExample("p", "c", "c1", "m1"), priority="high")
        await queue.enqueue(TrainingExample("p", "c", "c1", "m2"), priority="normal")
        await queue.enqueue(TrainingExample("p", "c", "c1", "m3"), priority="normal")
        await queue.enqueue(TrainingExample("p", "c", "c1", "m4"), priority="low")

        stats = await queue.get_stats()

        assert stats["total_size"] == 4
        assert stats["priority"]["high"] == 1
        assert stats["priority"]["normal"] == 2
        assert stats["priority"]["low"] == 1
        assert stats["oldest_example"] is not None

    async def test_serialization_roundtrip(self, queue: SQLiteTrainingQueue) -> None:
        """Test that examples survive serialization."""
        original = TrainingExample(
            prompt="Test prompt",
            completion="Test completion",
            conversation_id="conv-123",
            message_id="msg-456",
            metadata={"score": 0.9, "feedback": "positive"},
        )

        await queue.enqueue(original)
        batch = await queue.dequeue_batch(1)

        restored = batch[0]
        assert restored.prompt == original.prompt
        assert restored.completion == original.completion
        assert restored.conversation_id == original.conversation_id
        assert restored.message_id == original.message_id
        assert restored.metadata == original.metadata

    async def test_idempotent_enqueue(self, queue: SQLiteTrainingQueue) -> None:
        """Test that duplicate enqueues do not create duplicate records."""
        example = TrainingExample("prompt", "completion", "conv-1", "msg-1")

        await queue.enqueue(example)
        await queue.enqueue(example)  # Duplicate

        assert await queue.size() == 1

    async def test_enqueue_upsert_updates_data_and_priority(
        self, queue: SQLiteTrainingQueue
    ) -> None:
        """Test that duplicate enqueues upsert record data and upgrade priority."""
        ex1 = TrainingExample("prompt", "completion-v1", "conv-1", "msg-1")
        ex2 = TrainingExample("prompt", "completion-v2", "conv-1", "msg-1", metadata={"v": 2})

        await queue.enqueue(ex1, priority="low")
        await queue.enqueue(ex2, priority="high")

        peeked = await queue.peek(1)
        assert len(peeked) == 1
        assert peeked[0].completion == "completion-v2"
        assert peeked[0].metadata.get("v") == 2

        stats = await queue.get_stats()
        assert stats["priority"]["high"] == 1

    async def test_upsert_resets_reserved_to_pending(self, queue: SQLiteTrainingQueue) -> None:
        """Test that an upsert makes a reserved record eligible again and prevents stale ack."""
        ex1 = TrainingExample("prompt", "completion-v1", "conv-1", "msg-1")
        await queue.enqueue(ex1)

        reserved = await queue.reserve_batch(1)
        assert len(reserved) == 1
        record_id = reserved[0].id

        ex2 = TrainingExample("prompt", "completion-v2", "conv-1", "msg-1")
        await queue.enqueue(ex2, priority="high")

        # The upsert should reset the record to pending, so acking the original
        # reservation should not delete it.
        removed = await queue.ack([record_id])
        assert removed == 0
        assert await queue.size() == 1

    async def test_reserve_and_ack(self, queue: SQLiteTrainingQueue) -> None:
        """Test reserving and acknowledging items."""
        ex1 = TrainingExample("p1", "c1", "conv-1", "msg-1")
        ex2 = TrainingExample("p2", "c2", "conv-1", "msg-2")
        ex3 = TrainingExample("p3", "c3", "conv-1", "msg-3")

        await queue.enqueue(ex1)
        await queue.enqueue(ex2)
        await queue.enqueue(ex3)

        reserved = await queue.reserve_batch(2)
        assert len(reserved) == 2
        assert all(item.status == "reserved" for item in reserved)
        assert await queue.size() == 1  # Only pending counted

        removed = await queue.ack([item.id for item in reserved])
        assert removed == 2
        assert await queue.size() == 1

    async def test_release_and_discard(self, queue: SQLiteTrainingQueue) -> None:
        """Test releasing reserved items and discarding."""
        ex1 = TrainingExample("p1", "c1", "conv-1", "msg-1")
        ex2 = TrainingExample("p2", "c2", "conv-1", "msg-2")

        await queue.enqueue(ex1)
        await queue.enqueue(ex2)

        reserved = await queue.reserve_batch(2)
        assert await queue.size() == 0

        released = await queue.release([reserved[0].id])
        assert released == 1
        assert await queue.size() == 1

        discarded = await queue.discard([reserved[1].id])
        assert discarded == 1
        stats = await queue.get_stats()
        assert stats["discarded_size"] == 1
