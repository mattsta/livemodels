"""
Tests for training integration (conversation handler update semantics).

These tests focus on correctness for "always-on learning":
- assistant messages are often enqueued before feedback arrives
- later feedback/corrections must update (or discard) the queued example
"""

import pytest

from livemodels.core.conversation import Conversation
from livemodels.core.events import EventBus
from livemodels.training.formatter import TrainingFormatter
from livemodels.training.integration import ConversationHandler
from livemodels.training.queue import SQLiteTrainingQueue


class _DummyStorage:
    async def save(self, conversation: Conversation) -> None:  # pragma: no cover
        # Storage is not the focus of these tests; the handler should still work
        # with save_conversation disabled.
        return None


@pytest.mark.asyncio
async def test_handler_updates_queue_on_feedback_and_correction() -> None:
    queue = SQLiteTrainingQueue("sqlite+aiosqlite:///:memory:")
    await queue.initialize()
    try:
        handler = ConversationHandler(
            storage=_DummyStorage(),  # type: ignore[arg-type]
            training_queue=queue,
            formatter=TrainingFormatter(),
            event_bus=EventBus(),
            auto_enqueue=True,
            save_conversation=False,
        )

        conversation = Conversation()
        conversation.add_message("user", "Hi")
        assistant = conversation.add_message("assistant", "Wrong answer")

        await handler.on_message_added(conversation, assistant)
        assert await queue.size() == 1

        # Negative feedback should discard the queued example.
        assistant.feedback = "negative"
        await handler.on_message_updated(conversation, assistant)
        assert await queue.size() == 0
        stats = await queue.get_stats()
        assert stats["discarded_size"] == 1

        # A correction should resurrect the example and train on corrected text.
        assistant.correction = "Correct answer"
        await handler.on_message_updated(conversation, assistant)
        assert await queue.size() == 1

        peeked = await queue.peek(1)
        assert len(peeked) == 1
        assert "Correct answer" in peeked[0].completion
        stats = await queue.get_stats()
        assert stats["priority"]["high"] == 1
        assert stats["discarded_size"] == 0

    finally:
        await queue.close()
