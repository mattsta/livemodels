"""
Tests for conversation repository.

Tests cover:
- CRUD operations
- Querying with filters
- Serialization/deserialization
- Edge cases
"""

from collections.abc import AsyncIterator
from datetime import datetime, timedelta

import pytest

from livemodels.core.conversation import Conversation
from livemodels.storage.conversations import ConversationRepository


@pytest.fixture
async def repo() -> AsyncIterator[ConversationRepository]:
    """Create an in-memory repository for testing."""
    repo = ConversationRepository("sqlite+aiosqlite:///:memory:")
    await repo.initialize()
    try:
        yield repo
    finally:
        await repo.close()


@pytest.fixture
def sample_conversation() -> Conversation:
    """Create a sample conversation for testing."""
    conv = Conversation()
    conv.add_message("user", "Hello")
    conv.add_message("assistant", "Hi there!")
    conv.add_message("user", "How are you?")
    conv.add_message("assistant", "I'm doing well, thanks!")
    return conv


class TestConversationRepository:
    """Tests for ConversationRepository."""

    async def test_initialize(self, repo: ConversationRepository) -> None:
        """Test repository initialization creates schema."""
        # Should not raise
        await repo.initialize()

    async def test_save_and_get(
        self,
        repo: ConversationRepository,
        sample_conversation: Conversation,
    ) -> None:
        """Test saving and retrieving a conversation."""
        # Save
        await repo.save(sample_conversation)

        # Retrieve
        loaded = await repo.get(sample_conversation.id)

        assert loaded is not None
        assert loaded.id == sample_conversation.id
        assert len(loaded.messages) == len(sample_conversation.messages)
        assert loaded.messages[0].content == "Hello"
        assert loaded.messages[-1].content == "I'm doing well, thanks!"

    async def test_get_nonexistent(self, repo: ConversationRepository) -> None:
        """Test retrieving non-existent conversation returns None."""
        result = await repo.get("nonexistent-id")
        assert result is None

    async def test_save_update(
        self,
        repo: ConversationRepository,
        sample_conversation: Conversation,
    ) -> None:
        """Test updating an existing conversation."""
        # Save initial
        await repo.save(sample_conversation)

        # Add more messages
        sample_conversation.add_message("user", "Goodbye!")
        sample_conversation.outcome = "resolved"

        # Save again
        await repo.save(sample_conversation)

        # Retrieve
        loaded = await repo.get(sample_conversation.id)

        assert loaded is not None
        assert len(loaded.messages) == 5
        assert loaded.messages[-1].content == "Goodbye!"
        assert loaded.outcome == "resolved"

    async def test_list_recent(self, repo: ConversationRepository) -> None:
        """Test listing recent conversations."""
        # Create and save multiple conversations
        convs = []
        for i in range(5):
            conv = Conversation()
            conv.add_message("user", f"Message {i}")
            await repo.save(conv)
            convs.append(conv)

        # List recent
        recent = await repo.list_recent(limit=3)

        assert len(recent) == 3
        # Should be in reverse chronological order
        assert recent[0].id == convs[-1].id
        assert recent[1].id == convs[-2].id

    async def test_list_for_training(self, repo: ConversationRepository) -> None:
        """Test filtering conversations for training."""
        # Create conversations with different outcomes
        conv1 = Conversation()
        conv1.add_message("user", "Q1")
        conv1.add_message("assistant", "A1")
        conv1.outcome = "resolved"
        await repo.save(conv1)

        conv2 = Conversation()
        conv2.add_message("user", "Q2")
        conv2.add_message("assistant", "A2")
        conv2.outcome = "abandoned"
        await repo.save(conv2)

        conv3 = Conversation()
        conv3.add_message("user", "Q3")
        conv3.add_message("assistant", "A3")
        conv3.outcome = "resolved"
        await repo.save(conv3)

        # Filter by outcome
        resolved = await repo.list_for_training(outcome="resolved")

        assert len(resolved) == 2
        assert all(c.outcome == "resolved" for c in resolved)

    async def test_list_for_training_since(self, repo: ConversationRepository) -> None:
        """Test filtering conversations by time."""
        # Create old conversation
        old_conv = Conversation()
        old_conv.created_at = datetime.now() - timedelta(days=10)
        old_conv.add_message("user", "Old message")
        await repo.save(old_conv)

        # Create recent conversation
        recent_conv = Conversation()
        recent_conv.add_message("user", "Recent message")
        await repo.save(recent_conv)

        # Filter by time
        since = datetime.now() - timedelta(days=1)
        recent = await repo.list_for_training(since=since)

        assert len(recent) == 1
        assert recent[0].id == recent_conv.id

    async def test_count(self, repo: ConversationRepository) -> None:
        """Test counting conversations."""
        assert await repo.count() == 0

        # Add conversations
        for i in range(3):
            conv = Conversation()
            conv.add_message("user", f"Message {i}")
            await repo.save(conv)

        assert await repo.count() == 3

    async def test_delete(
        self,
        repo: ConversationRepository,
        sample_conversation: Conversation,
    ) -> None:
        """Test deleting a conversation."""
        await repo.save(sample_conversation)
        assert await repo.get(sample_conversation.id) is not None

        # Delete
        deleted = await repo.delete(sample_conversation.id)
        assert deleted is True

        # Should be gone
        assert await repo.get(sample_conversation.id) is None

    async def test_delete_nonexistent(self, repo: ConversationRepository) -> None:
        """Test deleting non-existent conversation returns False."""
        deleted = await repo.delete("nonexistent-id")
        assert deleted is False

    async def test_message_feedback_persistence(
        self,
        repo: ConversationRepository,
    ) -> None:
        """Test that message feedback is persisted."""
        conv = Conversation()
        msg = conv.add_message("assistant", "Response")
        msg.feedback = "positive"

        await repo.save(conv)

        loaded = await repo.get(conv.id)
        assert loaded is not None
        assert loaded.messages[0].feedback == "positive"

    async def test_message_correction_persistence(
        self,
        repo: ConversationRepository,
    ) -> None:
        """Test that message corrections are persisted."""
        conv = Conversation()
        msg = conv.add_message("assistant", "Wrong")
        msg.correction = "Right"

        await repo.save(conv)

        loaded = await repo.get(conv.id)
        assert loaded is not None
        assert loaded.messages[0].correction == "Right"
