"""
Tests for core conversation data models.

Tests cover:
- Message creation and serialization
- Conversation lifecycle
- Feedback and correction handling
- Edge cases and validation
"""

from datetime import datetime

from livemodels.core.conversation import Conversation, Message


class TestMessage:
    """Tests for the Message dataclass."""

    def test_message_creation(self) -> None:
        """Test basic message creation with defaults."""
        msg = Message(role="user", content="Hello!")

        assert msg.role == "user"
        assert msg.content == "Hello!"
        assert msg.id is not None
        assert len(msg.id) == 36  # UUID format
        assert isinstance(msg.timestamp, datetime)
        assert msg.metadata == {}
        assert msg.feedback is None
        assert msg.correction is None

    def test_message_with_metadata(self) -> None:
        """Test message creation with custom metadata."""
        metadata = {"tokens": 10, "latency_ms": 150.5}
        msg = Message(role="assistant", content="Hi there!", metadata=metadata)

        assert msg.metadata == metadata
        assert msg.metadata["tokens"] == 10

    def test_message_serialization(self) -> None:
        """Test message to_dict and from_dict roundtrip."""
        original = Message(
            role="user",
            content="Test message",
            metadata={"key": "value"},
        )

        # Serialize
        data = original.to_dict()
        assert data["role"] == "user"
        assert data["content"] == "Test message"
        assert "timestamp" in data
        assert isinstance(data["timestamp"], str)  # ISO format

        # Deserialize
        restored = Message.from_dict(data)
        assert restored.role == original.role
        assert restored.content == original.content
        assert restored.id == original.id
        assert restored.metadata == original.metadata

    def test_message_with_feedback(self) -> None:
        """Test adding feedback to a message."""
        msg = Message(role="assistant", content="Response")
        msg_with_feedback = msg.with_feedback("positive")

        # Original unchanged (immutability)
        assert msg.feedback is None

        # New instance has feedback
        assert msg_with_feedback.feedback == "positive"
        assert msg_with_feedback.content == msg.content

    def test_message_with_correction(self) -> None:
        """Test adding a correction to a message."""
        msg = Message(role="assistant", content="Wrong answer")
        corrected = msg.with_correction("Right answer")

        assert msg.correction is None
        assert corrected.correction == "Right answer"


class TestConversation:
    """Tests for the Conversation dataclass."""

    def test_conversation_creation(self) -> None:
        """Test basic conversation creation."""
        conv = Conversation()

        assert conv.id is not None
        assert len(conv.id) == 36  # UUID
        assert conv.messages == []
        assert isinstance(conv.created_at, datetime)
        assert conv.metadata == {}
        assert conv.outcome is None

    def test_add_message(self) -> None:
        """Test adding messages to conversation."""
        conv = Conversation()

        msg1 = conv.add_message("user", "Hello")
        assert len(conv.messages) == 1
        assert conv.messages[0] == msg1
        assert msg1.role == "user"

        msg2 = conv.add_message("assistant", "Hi there!")
        assert len(conv.messages) == 2
        assert conv.messages[1] == msg2

    def test_add_message_with_metadata(self) -> None:
        """Test adding messages with custom metadata."""
        conv = Conversation()
        msg = conv.add_message("user", "Test", metadata={"source": "cli"})

        assert msg.metadata["source"] == "cli"

    def test_to_messages_list(self) -> None:
        """Test conversion to OpenAI format."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi!")

        messages_list = conv.to_messages_list()

        assert len(messages_list) == 2
        assert messages_list[0] == {"role": "user", "content": "Hello"}
        assert messages_list[1] == {"role": "assistant", "content": "Hi!"}

    def test_conversation_serialization(self) -> None:
        """Test conversation to_dict and from_dict roundtrip."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi!")
        conv.outcome = "resolved"

        # Serialize
        data = conv.to_dict()
        assert data["id"] == conv.id
        assert len(data["messages"]) == 2
        assert data["outcome"] == "resolved"

        # Deserialize
        restored = Conversation.from_dict(data)
        assert restored.id == conv.id
        assert len(restored.messages) == 2
        assert restored.messages[0].content == "Hello"
        assert restored.outcome == "resolved"

    def test_get_last_assistant_message(self) -> None:
        """Test getting last assistant message."""
        conv = Conversation()
        conv.add_message("user", "Q1")
        conv.add_message("assistant", "A1")
        conv.add_message("user", "Q2")
        msg2 = conv.add_message("assistant", "A2")

        last = conv.get_last_assistant_message()
        assert last == msg2

    def test_get_last_assistant_message_none(self) -> None:
        """Test getting last assistant message when none exist."""
        conv = Conversation()
        conv.add_message("user", "Hello")

        last = conv.get_last_assistant_message()
        assert last is None

    def test_get_last_user_message(self) -> None:
        """Test getting last user message."""
        conv = Conversation()
        conv.add_message("user", "Q1")
        conv.add_message("assistant", "A1")
        msg2 = conv.add_message("user", "Q2")

        last = conv.get_last_user_message()
        assert last == msg2

    def test_conversation_length(self) -> None:
        """Test conversation length operator."""
        conv = Conversation()
        assert len(conv) == 0

        conv.add_message("user", "Hello")
        assert len(conv) == 1

        conv.add_message("assistant", "Hi!")
        assert len(conv) == 2

    def test_conversation_with_metadata(self) -> None:
        """Test conversation-level metadata."""
        conv = Conversation(metadata={"user_id": "123", "session": "abc"})

        assert conv.metadata["user_id"] == "123"
        assert conv.metadata["session"] == "abc"
