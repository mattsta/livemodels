"""
Core conversation data models.

This module defines the fundamental data structures for managing conversations
between users and the AI assistant. It follows immutability principles where
possible and provides clean interfaces for conversation management.

Design Principles:
- Single Responsibility: Each class has one clear purpose
- Immutability: Data classes use frozen=True where appropriate
- Type Safety: Comprehensive type hints for all fields
- Testability: Pure data models without dependencies
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4


@dataclass
class Message:
    """
    A single message in a conversation.

    Represents one turn in the conversation, which can be from the user,
    assistant, or system. Messages are immutable after creation to ensure
    conversation history integrity.

    Attributes:
        role: Who sent the message (user, assistant, or system)
        content: The actual message text
        id: Unique identifier for this message
        timestamp: When the message was created
        metadata: Additional arbitrary data (tokens used, latency, etc.)
        feedback: Optional user feedback on this message
        correction: Optional corrected version if user provided one
    """

    role: Literal["system", "user", "assistant"]
    content: str
    id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Feedback signals for preference learning
    feedback: Literal["positive", "negative"] | None = None
    correction: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "role": self.role,
            "content": self.content,
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "feedback": self.feedback,
            "correction": self.correction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        """
        Create Message from dictionary.

        Args:
            data: Dictionary with message data

        Returns:
            Message instance
        """
        data_copy = data.copy()
        if "timestamp" in data_copy and isinstance(data_copy["timestamp"], str):
            data_copy["timestamp"] = datetime.fromisoformat(data_copy["timestamp"])
        return cls(**data_copy)

    def with_feedback(self, feedback: Literal["positive", "negative"]) -> "Message":
        """
        Create a new Message with feedback set.

        Args:
            feedback: The feedback to apply

        Returns:
            New Message instance with feedback
        """
        return replace(self, feedback=feedback)

    def with_correction(self, correction: str) -> "Message":
        """
        Create a new Message with a correction.

        Args:
            correction: The corrected content

        Returns:
            New Message instance with correction
        """
        return replace(self, correction=correction)


@dataclass
class Conversation:
    """
    A conversation thread between user and assistant.

    Manages a sequence of messages with lifecycle metadata. Provides methods
    for adding messages and converting to various formats needed by different
    parts of the system.

    Attributes:
        id: Unique identifier for this conversation
        messages: Ordered list of messages in this conversation
        created_at: When the conversation started
        metadata: Additional arbitrary data
        outcome: Final outcome of the conversation (for outcome tracking)
    """

    id: str = field(default_factory=lambda: str(uuid4()))
    messages: list[Message] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    outcome: Literal["resolved", "abandoned", "ongoing"] | None = None

    def add_message(
        self,
        role: Literal["system", "user", "assistant"],
        content: str,
        **kwargs: Any,
    ) -> Message:
        """
        Add a new message to the conversation.

        Args:
            role: Who is sending the message
            content: The message content
            **kwargs: Additional fields for the Message (metadata, etc.)

        Returns:
            The created Message instance
        """
        msg = Message(role=role, content=content, **kwargs)
        self.messages.append(msg)
        return msg

    def to_messages_list(self) -> list[dict[str, str]]:
        """
        Convert to OpenAI-style messages format.

        Returns:
            List of dicts with 'role' and 'content' keys
        """
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to dictionary for serialization.

        Returns:
            Dictionary representation
        """
        return {
            "id": self.id,
            "messages": [m.to_dict() for m in self.messages],
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Conversation":
        """
        Create Conversation from dictionary.

        Args:
            data: Dictionary with conversation data

        Returns:
            Conversation instance
        """
        data_copy = data.copy()
        if "created_at" in data_copy and isinstance(data_copy["created_at"], str):
            data_copy["created_at"] = datetime.fromisoformat(data_copy["created_at"])
        if "messages" in data_copy:
            data_copy["messages"] = [Message.from_dict(m) for m in data_copy["messages"]]
        return cls(**data_copy)

    def get_last_assistant_message(self) -> Message | None:
        """
        Get the most recent assistant message.

        Returns:
            Last assistant message or None if no assistant messages
        """
        for msg in reversed(self.messages):
            if msg.role == "assistant":
                return msg
        return None

    def get_last_user_message(self) -> Message | None:
        """
        Get the most recent user message.

        Returns:
            Last user message or None if no user messages
        """
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg
        return None

    def __len__(self) -> int:
        """Return number of messages in conversation."""
        return len(self.messages)
