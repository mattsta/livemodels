"""
Memory state models for LiveModels.

Defines the durable memory chain, block, and message snapshots used for
policy-driven memory operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from livemodels.core.conversation import Message


@dataclass
class MemoryMessage:
    """Snapshot of a conversation message stored in memory."""

    role: Literal["system", "user", "assistant"]
    content: str
    message_id: str
    timestamp: datetime
    metadata: dict[str, Any] = field(default_factory=dict)
    feedback: Literal["positive", "negative"] | None = None
    correction: str | None = None
    token_count: int = 0

    @classmethod
    def from_message(cls, message: Message, token_count: int) -> MemoryMessage:
        """Create a memory snapshot from a conversation message."""
        return cls(
            role=message.role,
            content=message.content,
            message_id=message.id,
            timestamp=message.timestamp,
            metadata=message.metadata,
            feedback=message.feedback,
            correction=message.correction,
            token_count=token_count,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict."""
        return {
            "role": self.role,
            "content": self.content,
            "message_id": self.message_id,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "feedback": self.feedback,
            "correction": self.correction,
            "token_count": self.token_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryMessage:
        """Deserialize from dict."""
        data_copy = data.copy()
        if "timestamp" in data_copy and isinstance(data_copy["timestamp"], str):
            data_copy["timestamp"] = datetime.fromisoformat(data_copy["timestamp"])
        return cls(**data_copy)


@dataclass
class ActiveMemory:
    """Active memory segment being built before sealing."""

    messages: list[MemoryMessage] = field(default_factory=list)
    tokens_processed: int = 0
    started_at: datetime = field(default_factory=datetime.now)
    custom_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict."""
        return {
            "messages": [msg.to_dict() for msg in self.messages],
            "tokens_processed": self.tokens_processed,
            "started_at": self.started_at.isoformat(),
            "custom_metadata": self.custom_metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActiveMemory:
        """Deserialize from dict."""
        data_copy = data.copy()
        if "started_at" in data_copy and isinstance(data_copy["started_at"], str):
            data_copy["started_at"] = datetime.fromisoformat(data_copy["started_at"])
        messages = [MemoryMessage.from_dict(m) for m in data_copy.get("messages", [])]
        return cls(
            messages=messages,
            tokens_processed=data_copy.get("tokens_processed", 0),
            started_at=data_copy.get("started_at", datetime.now()),
            custom_metadata=data_copy.get("custom_metadata", {}),
        )


@dataclass
class MemoryBlock:
    """Sealed memory block that summarizes a segment of conversation."""

    block_id: str = field(default_factory=lambda: str(uuid4()))
    messages: list[MemoryMessage] = field(default_factory=list)
    tokens_processed: int = 0
    is_consolidated: bool = False
    num_original_blocks: int = 1
    created_at: datetime = field(default_factory=datetime.now)
    sealed_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict."""
        return {
            "block_id": self.block_id,
            "messages": [msg.to_dict() for msg in self.messages],
            "tokens_processed": self.tokens_processed,
            "is_consolidated": self.is_consolidated,
            "num_original_blocks": self.num_original_blocks,
            "created_at": self.created_at.isoformat(),
            "sealed_at": self.sealed_at.isoformat(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryBlock:
        """Deserialize from dict."""
        data_copy = data.copy()
        for key in ("created_at", "sealed_at"):
            if key in data_copy and isinstance(data_copy[key], str):
                data_copy[key] = datetime.fromisoformat(data_copy[key])
        messages = [MemoryMessage.from_dict(m) for m in data_copy.get("messages", [])]
        data_copy["messages"] = messages
        return cls(**data_copy)


@dataclass
class MemoryChain:
    """Full memory chain for a conversation."""

    conversation_id: str
    active: ActiveMemory = field(default_factory=ActiveMemory)
    historical_blocks: list[MemoryBlock] = field(default_factory=list)
    version: str = "1.0.0"
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    seals_since_rehearsal: int = 0

    def total_tokens(self) -> int:
        """Return total tokens tracked in this chain."""
        total = self.active.tokens_processed
        total += sum(block.tokens_processed for block in self.historical_blocks)
        return total

    def total_blocks(self) -> int:
        """Return total number of sealed blocks."""
        return len(self.historical_blocks)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict."""
        return {
            "conversation_id": self.conversation_id,
            "active": self.active.to_dict(),
            "historical_blocks": [block.to_dict() for block in self.historical_blocks],
            "version": self.version,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "seals_since_rehearsal": self.seals_since_rehearsal,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryChain:
        """Deserialize from dict."""
        data_copy = data.copy()
        for key in ("created_at", "updated_at"):
            if key in data_copy and isinstance(data_copy[key], str):
                data_copy[key] = datetime.fromisoformat(data_copy[key])
        active = ActiveMemory.from_dict(data_copy.get("active", {}))
        blocks = [MemoryBlock.from_dict(b) for b in data_copy.get("historical_blocks", [])]
        return cls(
            conversation_id=data_copy["conversation_id"],
            active=active,
            historical_blocks=blocks,
            version=data_copy.get("version", "1.0.0"),
            created_at=data_copy.get("created_at", datetime.now()),
            updated_at=data_copy.get("updated_at", datetime.now()),
            seals_since_rehearsal=data_copy.get("seals_since_rehearsal", 0),
        )
