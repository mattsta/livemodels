"""
Database schema (SQLAlchemy 2.0 typed declarative models).

Tables:

* ``conversations`` / ``messages``: chat history with feedback and corrections
* ``training_examples``: preference pairs (chosen/rejected rows linked by ``pair_id``)
* ``training_queue``: leased queue of examples for the background worker
  (defined in :mod:`livemodels.training.queue`)
* ``training_runs``: lineage, metrics and evaluation for every training run
* ``training_state``: small JSON blobs (scheduler state, promoted adapter,
  experiment state, schema version)
* ``memory_chains``: [experimental] per-conversation memory
* ``model_versions``: consolidated base models

All tables are created idempotently by ``livemodels init`` (and on first use).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class ConversationRecord(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    outcome: Mapped[str | None] = mapped_column(String(20), index=True)

    messages: Mapped[list[MessageRecord]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageRecord.created_at",
    )

    __table_args__ = (Index("ix_conversations_outcome_created", "outcome", "created_at"),)


class MessageRecord(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    feedback: Mapped[str | None] = mapped_column(String(20))
    correction: Mapped[str | None] = mapped_column(Text)

    conversation: Mapped[ConversationRecord] = relationship(back_populates="messages")

    __table_args__ = (
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        Index("ix_messages_feedback", "feedback"),
    )


class TrainingExampleRecord(Base):
    """One side (chosen or rejected) of a preference pair."""

    __tablename__ = "training_examples"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id"), index=True
    )
    message_id: Mapped[str] = mapped_column(String(36), ForeignKey("messages.id"))
    prompt: Mapped[str] = mapped_column(Text)
    completion: Mapped[str] = mapped_column(Text)
    quality_score: Mapped[float | None] = mapped_column(Float)
    is_approved: Mapped[str] = mapped_column(String(10), default="pending")
    preference_type: Mapped[str | None] = mapped_column(String(20))  # chosen/rejected
    pair_id: Mapped[str | None] = mapped_column(String(36), index=True)
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime)

    __table_args__ = (
        Index("ix_training_approved_created", "is_approved", "created_at"),
        Index("ix_training_preference", "preference_type", "pair_id"),
    )


class TrainingStateRecord(Base):
    __tablename__ = "training_state"

    key: Mapped[str] = mapped_column(String(255), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )


class TrainingRunRecord(Base):
    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_type: Mapped[str] = mapped_column(String(20), index=True)  # sft/dpo/auto_sft/consolidation
    status: Mapped[str] = mapped_column(String(20), index=True)
    base_model_path: Mapped[str | None] = mapped_column(String(500))
    output_path: Mapped[str | None] = mapped_column(String(500))
    trigger_reason: Mapped[str | None] = mapped_column(String(200))
    examples_total: Mapped[int | None] = mapped_column(Integer)
    examples_used: Mapped[int | None] = mapped_column(Integer)
    pairs_total: Mapped[int | None] = mapped_column(Integer)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    validation_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime)

    __table_args__ = (
        Index("ix_training_runs_type_status", "run_type", "status"),
        Index("ix_training_runs_created", "created_at"),
    )


class MemoryChainRecord(Base):
    __tablename__ = "memory_chains"

    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True
    )
    state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_blocks: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, onupdate=datetime.now
    )

    __table_args__ = (Index("ix_memory_chains_updated", "updated_at"),)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(String(50), primary_key=True)
    model_type: Mapped[str] = mapped_column(String(20), index=True)  # base/lora
    path: Mapped[str] = mapped_column(String(500))
    is_current: Mapped[str] = mapped_column(String(10), default="false", index=True)
    parent_version: Mapped[str | None] = mapped_column(String(50))
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)

    __table_args__ = (Index("ix_models_type_current", "model_type", "is_current"),)
