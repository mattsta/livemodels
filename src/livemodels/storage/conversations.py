"""
Repository for conversation persistence.

Implements the Repository pattern for conversation storage, providing a clean
interface for CRUD operations while hiding database implementation details.

Design Principles:
- Single Responsibility: Only handles conversation persistence
- Dependency Inversion: Clients depend on abstract Repository, not SQLAlchemy
- Testability: Can be mocked or replaced with in-memory implementation
- Async: All operations are async for non-blocking I/O
"""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from livemodels.core.conversation import Conversation, Message
from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base, ConversationRecord, MessageRecord


class ConversationRepository:
    """
    Repository for managing conversation persistence.

    Provides CRUD operations for conversations with async/await support.
    Handles conversion between domain models (Conversation, Message) and
    database records (ConversationRecord, MessageRecord).

    Example:
        >>> repo = ConversationRepository("sqlite+aiosqlite:///db.sqlite")
        >>> await repo.initialize()
        >>> await repo.save(conversation)
        >>> loaded = await repo.get(conversation.id)
    """

    def __init__(self, db_url: str):
        """
        Initialize repository with database URL.

        Args:
            db_url: SQLAlchemy database URL (must support async)
        """
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)

    async def initialize(self) -> None:
        """
        Initialize database schema.

        Creates all tables if they don't exist. Idempotent.
        """
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def save(self, conversation: Conversation) -> None:
        """
        Save or update a conversation.

        Args:
            conversation: Conversation to persist
        """
        async with self.async_session() as session:
            # Check if conversation exists
            existing = await session.get(ConversationRecord, conversation.id)

            if existing:
                # Update existing
                existing.updated_at = datetime.now()
                existing.extra_metadata = conversation.metadata
                existing.outcome = conversation.outcome

                # Update messages (simple approach: delete and recreate)
                # Use explicit query to avoid lazy loading issues
                from sqlalchemy import delete as sql_delete

                await session.execute(
                    sql_delete(MessageRecord).where(
                        MessageRecord.conversation_id == conversation.id
                    )
                )
            else:
                # Create new
                existing = ConversationRecord(
                    id=conversation.id,
                    created_at=conversation.created_at,
                    extra_metadata=conversation.metadata,
                    outcome=conversation.outcome,
                )
                session.add(existing)

            # Add all messages
            for msg in conversation.messages:
                msg_record = MessageRecord(
                    id=msg.id,
                    conversation_id=conversation.id,
                    role=msg.role,
                    content=msg.content,
                    created_at=msg.timestamp,
                    extra_metadata=msg.metadata,
                    feedback=msg.feedback,
                    correction=msg.correction,
                )
                session.add(msg_record)

            await session.commit()

    async def get(self, conversation_id: str) -> Conversation | None:
        """
        Retrieve a conversation by ID.

        Args:
            conversation_id: Conversation identifier

        Returns:
            Conversation if found, None otherwise
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(ConversationRecord)
                .options(selectinload(ConversationRecord.messages))
                .where(ConversationRecord.id == conversation_id)
            )
            record = result.scalar_one_or_none()

            if not record:
                return None

            return self._to_domain(record)

    async def list_recent(self, limit: int = 100, offset: int = 0) -> list[Conversation]:
        """
        List recent conversations.

        Args:
            limit: Maximum number to return
            offset: Number to skip

        Returns:
            List of conversations, newest first
        """
        async with self.async_session() as session:
            result = await session.execute(
                select(ConversationRecord)
                .options(selectinload(ConversationRecord.messages))
                .order_by(ConversationRecord.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            records = result.scalars().all()

            return [self._to_domain(r) for r in records]

    async def list_for_training(
        self,
        since: datetime | None = None,
        outcome: str | None = None,
        limit: int | None = None,
    ) -> list[Conversation]:
        """
        List conversations eligible for training.

        Args:
            since: Only include conversations after this time
            outcome: Filter by outcome (resolved/abandoned/ongoing)
            limit: Maximum number to return

        Returns:
            List of conversations matching criteria
        """
        async with self.async_session() as session:
            query = select(ConversationRecord).options(selectinload(ConversationRecord.messages))

            if since:
                query = query.where(ConversationRecord.created_at >= since)

            if outcome:
                query = query.where(ConversationRecord.outcome == outcome)

            query = query.order_by(ConversationRecord.created_at.desc())

            if limit:
                query = query.limit(limit)

            result = await session.execute(query)
            records = result.scalars().all()

            return [self._to_domain(r) for r in records]

    async def count(self, since: datetime | None = None) -> int:
        """
        Count total conversations.

        Args:
            since: Only count conversations after this time

        Returns:
            Number of conversations
        """
        async with self.async_session() as session:
            from sqlalchemy import func

            query = select(func.count(ConversationRecord.id))

            if since:
                query = query.where(ConversationRecord.created_at >= since)

            result = await session.execute(query)
            return result.scalar_one()

    async def delete(self, conversation_id: str) -> bool:
        """
        Delete a conversation and its messages.

        Args:
            conversation_id: Conversation to delete

        Returns:
            True if deleted, False if not found
        """
        async with self.async_session() as session:
            record = await session.get(ConversationRecord, conversation_id)
            if not record:
                return False

            await session.delete(record)
            await session.commit()
            return True

    def _to_domain(self, record: ConversationRecord) -> Conversation:
        """
        Convert database record to domain model.

        Args:
            record: Database record

        Returns:
            Domain Conversation object
        """
        messages = [
            Message(
                role=m.role,  # type: ignore
                content=m.content,
                id=m.id,
                timestamp=m.created_at,
                metadata=m.extra_metadata or {},
                feedback=m.feedback,  # type: ignore
                correction=m.correction,
            )
            for m in sorted(record.messages, key=lambda x: x.created_at)
        ]

        return Conversation(
            id=record.id,
            messages=messages,
            created_at=record.created_at,
            metadata=record.extra_metadata or {},
            outcome=record.outcome,  # type: ignore
        )

    async def close(self) -> None:
        """Close database connection. Call on shutdown."""
        await self.engine.dispose()
