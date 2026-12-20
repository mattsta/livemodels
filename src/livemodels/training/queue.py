"""
Training queue for managing training examples.

Implements a persistent queue for training examples, allowing the training
worker to process examples asynchronously from conversation collection.

Design Principles:
- Interface Segregation: Abstract queue interface for different backends
- Persistence: Queue survives process restarts
- Observable: Queue size and state always queryable
- Self-Managing: Auto-creates tables, handles edge cases
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, case, delete, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base
from livemodels.training.formatter import TrainingExample


class TrainingQueueRecord(Base):
    """Database record for queued training examples."""

    __tablename__ = "training_queue"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    data: Mapped[str] = mapped_column(Text)  # JSON-serialized TrainingExample
    priority: Mapped[str] = mapped_column(String(20), default="normal")  # high/normal/low
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    reserved_at: Mapped[datetime | None] = mapped_column(DateTime, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)


@dataclass
class QueuedTrainingExample:
    """Training example with queue metadata for reservation workflows."""

    id: str
    example: TrainingExample
    priority: str
    status: str
    attempts: int
    created_at: datetime
    reserved_at: datetime | None


class TrainingQueue(ABC):
    """
    Abstract training queue interface.

    Defines the contract for training queues. Different implementations
    can use different backends (SQLite, Redis, etc.) transparently.
    """

    @abstractmethod
    async def enqueue(
        self,
        example: TrainingExample,
        priority: str = "normal",
    ) -> None:
        """
        Add example to queue.

        Args:
            example: Training example to queue
            priority: Priority level (high/normal/low)
        """
        pass

    @abstractmethod
    async def dequeue_batch(self, size: int) -> list[TrainingExample]:
        """
        Retrieve and remove a batch of examples.

        Args:
            size: Maximum batch size

        Returns:
            List of examples (may be smaller than size)
        """
        pass

    @abstractmethod
    async def reserve_batch(
        self,
        size: int,
        lease_seconds: int = 3600,
    ) -> list[QueuedTrainingExample]:
        """
        Reserve a batch of examples for processing without removing them.

        Args:
            size: Maximum batch size
            lease_seconds: Time before a reservation can be reclaimed

        Returns:
            List of queued examples with metadata
        """
        pass

    @abstractmethod
    async def ack(self, ids: list[str]) -> int:
        """
        Acknowledge examples as processed (remove from queue).

        Args:
            ids: Queue record IDs to delete

        Returns:
            Number of records removed
        """
        pass

    @abstractmethod
    async def release(self, ids: list[str], *, refund_attempt: bool = False) -> int:
        """
        Release reserved examples back to pending (optionally refunding the attempt).

        Args:
            ids: Queue record IDs to release

        Returns:
            Number of records updated
        """
        pass

    @abstractmethod
    async def discard(self, ids: list[str]) -> int:
        """
        Mark examples as discarded (removed from pending flow).

        Args:
            ids: Queue record IDs to discard

        Returns:
            Number of records updated
        """
        pass

    @abstractmethod
    async def peek(self, size: int) -> list[TrainingExample]:
        """
        View next examples without removing them.

        Args:
            size: Number to peek

        Returns:
            List of examples
        """
        pass

    @abstractmethod
    async def size(self) -> int:
        """
        Get current queue size.

        Returns:
            Number of examples in queue
        """
        pass

    @abstractmethod
    async def clear(self) -> int:
        """
        Clear all examples from queue.

        Returns:
            Number of examples removed
        """
        pass


class SQLiteTrainingQueue(TrainingQueue):
    """
    SQLite-backed training queue.

    Simple, persistent queue using SQLite. Good for development and
    single-node deployments. For production with high throughput,
    consider RedisTrainingQueue (future implementation).

    Example:
        >>> queue = SQLiteTrainingQueue("sqlite+aiosqlite:///queue.db")
        >>> await queue.initialize()
        >>> await queue.enqueue(example)
        >>> batch = await queue.dequeue_batch(32)
    """

    def __init__(self, db_url: str):
        """
        Initialize queue.

        Args:
            db_url: SQLAlchemy database URL (async)
        """
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)

    async def initialize(self) -> None:
        """Initialize queue schema."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await self._ensure_columns(conn)

    async def _ensure_columns(self, conn: Any) -> None:
        """Ensure required columns exist for reservation workflow."""
        result = await conn.execute(text("PRAGMA table_info(training_queue)"))
        existing = {row[1] for row in result.fetchall()}

        if "status" not in existing:
            await conn.execute(
                text(
                    "ALTER TABLE training_queue "
                    "ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'pending'"
                )
            )
        if "reserved_at" not in existing:
            await conn.execute(text("ALTER TABLE training_queue ADD COLUMN reserved_at DATETIME"))
        if "attempts" not in existing:
            await conn.execute(
                text("ALTER TABLE training_queue ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
            )

    async def enqueue(
        self,
        example: TrainingExample,
        priority: str = "normal",
    ) -> None:
        """
        Add example to queue.

        This operation is idempotent per (conversation_id, message_id). If a record
        already exists, we *upsert*:
        - replace `data` with the latest serialized example
        - upgrade `priority` (high > normal > low)
        - reset status back to `pending` so updated examples can be reprocessed
        """
        async with self.async_session() as session:
            record_id = f"{example.conversation_id}:{example.message_id}"
            data = json.dumps(example.to_dict())

            def normalize_priority(value: str) -> str:
                value_norm = (value or "normal").strip().lower()
                if value_norm not in {"high", "normal", "low"}:
                    return "normal"
                return value_norm

            desired_priority = normalize_priority(priority)

            record = TrainingQueueRecord(
                id=record_id,
                data=data,
                priority=desired_priority,
                status="pending",
                reserved_at=None,
                attempts=0,
            )
            session.add(record)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                existing = await session.get(TrainingQueueRecord, record_id)
                if existing is None:
                    return

                existing.data = data

                priority_rank = {"low": 0, "normal": 1, "high": 2}
                existing_rank = priority_rank.get(existing.priority or "normal", 1)
                desired_rank = priority_rank.get(desired_priority, 1)
                if desired_rank > existing_rank:
                    existing.priority = desired_priority

                # If the example changed (feedback/correction), we want it eligible
                # for selection again, even if it was previously reserved/discarded.
                if existing.status != "pending":
                    existing.status = "pending"
                    existing.reserved_at = None

                await session.commit()

    async def dequeue_batch(self, size: int) -> list[TrainingExample]:
        """Retrieve and remove a batch."""
        async with self.async_session() as session:
            # Priority order: high > normal > low
            # Within priority: oldest first (FIFO)
            result = await session.execute(
                select(TrainingQueueRecord)
                .where(TrainingQueueRecord.status == "pending")
                .order_by(
                    # Priority ordering (high=0, normal=1, low=2)
                    (TrainingQueueRecord.priority == "high").desc(),
                    (TrainingQueueRecord.priority == "normal").desc(),
                    TrainingQueueRecord.created_at.asc(),
                )
                .limit(size)
            )

            records = result.scalars().all()

            if not records:
                return []

            # Parse examples
            examples = []
            for record in records:
                data = json.loads(record.data)
                examples.append(TrainingExample.from_dict(data))

            # Delete from queue
            for record in records:
                await session.delete(record)

            await session.commit()

            return examples

    async def reserve_batch(
        self,
        size: int,
        lease_seconds: int = 3600,
    ) -> list[QueuedTrainingExample]:
        """Reserve a batch for processing without removal."""
        await self._release_stale_reservations(lease_seconds)

        async with self.async_session() as session:
            now = datetime.now()
            result = await session.execute(
                select(TrainingQueueRecord)
                .where(TrainingQueueRecord.status == "pending")
                .order_by(
                    (TrainingQueueRecord.priority == "high").desc(),
                    (TrainingQueueRecord.priority == "normal").desc(),
                    TrainingQueueRecord.created_at.asc(),
                )
                .limit(size)
            )
            records = result.scalars().all()
            if not records:
                return []

            ids = [record.id for record in records]
            # Capture before the UPDATE: SQLAlchemy synchronizes loaded objects, so reading
            # record.attempts afterwards would already include the increment.
            prior_attempts = {record.id: record.attempts for record in records}
            await session.execute(
                update(TrainingQueueRecord)
                .where(TrainingQueueRecord.id.in_(ids))
                .values(
                    status="reserved",
                    reserved_at=now,
                    attempts=TrainingQueueRecord.attempts + 1,
                )
            )
            await session.commit()

            queued = []
            for record in records:
                data = json.loads(record.data)
                queued.append(
                    QueuedTrainingExample(
                        id=record.id,
                        example=TrainingExample.from_dict(data),
                        priority=record.priority,
                        status="reserved",
                        attempts=prior_attempts[record.id] + 1,
                        created_at=record.created_at,
                        reserved_at=now,
                    )
                )

            return queued

    async def ack(self, ids: list[str]) -> int:
        """Delete processed examples from the queue."""
        if not ids:
            return 0
        async with self.async_session() as session:
            result = await session.execute(
                delete(TrainingQueueRecord).where(
                    TrainingQueueRecord.id.in_(ids),
                    TrainingQueueRecord.status == "reserved",
                )
            )
            await session.commit()
            return _rowcount(result)

    async def release(self, ids: list[str], *, refund_attempt: bool = False) -> int:
        """
        Release reserved examples back to pending.

        ``refund_attempt`` undoes the attempt counted at reservation (for items that
        were never trained on, e.g. not chosen by the selector), so they aren't
        discarded for exceeding ``max_queue_attempts`` without ever being used.
        """
        if not ids:
            return 0
        values: dict[str, Any] = {"status": "pending", "reserved_at": None}
        if refund_attempt:
            values["attempts"] = case(
                (TrainingQueueRecord.attempts > 0, TrainingQueueRecord.attempts - 1), else_=0
            )
        async with self.async_session() as session:
            result = await session.execute(
                update(TrainingQueueRecord)
                .where(TrainingQueueRecord.id.in_(ids), TrainingQueueRecord.status == "reserved")
                .values(**values)
            )
            await session.commit()
            return _rowcount(result)

    async def discard(self, ids: list[str]) -> int:
        """Mark examples as discarded to prevent reprocessing."""
        if not ids:
            return 0
        async with self.async_session() as session:
            result = await session.execute(
                update(TrainingQueueRecord)
                .where(TrainingQueueRecord.id.in_(ids))
                .values(status="discarded", reserved_at=None)
            )
            await session.commit()
            return _rowcount(result)

    async def _release_stale_reservations(self, lease_seconds: int) -> None:
        """Return stale reservations to pending."""
        if lease_seconds <= 0:
            return
        cutoff = datetime.now() - timedelta(seconds=lease_seconds)
        async with self.async_session() as session:
            await session.execute(
                update(TrainingQueueRecord)
                .where(TrainingQueueRecord.status == "reserved")
                .where(TrainingQueueRecord.reserved_at < cutoff)
                .values(status="pending", reserved_at=None)
            )
            await session.commit()

    async def peek(self, size: int) -> list[TrainingExample]:
        """View next examples without removing."""
        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingQueueRecord)
                .where(TrainingQueueRecord.status == "pending")
                .order_by(
                    (TrainingQueueRecord.priority == "high").desc(),
                    (TrainingQueueRecord.priority == "normal").desc(),
                    TrainingQueueRecord.created_at.asc(),
                )
                .limit(size)
            )

            records = result.scalars().all()

            return [TrainingExample.from_dict(json.loads(r.data)) for r in records]

    async def size(self) -> int:
        """Get queue size."""
        async with self.async_session() as session:
            from sqlalchemy import func

            result = await session.execute(
                select(func.count(TrainingQueueRecord.id)).where(
                    TrainingQueueRecord.status == "pending"
                )
            )
            return result.scalar_one()

    async def clear(self) -> int:
        """Clear all examples."""
        async with self.async_session() as session:
            from sqlalchemy import delete, func

            result = await session.execute(select(func.count(TrainingQueueRecord.id)))
            count = result.scalar_one()

            await session.execute(delete(TrainingQueueRecord))
            await session.commit()

            return count

    async def get_stats(self) -> dict[str, Any]:
        """
        Get queue statistics.

        Returns:
            Dict with size, priority breakdown, age stats
        """
        async with self.async_session() as session:
            from sqlalchemy import func

            # Total size
            total = await session.execute(select(func.count(TrainingQueueRecord.id)))
            total_size = total.scalar_one()

            # Priority breakdown
            high = await session.execute(
                select(func.count(TrainingQueueRecord.id)).where(
                    TrainingQueueRecord.priority == "high",
                    TrainingQueueRecord.status == "pending",
                )
            )
            normal = await session.execute(
                select(func.count(TrainingQueueRecord.id)).where(
                    TrainingQueueRecord.priority == "normal",
                    TrainingQueueRecord.status == "pending",
                )
            )
            low = await session.execute(
                select(func.count(TrainingQueueRecord.id)).where(
                    TrainingQueueRecord.priority == "low",
                    TrainingQueueRecord.status == "pending",
                )
            )

            # Age stats
            oldest = await session.execute(
                select(TrainingQueueRecord.created_at)
                .where(TrainingQueueRecord.status == "pending")
                .order_by(TrainingQueueRecord.created_at.asc())
            )
            oldest_record = oldest.first()

            return {
                "total_size": total_size,
                "pending_size": await self.size(),
                "reserved_size": (
                    await session.execute(
                        select(func.count(TrainingQueueRecord.id)).where(
                            TrainingQueueRecord.status == "reserved"
                        )
                    )
                ).scalar_one(),
                "discarded_size": (
                    await session.execute(
                        select(func.count(TrainingQueueRecord.id)).where(
                            TrainingQueueRecord.status == "discarded"
                        )
                    )
                ).scalar_one(),
                "priority": {
                    "high": high.scalar_one(),
                    "normal": normal.scalar_one(),
                    "low": low.scalar_one(),
                },
                "oldest_example": oldest_record[0] if oldest_record else None,
            }

    async def close(self) -> None:
        """Close database connection."""
        await self.engine.dispose()


def _rowcount(result: object) -> int:
    """Rows affected by a DML statement (typed accessor for CursorResult.rowcount)."""
    return int(getattr(result, "rowcount", 0) or 0)
