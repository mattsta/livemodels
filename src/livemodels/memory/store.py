"""
Memory store implementations.

Provides persistence for memory chains using SQLAlchemy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select

from livemodels.memory.state import MemoryChain
from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base, MemoryChainRecord


class MemoryStore(ABC):
    """Abstract interface for memory persistence."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize persistence storage."""

    @abstractmethod
    async def get_chain(self, conversation_id: str) -> MemoryChain | None:
        """Retrieve memory chain by conversation id."""

    @abstractmethod
    async def save_chain(self, chain: MemoryChain) -> None:
        """Persist memory chain state."""

    @abstractmethod
    async def delete_chain(self, conversation_id: str) -> bool:
        """Delete memory chain."""

    @abstractmethod
    async def list_chains(
        self,
        limit: int | None = None,
        order: str = "updated_desc",
    ) -> list[MemoryChainSummary]:
        """List stored memory chains with summary metadata."""


@dataclass
class MemoryChainSummary:
    """Summary view of a memory chain."""

    conversation_id: str
    total_tokens: int
    total_blocks: int
    created_at: datetime
    updated_at: datetime


class SQLiteMemoryStore(MemoryStore):
    """SQLite-backed memory store."""

    def __init__(self, db_url: str):
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()

    async def get_chain(self, conversation_id: str) -> MemoryChain | None:
        async with self.async_session() as session:
            record = await session.get(MemoryChainRecord, conversation_id)
            if not record:
                return None
            return MemoryChain.from_dict(record.state)

    async def save_chain(self, chain: MemoryChain) -> None:
        async with self.async_session() as session:
            record = await session.get(MemoryChainRecord, chain.conversation_id)
            now = datetime.now()
            if record:
                record.state = chain.to_dict()
                record.updated_at = now
                record.total_tokens = chain.total_tokens()
                record.total_blocks = chain.total_blocks()
            else:
                record = MemoryChainRecord(
                    conversation_id=chain.conversation_id,
                    state=chain.to_dict(),
                    created_at=chain.created_at,
                    updated_at=now,
                    total_tokens=chain.total_tokens(),
                    total_blocks=chain.total_blocks(),
                )
                session.add(record)
            await session.commit()

    async def delete_chain(self, conversation_id: str) -> bool:
        async with self.async_session() as session:
            record = await session.get(MemoryChainRecord, conversation_id)
            if not record:
                return False
            await session.delete(record)
            await session.commit()
            return True

    async def list_chains(
        self,
        limit: int | None = None,
        order: str = "updated_desc",
    ) -> list[MemoryChainSummary]:
        order_map = {
            "updated_desc": MemoryChainRecord.updated_at.desc(),
            "updated_asc": MemoryChainRecord.updated_at.asc(),
            "created_desc": MemoryChainRecord.created_at.desc(),
            "created_asc": MemoryChainRecord.created_at.asc(),
        }
        ordering = order_map.get(order, MemoryChainRecord.updated_at.desc())

        async with self.async_session() as session:
            query = select(MemoryChainRecord).order_by(ordering)
            if limit is not None:
                query = query.limit(limit)
            result = await session.execute(query)
            records = result.scalars().all()

        return [
            MemoryChainSummary(
                conversation_id=record.conversation_id,
                total_tokens=record.total_tokens,
                total_blocks=record.total_blocks,
                created_at=record.created_at,
                updated_at=record.updated_at,
            )
            for record in records
        ]
