"""
Persistent training state storage.

Used for scheduler state so auto-training can resume correctly after restarts.
"""

import asyncio
import copy
import weakref
from collections.abc import Callable
from datetime import datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base, TrainingStateRecord

SCHEDULER_STATE_KEY = "scheduler"
SCHEDULER_MANUAL_TRIGGER_KEY = "scheduler_manual_trigger"
ACTIVE_ADAPTER_KEY = "active_adapter"
SCHEMA_VERSION_KEY = "schema_version"

# Per-(database, key) locks so read-modify-write updates within one process are atomic.
_KEY_LOCKS: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
    weakref.WeakValueDictionary()
)


class TrainingStateRepository:
    """Repository for persisted training state."""

    def __init__(self, db_url: str):
        self.db_url = db_url
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def get_state(self, key: str) -> dict[str, Any] | None:
        """Retrieve a state blob by key."""
        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingStateRecord).where(TrainingStateRecord.key == key)
            )
            record = result.scalar_one_or_none()
            if not record:
                return None
            return dict(record.value or {})

    async def get_state_with_updated_at(self, key: str) -> tuple[dict[str, Any], datetime] | None:
        """Retrieve a state blob and its updated timestamp."""
        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingStateRecord).where(TrainingStateRecord.key == key)
            )
            record = result.scalar_one_or_none()
            if not record:
                return None
            return dict(record.value or {}), record.updated_at

    def _lock(self, key: str) -> asyncio.Lock:
        lock_key = (self.db_url, key)
        lock = _KEY_LOCKS.get(lock_key)
        if lock is None:
            lock = asyncio.Lock()
            _KEY_LOCKS[lock_key] = lock
        return lock

    async def update_state(
        self,
        key: str,
        fn: Callable[[dict[str, Any] | None], dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        """
        Atomically read-modify-write a state blob.

        ``fn`` receives a copy of the current value (or None) and returns the new
        value (or None to delete). Updates for the same key are serialized within
        this process, so concurrent requests cannot lose each other's writes.
        """
        async with self._lock(key):
            current = await self.get_state(key)
            new = fn(copy.deepcopy(current))
            if new is None:
                await self.delete_state(key)
            else:
                await self.set_state(key, new)
            return new

    async def set_state(self, key: str, value: dict[str, Any]) -> None:
        """Upsert a state blob by key."""
        if self.engine.dialect.name == "sqlite":
            stmt = sqlite_insert(TrainingStateRecord).values(
                key=key, value=value, updated_at=datetime.now()
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=[TrainingStateRecord.key],
                set_={"value": stmt.excluded.value, "updated_at": stmt.excluded.updated_at},
            )
            async with self.async_session() as session:
                await session.execute(stmt)
                await session.commit()
            return
        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingStateRecord).where(TrainingStateRecord.key == key)
            )
            record = result.scalar_one_or_none()
            if record:
                record.value = value
                await session.commit()
                return

            record = TrainingStateRecord(key=key, value=value)
            session.add(record)
            await session.commit()

    async def delete_state(self, key: str) -> bool:
        """Delete a state blob by key."""
        async with self.async_session() as session:
            result = await session.execute(
                delete(TrainingStateRecord).where(TrainingStateRecord.key == key)
            )
            await session.commit()
            return _rowcount(result) > 0

    async def list_states(
        self,
        *,
        prefix: str | None = None,
        limit: int = 1000,
    ) -> list[tuple[str, dict[str, Any], datetime]]:
        """
        List state blobs (primarily for observability/admin tooling).

        Args:
            prefix: Optional key prefix filter (uses SQL LIKE '<prefix>%')
            limit: Maximum number of records to return
        """
        if limit <= 0:
            return []
        async with self.async_session() as session:
            stmt = select(TrainingStateRecord)
            if prefix:
                stmt = stmt.where(TrainingStateRecord.key.like(f"{prefix}%"))
            stmt = stmt.order_by(TrainingStateRecord.updated_at.desc()).limit(limit)
            result = await session.execute(stmt)
            records = result.scalars().all()
            return [(r.key, dict(r.value or {}), r.updated_at) for r in records]

    async def get_last_training(self) -> datetime | None:
        """Get last training timestamp from persisted state."""
        state = await self.get_state(SCHEDULER_STATE_KEY)
        if not state:
            return None
        value = state.get("last_training")
        if not value:
            return None
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    async def set_last_training(self, timestamp: datetime) -> None:
        """Persist last training timestamp."""
        await self.set_state(SCHEDULER_STATE_KEY, {"last_training": timestamp.isoformat()})

    async def get_manual_trigger(self) -> dict[str, Any] | None:
        """Get persisted manual training trigger, if present."""
        state = await self.get_state(SCHEDULER_MANUAL_TRIGGER_KEY)
        if not state:
            return None
        trigger = dict(state)
        trigger["force"] = bool(trigger.get("force", False))
        if "requested_at" not in trigger:
            trigger["requested_at"] = datetime.now().isoformat()
        return trigger

    async def set_manual_trigger(
        self,
        *,
        force: bool = False,
        source: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Persist a manual trigger request for worker/scheduler consumption."""
        trigger: dict[str, Any] = {
            "force": bool(force),
            "requested_at": datetime.now().isoformat(),
        }
        if source:
            trigger["source"] = source
        if reason:
            trigger["reason"] = reason
        await self.set_state(SCHEDULER_MANUAL_TRIGGER_KEY, trigger)

    async def clear_manual_trigger(self) -> bool:
        """Clear any pending manual trigger request."""
        return await self.delete_state(SCHEDULER_MANUAL_TRIGGER_KEY)

    async def close(self) -> None:
        await self.engine.dispose()


def _rowcount(result: object) -> int:
    """Rows affected by a DML statement (typed accessor for CursorResult.rowcount)."""
    return int(getattr(result, "rowcount", 0) or 0)
