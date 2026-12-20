"""
Repository for training examples and preference pairs.

Provides persistence for approval-gated preference learning workflows.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import select, update

from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base, TrainingExampleRecord
from livemodels.training.preference import PreferencePair


@dataclass
class StoredPreferencePair:
    """Preference pair stored in the database."""

    pair_id: str
    prompt: str
    chosen: str
    rejected: str
    pair_type: str
    confidence: float
    status: str
    created_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreferencePairBundle:
    """Preference pair payload for import/export."""

    pair_id: str
    prompt: str
    chosen: str
    rejected: str
    pair_type: str
    confidence: float
    status: str
    metadata: dict[str, Any] = field(default_factory=dict)


class TrainingDataRepository:
    """
    Repository for training examples and preference pairs.

    Uses the training_examples table for storage with pair_id + preference_type.
    """

    def __init__(self, db_url: str):
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def save_preference_pairs(
        self,
        pairs: list[PreferencePair],
        status: str = "pending",
    ) -> list[str]:
        """
        Persist preference pairs as paired training examples.

        Returns:
            List of created pair IDs
        """
        created_ids: list[str] = []

        async with self.async_session() as session:
            for pair in pairs:
                pair_id = str(uuid4())
                created_ids.append(pair_id)

                metadata: dict[str, Any] = {
                    "pair_type": pair.pair_type,
                    "confidence": pair.confidence,
                }
                metadata.update(pair.metadata)

                conversation_id = metadata.get("conversation_id")
                message_id = metadata.get("message_id")
                if not conversation_id or not message_id:
                    raise ValueError("Preference pairs require conversation_id and message_id")

                chosen = TrainingExampleRecord(
                    id=str(uuid4()),
                    conversation_id=conversation_id,
                    message_id=message_id,
                    prompt=pair.prompt,
                    completion=pair.chosen,
                    preference_type="chosen",
                    pair_id=pair_id,
                    is_approved=status,
                    extra_metadata=metadata,
                )

                rejected = TrainingExampleRecord(
                    id=str(uuid4()),
                    conversation_id=metadata.get("conversation_id", ""),
                    message_id=metadata.get("message_id", ""),
                    prompt=pair.prompt,
                    completion=pair.rejected,
                    preference_type="rejected",
                    pair_id=pair_id,
                    is_approved=status,
                    extra_metadata=metadata,
                )

                session.add(chosen)
                session.add(rejected)

            await session.commit()

        return created_ids

    async def upsert_preference_pairs(
        self,
        bundles: list[PreferencePairBundle],
    ) -> dict[str, int]:
        """
        Insert or update preference pairs by pair_id.

        Returns:
            Dict with counts: created, updated, skipped
        """
        created = 0
        updated = 0
        skipped = 0

        async with self.async_session() as session:
            for bundle in bundles:
                if not bundle.pair_id:
                    skipped += 1
                    continue

                result = await session.execute(
                    select(TrainingExampleRecord).where(
                        TrainingExampleRecord.pair_id == bundle.pair_id,
                        TrainingExampleRecord.preference_type.in_(["chosen", "rejected"]),
                    )
                )
                records = result.scalars().all()

                metadata = {
                    "pair_type": bundle.pair_type,
                    "confidence": bundle.confidence,
                }
                metadata.update(bundle.metadata or {})

                if records:
                    for record in records:
                        existing = record.extra_metadata or {}
                        merged = {**existing, **metadata}
                        record.prompt = bundle.prompt
                        if record.preference_type == "chosen":
                            record.completion = bundle.chosen
                        else:
                            record.completion = bundle.rejected
                        record.is_approved = bundle.status
                        record.extra_metadata = merged
                    updated += 1
                    continue

                conversation_id = metadata.get("conversation_id")
                message_id = metadata.get("message_id")
                if not conversation_id or not message_id:
                    skipped += 1
                    continue

                chosen = TrainingExampleRecord(
                    id=str(uuid4()),
                    conversation_id=conversation_id,
                    message_id=message_id,
                    prompt=bundle.prompt,
                    completion=bundle.chosen,
                    preference_type="chosen",
                    pair_id=bundle.pair_id,
                    is_approved=bundle.status,
                    extra_metadata=metadata,
                )

                rejected = TrainingExampleRecord(
                    id=str(uuid4()),
                    conversation_id=conversation_id,
                    message_id=message_id,
                    prompt=bundle.prompt,
                    completion=bundle.rejected,
                    preference_type="rejected",
                    pair_id=bundle.pair_id,
                    is_approved=bundle.status,
                    extra_metadata=metadata,
                )

                session.add(chosen)
                session.add(rejected)
                created += 1

            await session.commit()

        return {"created": created, "updated": updated, "skipped": skipped}

    async def list_preference_pairs(
        self,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredPreferencePair]:
        """List stored preference pairs."""
        async with self.async_session() as session:
            status_filter = status
            if status in {"mixed", "conflicts"}:
                status_filter = None

            query = select(TrainingExampleRecord).where(
                TrainingExampleRecord.preference_type.in_(["chosen", "rejected"])
            )
            if status_filter:
                query = query.where(TrainingExampleRecord.is_approved == status_filter)

            query = (
                query.order_by(TrainingExampleRecord.created_at.desc())
                .offset(offset)
                .limit(limit * 2)
            )

            result = await session.execute(query)
            records = result.scalars().all()

        grouped: dict[str, dict[str, TrainingExampleRecord]] = {}
        for record in records:
            if not record.pair_id or not record.preference_type:
                continue
            grouped.setdefault(record.pair_id, {})[record.preference_type] = record

        pairs: list[StoredPreferencePair] = []
        for pair_id, entries in grouped.items():
            chosen = entries.get("chosen")
            rejected = entries.get("rejected")
            if not chosen or not rejected:
                continue

            status_value = chosen.is_approved
            if rejected.is_approved != status_value:
                status_value = "mixed"

            meta = chosen.extra_metadata or {}
            pairs.append(
                StoredPreferencePair(
                    pair_id=pair_id,
                    prompt=chosen.prompt,
                    chosen=chosen.completion,
                    rejected=rejected.completion,
                    pair_type=meta.get("pair_type", "unknown"),
                    confidence=float(meta.get("confidence", 0.0)),
                    status=status_value,
                    created_at=chosen.created_at,
                    metadata=dict(meta),
                )
            )

        if status in {"mixed", "conflicts"}:
            return [pair for pair in pairs if pair.status == "mixed"]
        if status and status not in {"all"}:
            return [pair for pair in pairs if pair.status == status]

        return pairs

    async def get_preference_pair(self, pair_id: str) -> StoredPreferencePair | None:
        """Get a specific preference pair by ID."""
        async with self.async_session() as session:
            query = select(TrainingExampleRecord).where(
                TrainingExampleRecord.pair_id == pair_id,
                TrainingExampleRecord.preference_type.in_(["chosen", "rejected"]),
            )
            result = await session.execute(query)
            records = result.scalars().all()

        grouped: dict[str, dict[str, TrainingExampleRecord]] = {}
        for record in records:
            if not record.pair_id or not record.preference_type:
                continue
            grouped.setdefault(record.pair_id, {})[record.preference_type] = record

        entries = grouped.get(pair_id)
        if not entries:
            return None

        chosen = entries.get("chosen")
        rejected = entries.get("rejected")
        if not chosen or not rejected:
            return None

        status_value = chosen.is_approved
        if rejected.is_approved != status_value:
            status_value = "mixed"

        meta = chosen.extra_metadata or {}
        return StoredPreferencePair(
            pair_id=pair_id,
            prompt=chosen.prompt,
            chosen=chosen.completion,
            rejected=rejected.completion,
            pair_type=meta.get("pair_type", "unknown"),
            confidence=float(meta.get("confidence", 0.0)),
            status=status_value,
            created_at=chosen.created_at,
            metadata=dict(meta),
        )

    async def update_pair_status(self, pair_ids: list[str], status: str) -> int:
        """Update approval status for a set of pairs."""
        async with self.async_session() as session:
            result = await session.execute(
                update(TrainingExampleRecord)
                .where(TrainingExampleRecord.pair_id.in_(pair_ids))
                .values(is_approved=status)
            )
            await session.commit()
            return _rowcount(result)

    async def update_pair_tags(
        self,
        pair_ids: list[str],
        tags: list[str],
        mode: str = "add",
    ) -> int:
        """Update tags for the given pair IDs."""
        if not pair_ids:
            return 0

        tag_set = {tag for tag in tags if tag}

        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingExampleRecord).where(
                    TrainingExampleRecord.pair_id.in_(pair_ids),
                    TrainingExampleRecord.preference_type.in_(["chosen", "rejected"]),
                )
            )
            records = result.scalars().all()
            updated = 0
            for record in records:
                meta = record.extra_metadata or {}
                existing = set(meta.get("tags", []))
                if mode == "set":
                    next_tags = set(tag_set)
                elif mode == "remove":
                    next_tags = existing - tag_set
                else:
                    next_tags = existing | tag_set
                meta["tags"] = sorted(next_tags)
                record.extra_metadata = meta
                updated += 1

            await session.commit()
            return updated

    async def get_pairs(
        self,
        status: str = "approved",
        limit: int | None = None,
        include_tags: set[str] | None = None,
        exclude_tags: set[str] | None = None,
        match_all: bool = False,
    ) -> list[PreferencePair]:
        """Retrieve preference pairs for DPO training by status."""
        async with self.async_session() as session:
            query = select(TrainingExampleRecord).where(
                TrainingExampleRecord.preference_type.in_(["chosen", "rejected"])
            )
            query = query.where(TrainingExampleRecord.is_approved == status)
            query = query.order_by(TrainingExampleRecord.created_at.desc())
            if limit:
                query = query.limit(limit * 2)

            result = await session.execute(query)
            records = result.scalars().all()

        grouped: dict[str, dict[str, TrainingExampleRecord]] = {}
        for record in records:
            if not record.pair_id or not record.preference_type:
                continue
            grouped.setdefault(record.pair_id, {})[record.preference_type] = record

        pairs: list[PreferencePair] = []
        for _pair_id, entries in grouped.items():
            chosen = entries.get("chosen")
            rejected = entries.get("rejected")
            if not chosen or not rejected:
                continue

            meta = chosen.extra_metadata or {}
            tags = set(meta.get("tags", []))
            if include_tags:
                if match_all:
                    if not include_tags.issubset(tags):
                        continue
                elif tags.isdisjoint(include_tags):
                    continue
            if exclude_tags and not tags.isdisjoint(exclude_tags):
                continue
            pairs.append(
                PreferencePair(
                    prompt=chosen.prompt,
                    chosen=chosen.completion,
                    rejected=rejected.completion,
                    pair_type=meta.get("pair_type", "unknown"),
                    confidence=float(meta.get("confidence", 0.0)),
                    metadata=meta,
                )
            )

        return pairs

    async def close(self) -> None:
        await self.engine.dispose()


def _rowcount(result: object) -> int:
    """Rows affected by a DML statement (typed accessor for CursorResult.rowcount)."""
    return int(getattr(result, "rowcount", 0) or 0)
