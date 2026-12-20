"""
Training run tracking repository.

Persists training lineage for auditability and debugging.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import select, update

from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import Base, TrainingRunRecord


@dataclass
class TrainingRunSummary:
    """Summary view of a training run."""

    run_id: str
    run_type: str
    status: str
    created_at: datetime
    completed_at: datetime | None
    output_path: str | None
    examples_used: int | None
    pairs_total: int | None
    trigger_reason: str | None
    error: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


class TrainingRunRepository:
    """Repository for training run records."""

    def __init__(self, db_url: str):
        self.engine = create_engine(db_url)
        self.async_session = create_session_factory(self.engine)

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def create_run(
        self,
        run_type: str,
        status: str = "started",
        base_model_path: str | None = None,
        output_path: str | None = None,
        trigger_reason: str | None = None,
        examples_total: int | None = None,
        examples_used: int | None = None,
        pairs_total: int | None = None,
        metrics: dict[str, Any] | None = None,
        validation_metrics: dict[str, Any] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create a new training run record."""
        run_id = str(uuid4())
        record = TrainingRunRecord(
            id=run_id,
            run_type=run_type,
            status=status,
            base_model_path=base_model_path,
            output_path=output_path,
            trigger_reason=trigger_reason,
            examples_total=examples_total,
            examples_used=examples_used,
            pairs_total=pairs_total,
            metrics=metrics or {},
            validation_metrics=validation_metrics or {},
            extra_metadata=extra_metadata or {},
        )

        async with self.async_session() as session:
            session.add(record)
            await session.commit()

        return run_id

    async def update_run(
        self,
        run_id: str,
        status: str | None = None,
        output_path: str | None = None,
        examples_total: int | None = None,
        examples_used: int | None = None,
        pairs_total: int | None = None,
        metrics: dict[str, Any] | None = None,
        validation_metrics: dict[str, Any] | None = None,
        error: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        completed_at: datetime | None = None,
    ) -> None:
        """Update a training run record."""
        values: dict[str, Any] = {}
        if status is not None:
            values["status"] = status
        if output_path is not None:
            values["output_path"] = output_path
        if examples_total is not None:
            values["examples_total"] = examples_total
        if examples_used is not None:
            values["examples_used"] = examples_used
        if pairs_total is not None:
            values["pairs_total"] = pairs_total
        if metrics is not None:
            values["metrics"] = metrics
        if validation_metrics is not None:
            values["validation_metrics"] = validation_metrics
        if error is not None:
            values["error"] = error
        if extra_metadata is not None:
            values["extra_metadata"] = extra_metadata
        if completed_at is not None:
            values["completed_at"] = completed_at

        if not values:
            return

        async with self.async_session() as session:
            await session.execute(
                update(TrainingRunRecord).where(TrainingRunRecord.id == run_id).values(**values)
            )
            await session.commit()

    async def list_runs(self, limit: int = 20) -> list[TrainingRunSummary]:
        """List recent training runs, newest first."""
        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc()).limit(limit)
            )
            records = result.scalars().all()
        return [_summary(record) for record in records]

    async def get_run(self, run_id: str) -> TrainingRunSummary | None:
        """Fetch one run by id or unique id prefix."""
        async with self.async_session() as session:
            result = await session.execute(
                select(TrainingRunRecord).where(TrainingRunRecord.id.like(f"{run_id}%")).limit(2)
            )
            records = result.scalars().all()
        return _summary(records[0]) if len(records) == 1 else None

    async def close(self) -> None:
        await self.engine.dispose()


def _summary(record: TrainingRunRecord) -> TrainingRunSummary:
    return TrainingRunSummary(
        run_id=record.id,
        run_type=record.run_type,
        status=record.status,
        created_at=record.created_at,
        completed_at=record.completed_at,
        output_path=record.output_path,
        examples_used=record.examples_used,
        pairs_total=record.pairs_total,
        trigger_reason=record.trigger_reason,
        error=record.error,
        metrics=dict(record.metrics or {}),
        validation_metrics=dict(record.validation_metrics or {}),
        extra_metadata=dict(record.extra_metadata or {}),
    )
