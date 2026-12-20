"""
Data erasure.

Deleting a conversation row is not enough: copies of its text also live in the
training queue, preference pairs and memory chains. :func:`purge_conversations`
removes all of them in one transaction.

Adapters already trained on the data are *not* modified. To remove a
conversation's influence from model weights, retrain (or roll back to) an
adapter produced before that data was collected; see docs/RUNBOOK.md.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import delete, select

from livemodels.storage.database import create_engine, create_session_factory
from livemodels.storage.schema import (
    Base,
    ConversationRecord,
    MemoryChainRecord,
    MessageRecord,
    TrainingExampleRecord,
)


@dataclass
class PurgeReport:
    conversations: int = 0
    messages: int = 0
    queue_items: int = 0
    preference_rows: int = 0
    memory_chains: int = 0
    holdout_lines: int = 0
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


async def purge_conversations(
    db_url: str, conversation_ids: Iterable[str], *, adapters_dir: Path | None = None
) -> PurgeReport:
    """
    Delete conversations and every derived copy of their text.

    With ``adapters_dir``, matching lines are also scrubbed from each adapter's
    saved holdout set (``livemodels_holdout.jsonl``).
    """
    from livemodels.training.queue import TrainingQueueRecord

    ids = sorted({c for c in conversation_ids if c})
    report = PurgeReport()
    if not ids:
        return report
    engine = create_engine(db_url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        sessions = create_session_factory(engine)
        async with sessions() as session, session.begin():
            found = set(
                (
                    await session.execute(
                        select(ConversationRecord.id).where(ConversationRecord.id.in_(ids))
                    )
                ).scalars()
            )
            report.missing = [c for c in ids if c not in found]

            queue_rows = (
                await session.execute(select(TrainingQueueRecord.id, TrainingQueueRecord.data))
            ).all()
            doomed = []
            for row_id, data in queue_rows:
                try:
                    if json.loads(data).get("conversation_id") in ids:
                        doomed.append(row_id)
                except (TypeError, ValueError):
                    continue
            if doomed:
                await session.execute(
                    delete(TrainingQueueRecord).where(TrainingQueueRecord.id.in_(doomed))
                )
            report.queue_items = len(doomed)

            def _count(result: object) -> int:
                return int(getattr(result, "rowcount", 0) or 0)

            report.preference_rows = _count(
                await session.execute(
                    delete(TrainingExampleRecord).where(
                        TrainingExampleRecord.conversation_id.in_(ids)
                    )
                )
            )
            report.memory_chains = _count(
                await session.execute(
                    delete(MemoryChainRecord).where(MemoryChainRecord.conversation_id.in_(ids))
                )
            )
            report.messages = _count(
                await session.execute(
                    delete(MessageRecord).where(MessageRecord.conversation_id.in_(ids))
                )
            )
            report.conversations = _count(
                await session.execute(
                    delete(ConversationRecord).where(ConversationRecord.id.in_(ids))
                )
            )
    finally:
        await engine.dispose()
    if adapters_dir is not None:
        report.holdout_lines = scrub_holdout_files(adapters_dir, set(ids))
    return report


def scrub_holdout_files(root: Path, conversation_ids: set[str]) -> int:
    """Remove holdout lines for ``conversation_ids`` from every adapter under ``root``."""
    removed = 0
    if not root.exists():
        return 0
    for path in root.rglob("livemodels_holdout.jsonl"):
        kept: list[str] = []
        for line in path.read_text().splitlines():
            try:
                if json.loads(line).get("conversation_id") in conversation_ids:
                    removed += 1
                    continue
            except ValueError:
                pass
            kept.append(line)
        path.write_text("".join(f"{line}\n" for line in kept))
    return removed
