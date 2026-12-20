"""Tests for training data repository (preference pairs)."""

import pytest
from sqlalchemy import select

from livemodels.storage.schema import TrainingExampleRecord
from livemodels.storage.training_data import TrainingDataRepository
from livemodels.training.preference import PreferencePair


@pytest.fixture
async def repo() -> TrainingDataRepository:
    repository = TrainingDataRepository("sqlite+aiosqlite:///:memory:")
    await repository.initialize()
    return repository


class TestTrainingDataRepository:
    async def test_preference_pair_roundtrip(self, repo: TrainingDataRepository) -> None:
        pair = PreferencePair(
            prompt="Prompt",
            chosen="Chosen",
            rejected="Rejected",
            pair_type="correction",
            confidence=0.9,
            metadata={"conversation_id": "conv-1", "message_id": "msg-1"},
        )

        ids = await repo.save_preference_pairs([pair], status="pending")
        assert len(ids) == 1

        pending = await repo.list_preference_pairs(status="pending", limit=10)
        assert len(pending) == 1
        assert pending[0].pair_type == "correction"

        updated = await repo.update_pair_status(ids, "approved")
        assert updated == 2

        approved = await repo.get_pairs(status="approved")
        assert len(approved) == 1
        assert approved[0].chosen == "Chosen"
        assert approved[0].rejected == "Rejected"

        stored = await repo.get_preference_pair(ids[0])
        assert stored is not None
        assert stored.pair_id == ids[0]
        assert stored.chosen == "Chosen"
        assert stored.rejected == "Rejected"

        await repo.close()

    async def test_preference_pair_mixed_status(self, repo: TrainingDataRepository) -> None:
        pair = PreferencePair(
            prompt="Prompt",
            chosen="Chosen",
            rejected="Rejected",
            pair_type="correction",
            confidence=0.9,
            metadata={"conversation_id": "conv-1", "message_id": "msg-1"},
        )

        ids = await repo.save_preference_pairs([pair], status="pending")
        pair_id = ids[0]

        async with repo.async_session() as session:
            result = await session.execute(
                select(TrainingExampleRecord).where(TrainingExampleRecord.pair_id == pair_id)
            )
            records = result.scalars().all()
            for record in records:
                if record.preference_type == "chosen":
                    record.is_approved = "approved"
                else:
                    record.is_approved = "rejected"
            await session.commit()

        mixed = await repo.list_preference_pairs(status="mixed", limit=10)
        assert len(mixed) == 1
        assert mixed[0].status == "mixed"
        assert mixed[0].metadata.get("pair_type") == "correction"
        assert mixed[0].metadata.get("confidence") == 0.9

        stored = await repo.get_preference_pair(pair_id)
        assert stored is not None
        assert stored.status == "mixed"

        await repo.close()
