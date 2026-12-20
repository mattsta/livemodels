"""
Tests for training state persistence.
"""

from datetime import datetime, timedelta

from livemodels.storage.training_state import TrainingStateRepository


async def test_training_state_roundtrip() -> None:
    """Persist and load scheduler timestamps."""
    repo = TrainingStateRepository("sqlite+aiosqlite:///:memory:")
    await repo.initialize()

    try:
        assert await repo.get_last_training() is None

        ts = datetime.now() - timedelta(hours=1)
        await repo.set_last_training(ts)

        loaded = await repo.get_last_training()
        assert loaded is not None
        assert loaded.isoformat() == ts.isoformat()
    finally:
        await repo.close()


async def test_manual_trigger_roundtrip_and_clear() -> None:
    """Persist, read, and clear manual trigger state."""
    repo = TrainingStateRepository("sqlite+aiosqlite:///:memory:")
    await repo.initialize()

    try:
        assert await repo.get_manual_trigger() is None

        await repo.set_manual_trigger(force=False, source="test")
        trigger = await repo.get_manual_trigger()
        assert trigger is not None
        assert trigger["force"] is False
        assert trigger["source"] == "test"
        assert "requested_at" in trigger

        cleared = await repo.clear_manual_trigger()
        assert cleared is True
        assert await repo.get_manual_trigger() is None
    finally:
        await repo.close()


async def test_get_state_with_updated_at_roundtrip() -> None:
    """Fetch state together with updated timestamp."""
    repo = TrainingStateRepository("sqlite+aiosqlite:///:memory:")
    await repo.initialize()

    try:
        await repo.set_state("lora_experiment:exp1", {"algorithm": "thompson_beta_bernoulli"})
        record = await repo.get_state_with_updated_at("lora_experiment:exp1")
        assert record is not None
        state, updated_at = record
        assert state["algorithm"] == "thompson_beta_bernoulli"
        assert isinstance(updated_at, datetime)
    finally:
        await repo.close()
