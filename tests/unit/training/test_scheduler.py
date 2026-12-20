"""
Tests for training scheduler.

Tests cover:
- Different trigger strategies
- Manual triggers
- State management
"""

from datetime import datetime, timedelta

from livemodels.training.queue import TrainingQueue
from livemodels.training.scheduler import ScheduleConfig, TrainingScheduler, TriggerType


class MockQueue(TrainingQueue):
    """Mock queue for testing."""

    def __init__(self, size: int = 0):
        self._size = size

    async def enqueue(self, example, priority="normal"):
        pass

    async def dequeue_batch(self, size):
        return []

    async def reserve_batch(self, size, lease_seconds=3600):
        return []

    async def ack(self, ids):
        return 0

    async def release(self, ids, refund_attempt=False):
        return 0

    async def discard(self, ids):
        return 0

    async def peek(self, size):
        return []

    async def size(self):
        return self._size

    async def clear(self):
        return 0


class MockStateRepo:
    """Minimal async state repo for scheduler tests."""

    def __init__(self) -> None:
        self.last_training: datetime | None = None
        self.manual_trigger: dict | None = None

    async def get_last_training(self) -> datetime | None:
        return self.last_training

    async def set_last_training(self, timestamp: datetime) -> None:
        self.last_training = timestamp

    async def get_manual_trigger(self) -> dict | None:
        if self.manual_trigger is None:
            return None
        return dict(self.manual_trigger)

    async def clear_manual_trigger(self) -> bool:
        had_trigger = self.manual_trigger is not None
        self.manual_trigger = None
        return had_trigger


class TestTrainingScheduler:
    """Tests for TrainingScheduler."""

    def test_manual_trigger_force(self):
        """Forced manual trigger should bypass normal strategy checks."""
        config = ScheduleConfig(trigger_type=TriggerType.MANUAL, min_examples=10)
        queue = MockQueue(size=100)
        scheduler = TrainingScheduler(config, queue)

        # Manual mode doesn't auto-trigger
        import asyncio

        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is False

        # Trigger manually (force)
        scheduler.trigger_manual(force=True)
        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is True
        assert reason == "manual_trigger_force"

    def test_manual_trigger_waits_for_examples_when_not_forced(self):
        """Non-forced manual trigger should wait for min_examples."""
        config = ScheduleConfig(trigger_type=TriggerType.MANUAL, min_examples=10)
        queue = MockQueue(size=5)
        scheduler = TrainingScheduler(config, queue)

        import asyncio

        scheduler.trigger_manual(force=False)
        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is False
        assert "manual_trigger_waiting_for_examples" in reason

        queue._size = 10
        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is True
        assert reason == "manual_trigger"

    def test_insufficient_examples(self):
        """Test that insufficient examples prevents training."""
        config = ScheduleConfig(min_examples=100)
        queue = MockQueue(size=50)  # Less than minimum
        scheduler = TrainingScheduler(config, queue)

        import asyncio

        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is False
        assert "insufficient_examples" in reason

    def test_time_trigger(self):
        """Test time-based trigger."""
        config = ScheduleConfig(
            trigger_type=TriggerType.TIME, time_interval_hours=1, min_examples=10
        )
        queue = MockQueue(size=100)
        scheduler = TrainingScheduler(config, queue)

        # Set last training to 2 hours ago
        scheduler.last_training = datetime.now() - timedelta(hours=2)

        import asyncio

        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is True
        assert "time_elapsed" in reason

    def test_data_volume_trigger(self):
        """Test data-volume trigger."""
        config = ScheduleConfig(
            trigger_type=TriggerType.DATA_VOLUME,
            min_examples=10,
            max_examples=100,
        )
        queue = MockQueue(size=150)  # More than max
        scheduler = TrainingScheduler(config, queue)

        import asyncio

        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is True
        assert "data_volume_reached" in reason

    def test_data_volume_waits_for_min_examples(self):
        """data_volume fires at min_examples, not at the batch cap."""
        import asyncio

        config = ScheduleConfig(
            trigger_type=TriggerType.DATA_VOLUME, min_examples=10, max_examples=100
        )
        assert asyncio.run(TrainingScheduler(config, MockQueue(size=9)).should_train())[0] is False
        assert asyncio.run(TrainingScheduler(config, MockQueue(size=10)).should_train())[0] is True

    def test_adaptive_trigger_full_queue(self):
        """Test adaptive trigger with nearly full queue."""
        config = ScheduleConfig(
            trigger_type=TriggerType.ADAPTIVE,
            min_examples=10,
            max_examples=100,
        )
        queue = MockQueue(size=85)  # 85% of max
        scheduler = TrainingScheduler(config, queue)

        import asyncio

        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is True
        assert "queue_nearly_full" in reason

    def test_record_training_complete(self):
        """Test recording training completion."""
        config = ScheduleConfig()
        queue = MockQueue()
        scheduler = TrainingScheduler(config, queue)

        original_time = scheduler.last_training

        # Simulate training
        import time

        time.sleep(0.1)
        import asyncio

        asyncio.run(scheduler.record_training_complete())

        assert scheduler.last_training > original_time

    def test_load_state_restores_persisted_manual_trigger(self):
        """Persisted manual trigger should survive scheduler construction."""
        config = ScheduleConfig(trigger_type=TriggerType.TIME, min_examples=10)
        queue = MockQueue(size=20)
        state = MockStateRepo()
        state.manual_trigger = {"force": False, "requested_at": "2026-02-10T00:00:00"}

        scheduler = TrainingScheduler(config, queue, state_repo=state)

        import asyncio

        asyncio.run(scheduler.load_state())
        status = scheduler.get_status()
        assert status["manual_trigger_pending"] is True
        assert status["manual_trigger_force_pending"] is False

        should_train, reason = asyncio.run(scheduler.should_train())
        assert should_train is True
        assert reason == "manual_trigger"
        assert state.manual_trigger is None

    def test_record_training_complete_persists_to_state_repo(self):
        """Recording completion should also persist state."""
        config = ScheduleConfig()
        queue = MockQueue()
        state = MockStateRepo()
        scheduler = TrainingScheduler(config, queue, state_repo=state)

        import asyncio

        asyncio.run(scheduler.record_training_complete())
        assert state.last_training is not None

    def test_get_status(self):
        """Test getting scheduler status."""
        config = ScheduleConfig(trigger_type=TriggerType.TIME, time_interval_hours=24)
        queue = MockQueue()
        scheduler = TrainingScheduler(config, queue)

        status = scheduler.get_status()

        assert "trigger_type" in status
        assert status["trigger_type"] == "time"
        assert "last_training" in status
        assert "hours_since_training" in status
        assert "next_scheduled" in status
        assert "manual_trigger_pending" in status
