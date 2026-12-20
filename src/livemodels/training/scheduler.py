"""
Training scheduler for determining when to train.

Implements multiple trigger strategies for training: time-based, data-volume,
and manual. Self-managing with state persistence.

Design Principles:
- Strategy Pattern: Multiple trigger strategies
- Self-Managing: Persists state, auto-recovers
- Observable: Clear trigger reasons
- Testable: Pure logic, mockable time
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training.queue import TrainingQueue


class TriggerType(Enum):
    """Training trigger strategies."""

    TIME = "time"  # Train every N hours
    DATA_VOLUME = "data_volume"  # Train when N examples accumulated
    ADAPTIVE = "adaptive"  # Train based on queue size and quality
    MANUAL = "manual"  # Only train when explicitly triggered


@dataclass
class ScheduleConfig:
    """
    Configuration for training schedule.

    Attributes:
        trigger_type: Which trigger strategy to use
        time_interval_hours: Hours between training (for TIME trigger)
        min_examples: Minimum examples needed to train
        max_examples: Maximum batch size per training
        force_train_after_hours: Force training after this many hours
    """

    trigger_type: TriggerType = TriggerType.TIME
    time_interval_hours: int = 24
    min_examples: int = 100
    max_examples: int = 1000
    force_train_after_hours: int = 72  # 3 days max


class TrainingScheduler:
    """
    Manages training schedule and triggers.

    Determines when training should occur based on configured strategy.
    Maintains state to track last training time and manual triggers.

    Example:
        >>> scheduler = TrainingScheduler(config, queue)
        >>> should_train, reason = await scheduler.should_train()
        >>> if should_train:
        >>>     await train()
        >>>     await scheduler.record_training_complete()
    """

    def __init__(
        self,
        config: ScheduleConfig,
        queue: TrainingQueue,
        state_repo: TrainingStateRepository | None = None,
    ):
        """
        Initialize scheduler.

        Args:
            config: Schedule configuration
            queue: Training queue to monitor
            state_repo: Optional persisted state store for last training time
        """
        self.config = config
        self.queue = queue
        self.state_repo = state_repo
        self.last_training = datetime.now()
        self._manual_trigger_pending_force: bool | None = None

    async def load_state(self) -> None:
        """Load persisted scheduler state if available."""
        if not self.state_repo:
            return
        persisted = await self.state_repo.get_last_training()
        if persisted:
            self.last_training = persisted
        trigger = await self.state_repo.get_manual_trigger()
        if trigger:
            self._manual_trigger_pending_force = bool(trigger.get("force", False))

    async def should_train(self) -> tuple[bool, str]:
        """
        Check if training should be triggered.

        Returns:
            (should_train, reason) tuple
        """
        # Manual trigger takes precedence and is persisted for cross-process signaling.
        manual_decision = await self._check_manual_trigger()
        if manual_decision is not None:
            return manual_decision

        queue_size = await self.queue.size()

        # Must have minimum examples regardless of strategy
        if queue_size < self.config.min_examples:
            return False, f"insufficient_examples ({queue_size}/{self.config.min_examples})"

        # Force training if too much time has passed
        hours_since = (datetime.now() - self.last_training).total_seconds() / 3600
        if hours_since >= self.config.force_train_after_hours:
            return True, f"forced_timeout ({hours_since:.1f}h)"

        # Strategy-specific logic
        if self.config.trigger_type == TriggerType.TIME:
            return await self._check_time_trigger(queue_size, hours_since)

        elif self.config.trigger_type == TriggerType.DATA_VOLUME:
            return await self._check_data_trigger(queue_size)

        elif self.config.trigger_type == TriggerType.ADAPTIVE:
            return await self._check_adaptive_trigger(queue_size, hours_since)

        elif self.config.trigger_type == TriggerType.MANUAL:
            return False, "manual_only_mode"

        return False, "unknown_strategy"

    async def _check_time_trigger(
        self,
        queue_size: int,
        hours_since: float,
    ) -> tuple[bool, str]:
        """Check time-based trigger."""
        if hours_since >= self.config.time_interval_hours:
            if queue_size >= self.config.min_examples:
                return True, f"time_elapsed ({hours_since:.1f}h)"
            else:
                return False, f"time_elapsed_but_insufficient_data ({queue_size})"

        return False, f"time_remaining ({self.config.time_interval_hours - hours_since:.1f}h)"

    async def _check_data_trigger(self, queue_size: int) -> tuple[bool, str]:
        """Train as soon as ``min_examples`` are queued (batches are capped at ``max_examples``)."""
        if queue_size >= self.config.min_examples:
            return True, f"data_volume_reached ({queue_size} examples)"

        return False, f"accumulating_data ({queue_size}/{self.config.min_examples})"

    async def _check_adaptive_trigger(
        self,
        queue_size: int,
        hours_since: float,
    ) -> tuple[bool, str]:
        """
        Check adaptive trigger.

        Trains more frequently when queue is growing, less frequently when slow.
        """
        # If queue is very full, train early
        if queue_size >= self.config.max_examples * 0.8:
            return True, f"queue_nearly_full ({queue_size})"

        # If enough time has passed and we have minimum data, train
        if (
            hours_since >= self.config.time_interval_hours / 2
            and queue_size >= self.config.min_examples
        ):
            return True, f"adaptive_time_and_data ({hours_since:.1f}h, {queue_size} examples)"

        return False, f"adaptive_waiting ({queue_size} examples, {hours_since:.1f}h)"

    async def _check_manual_trigger(self) -> tuple[bool, str] | None:
        """Evaluate in-memory/persisted manual triggers before strategy checks."""
        if self._manual_trigger_pending_force is None and self.state_repo:
            trigger = await self.state_repo.get_manual_trigger()
            if trigger:
                self._manual_trigger_pending_force = bool(trigger.get("force", False))

        if self._manual_trigger_pending_force is None:
            return None

        if self._manual_trigger_pending_force:
            await self._clear_manual_trigger()
            return True, "manual_trigger_force"

        queue_size = await self.queue.size()
        if queue_size >= self.config.min_examples:
            await self._clear_manual_trigger()
            return True, "manual_trigger"

        return (
            False,
            f"manual_trigger_waiting_for_examples ({queue_size}/{self.config.min_examples})",
        )

    async def _clear_manual_trigger(self) -> None:
        """Clear both in-memory and persisted manual trigger state."""
        self._manual_trigger_pending_force = None
        if self.state_repo:
            await self.state_repo.clear_manual_trigger()

    def trigger_manual(self, *, force: bool = True) -> None:
        """Manually trigger next training in this process."""
        self._manual_trigger_pending_force = force

    async def record_training_complete(self) -> None:
        """Record that training completed successfully."""
        self.last_training = datetime.now()
        if self.state_repo:
            await self.state_repo.set_last_training(self.last_training)

    def get_status(self) -> dict[str, Any]:
        """
        Get scheduler status.

        Returns:
            Dict with status information
        """
        hours_since = (datetime.now() - self.last_training).total_seconds() / 3600

        return {
            "trigger_type": self.config.trigger_type.value,
            "last_training": self.last_training.isoformat(),
            "hours_since_training": hours_since,
            "next_scheduled": (
                self.last_training + timedelta(hours=self.config.time_interval_hours)
            ).isoformat()
            if self.config.trigger_type == TriggerType.TIME
            else None,
            "manual_trigger_pending": self._manual_trigger_pending_force is not None,
            "manual_trigger_force_pending": self._manual_trigger_pending_force,
        }
