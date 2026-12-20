"""Integration tests for worker loop trigger consumption semantics."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from livemodels.core.events import Event, EventBus
from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training.filters import FilterPipeline
from livemodels.training.queue import SQLiteTrainingQueue
from livemodels.training.scheduler import ScheduleConfig, TrainingScheduler, TriggerType
from livemodels.training.worker import TrainingWorker, WorkerConfig


class _DummyTrainer:
    """Trainer stub; should not be called in empty-queue trigger tests."""

    base_model_path = "stub-model"


class _DummyLoRAManager:
    """LoRA manager stub for worker construction."""

    current = None

    async def swap(self, *args, **kwargs) -> None:  # pragma: no cover - not expected here
        return None


@pytest.mark.asyncio
async def test_worker_consumes_and_clears_persisted_force_trigger(tmp_path: Path) -> None:
    """
    A persisted manual force trigger should be consumed by a running worker loop.

    This covers loop-level behavior:
    - scheduler loads trigger from storage
    - worker processes a forced cycle
    - trigger key is cleared after consumption
    """

    db_path = tmp_path / "worker-loop.db"
    db_url = f"sqlite+aiosqlite:///{db_path}"

    queue = SQLiteTrainingQueue(db_url)
    await queue.initialize()

    state_repo = TrainingStateRepository(db_url)
    await state_repo.initialize()
    await state_repo.set_manual_trigger(force=True, source="test.integration")

    scheduler = TrainingScheduler(
        ScheduleConfig(
            trigger_type=TriggerType.MANUAL,
            min_examples=10,
            max_examples=32,
        ),
        queue,
        state_repo=state_repo,
    )
    await scheduler.load_state()

    events = EventBus()
    skipped = asyncio.Event()
    reasons: list[str] = []

    def on_training_skipped(event: Event) -> None:
        reason = str((event.data or {}).get("reason") or "")
        reasons.append(reason)
        if reason == "no_examples":
            skipped.set()

    events.subscribe("training_skipped", on_training_skipped)

    worker = TrainingWorker(
        queue=queue,
        scheduler=scheduler,
        trainer=_DummyTrainer(),  # type: ignore[arg-type]
        lora_manager=_DummyLoRAManager(),  # type: ignore[arg-type]
        filter_pipeline=FilterPipeline([]),
        event_bus=events,
        config=WorkerConfig(
            poll_interval_seconds=0.01,
            max_retries=1,
            retry_delay_seconds=0,
            train_in_background_thread=False,
        ),
    )

    task = asyncio.create_task(worker.start())
    try:
        await asyncio.wait_for(skipped.wait(), timeout=2.0)

        # Trigger should be consumed/cleared after the forced decision is used.
        assert await state_repo.get_manual_trigger() is None
        assert "no_examples" in reasons
    finally:
        await worker.stop()
        await asyncio.wait_for(task, timeout=2.0)
        await queue.close()
        await state_repo.close()
