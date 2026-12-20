"""Worker promotes only adapters that pass evaluation; rejected batches are released."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from livemodels.core.events import EventBus
from livemodels.evaluation import EvaluationReport, GateCheck
from livemodels.training.filters import FilterPipeline
from livemodels.training.formatter import TrainingExample
from livemodels.training.lora_trainer import TrainingResult
from livemodels.training.queue import SQLiteTrainingQueue
from livemodels.training.scheduler import ScheduleConfig, TrainingScheduler, TriggerType
from livemodels.training.worker import TrainingWorker, WorkerConfig


class FakeTrainer:
    base_model_path = "stub"

    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.calls: list[dict[str, Any]] = []

    def train_sft(self, examples: list[TrainingExample], **kwargs: Any) -> TrainingResult:
        out: Path = kwargs["output_dir"]
        out.mkdir(parents=True)
        self.calls.append(kwargs)
        status = "pass" if self.passed else "fail"
        report = EvaluationReport(
            candidate="default",
            baseline="base",
            holdout=None,
            holdout_vs_base=None,
            anchors=None,
            smoke=None,
            checks=[GateCheck("holdout_loss", status, "test")],
        )
        return TrainingResult(output_dir=out, metrics={"loss": 1.0}, evaluation=report)


class FakeLoRAManager:
    current = None

    def __init__(self) -> None:
        self.swaps: list[Path] = []

    async def swap(self, path: Path, **kwargs: Any) -> None:
        self.swaps.append(path)


async def _worker(
    tmp_path: Path, passed: bool
) -> tuple[TrainingWorker, SQLiteTrainingQueue, FakeTrainer, FakeLoRAManager]:
    queue = SQLiteTrainingQueue(f"sqlite+aiosqlite:///{tmp_path / 'q.db'}")
    await queue.initialize()
    for i in range(3):
        await queue.enqueue(
            TrainingExample(
                prompt=f"question number {i}",
                completion=f"answer number {i}",
                conversation_id="c",
                message_id=str(i),
            )
        )
    scheduler = TrainingScheduler(
        ScheduleConfig(trigger_type=TriggerType.MANUAL, min_examples=1, max_examples=10), queue
    )
    trainer, manager = FakeTrainer(passed), FakeLoRAManager()
    worker = TrainingWorker(
        queue=queue,
        scheduler=scheduler,
        trainer=trainer,  # type: ignore[arg-type]
        lora_manager=manager,  # type: ignore[arg-type]
        filter_pipeline=FilterPipeline([]),
        event_bus=EventBus(),
        config=WorkerConfig(train_in_background_thread=False),
        output_dir_root=tmp_path / "out",
    )
    return worker, queue, trainer, manager


@pytest.mark.asyncio
async def test_passing_adapter_is_promoted_and_items_acked(tmp_path: Path) -> None:
    worker, queue, _, manager = await _worker(tmp_path, passed=True)
    summary = await worker.run_cycle("test")
    assert summary["status"] == "promoted"
    assert len(manager.swaps) == 1
    assert (await queue.get_stats())["pending_size"] == 0
    await queue.close()


@pytest.mark.asyncio
async def test_failing_adapter_is_rejected_and_items_released(tmp_path: Path) -> None:
    worker, queue, _, manager = await _worker(tmp_path, passed=False)
    summary = await worker.run_cycle("test")
    assert summary["status"] == "rejected"
    assert manager.swaps == []
    assert (await queue.get_stats())["pending_size"] == 3  # released for a later attempt
    await queue.close()


@pytest.mark.asyncio
async def test_empty_queue_reports_reason(tmp_path: Path) -> None:
    worker, queue, *_ = await _worker(tmp_path, passed=True)
    await worker.run_cycle("first")
    summary = await worker.run_cycle("second")
    assert summary == {**summary, "status": "skipped", "reason": "no_examples"}
    await queue.close()
