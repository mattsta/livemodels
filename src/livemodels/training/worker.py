"""
Background training worker.

Loop: wait for the scheduler to trigger -> reserve queued examples -> safety
(policy + PII) -> quality filters -> active-learning selection -> optional
memory replay -> train a LoRA (continuing from the promoted adapter) ->
evaluate against the promoted adapter -> promote if the gate passes.

Queue items are leased, not deleted: they are acked only after a successful
promotion and released (for retry) on failure, so a crash never loses data.
Every cycle is recorded as a training run with a lineage artifact next to the
adapter.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from livemodels.core.events import Event, EventBus
from livemodels.inference.lora_manager import LoRAManager
from livemodels.memory.training import MemoryTrainingBatch, MemoryTrainingSource
from livemodels.storage.training_runs import TrainingRunRepository
from livemodels.training.filters import FilterPipeline
from livemodels.training.formatter import TrainingExample
from livemodels.training.lineage import (
    build_training_lineage_artifact,
    write_training_lineage_artifact,
)
from livemodels.training.lora_trainer import EvaluationPlan, LoRATrainer, TrainingResult
from livemodels.training.queue import QueuedTrainingExample, TrainingQueue
from livemodels.training.safety import SafetyAction, SafetyProcessor
from livemodels.training.scheduler import TrainingScheduler
from livemodels.training.selection import TrainingExampleSelector

log = logging.getLogger(__name__)


class WorkerState(Enum):
    IDLE = "idle"
    TRAINING = "training"
    VALIDATING = "validating"
    PROMOTING = "promoting"
    PAUSED = "paused"
    ERROR = "error"


@dataclass
class WorkerConfig:
    """
    Worker behaviour.

    Attributes:
        poll_interval_seconds: How often to check the scheduler
        max_retries: Consecutive failures before the worker pauses itself
        retry_delay_seconds: Back-off after a failure
        enable_auto_resume: Resume after a failure (until max_retries)
        train_in_background_thread: Run training off the event loop
        resume_from_current_lora: Continue training from the promoted adapter
        queue_lease_seconds: Lease duration for reserved queue items
        max_reserve_attempts: Discard items reserved more than this many times
        gate_promotion: Only promote adapters that pass the evaluation gate
        rejection_cooldown_seconds: After a rejected cycle, wait this long before training
            again (retraining the same data immediately would be rejected again)
    """

    poll_interval_seconds: int = 60
    max_retries: int = 3
    retry_delay_seconds: int = 300
    enable_auto_resume: bool = True
    train_in_background_thread: bool = True
    resume_from_current_lora: bool = True
    queue_lease_seconds: int = 3600
    max_reserve_attempts: int = 3
    gate_promotion: bool = True
    rejection_cooldown_seconds: int = 3600


@dataclass
class _Batch:
    reserved: list[QueuedTrainingExample]
    selected: list[QueuedTrainingExample]
    memory: MemoryTrainingBatch
    memory_examples: list[TrainingExample]

    @property
    def examples(self) -> list[TrainingExample]:
        return [item.example for item in self.selected] + self.memory_examples


class TrainingWorker:
    """Autonomous background training worker."""

    def __init__(
        self,
        queue: TrainingQueue,
        scheduler: TrainingScheduler,
        trainer: LoRATrainer,
        lora_manager: LoRAManager,
        filter_pipeline: FilterPipeline,
        event_bus: EventBus,
        config: WorkerConfig | None = None,
        output_dir_root: Path | None = None,
        run_repo: TrainingRunRepository | None = None,
        safety_processor: SafetyProcessor | None = None,
        selector: TrainingExampleSelector | None = None,
        selection_action: str = "release",
        memory_source: MemoryTrainingSource | None = None,
        evaluation_plan: EvaluationPlan | None = None,
    ):
        self.queue = queue
        self.scheduler = scheduler
        self.trainer = trainer
        self.lora_manager = lora_manager
        self.filter_pipeline = filter_pipeline
        self.events = event_bus
        self.config = config or WorkerConfig()
        self.output_dir_root = output_dir_root
        self.run_repo = run_repo
        self.safety_processor = safety_processor
        self.selector = selector
        self.selection_action = selection_action
        self.memory_source = memory_source
        self.evaluation_plan = evaluation_plan or EvaluationPlan()

        self.state = WorkerState.IDLE
        self._running = False
        self._consecutive_errors = 0
        self._last_cycle: dict[str, Any] | None = None
        self._cooldown_until: float = 0.0

    # -------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        """Run until :meth:`stop` is called."""
        self._running = True
        self.events.publish(Event("worker_started", {"state": self.state.value}))
        while self._running:
            try:
                if self.state == WorkerState.PAUSED:
                    await asyncio.sleep(self.config.poll_interval_seconds)
                    continue
                if time.monotonic() < self._cooldown_until:
                    self.state = WorkerState.IDLE
                    await asyncio.sleep(self.config.poll_interval_seconds)
                    continue
                should_train, reason = await self.scheduler.should_train()
                if should_train:
                    await self.run_cycle(reason)
                else:
                    self.state = WorkerState.IDLE
                    await asyncio.sleep(self.config.poll_interval_seconds)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.exception("training worker error")
                await self._handle_error(e)

    async def stop(self) -> None:
        self._running = False
        self.events.publish(Event("worker_stopped", {"state": self.state.value}))

    def pause(self) -> None:
        if self.state != WorkerState.TRAINING:
            self.state = WorkerState.PAUSED
            self.events.publish(Event("worker_paused"))

    def resume(self) -> None:
        if self.state == WorkerState.PAUSED:
            self.state = WorkerState.IDLE
            self.events.publish(Event("worker_resumed"))

    # ------------------------------------------------------------------ cycle

    async def run_cycle(self, trigger_reason: str) -> dict[str, Any]:
        """Execute one full training cycle. Returns a summary dict."""
        self.state = WorkerState.TRAINING
        self.events.publish(
            Event(
                "training_cycle_started",
                {"reason": trigger_reason, "queue_size": await self.queue.size()},
            )
        )
        release_ids: list[str] = []
        run_id: str | None = None
        sync = getattr(self.lora_manager, "sync_from_registry", None)
        if sync is not None:
            # The active adapter may have changed via CLI/API rollback or promote.
            await sync()
        try:
            batch, release_ids, skip_reason = await self._prepare_batch()
            if batch is None:
                return self._finish({"status": "skipped", "reason": skip_reason})

            examples = batch.examples
            self.events.publish(
                Event(
                    "training_started",
                    {"example_count": len(examples), "memory_examples": len(batch.memory_examples)},
                )
            )
            output_dir = None
            if self.output_dir_root:
                output_dir = self.output_dir_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            current = self.lora_manager.current
            resume_from = (
                current.path if (self.config.resume_from_current_lora and current) else None
            )
            plan = EvaluationPlan(
                enabled=self.evaluation_plan.enabled,
                holdout_fraction=self.evaluation_plan.holdout_fraction,
                min_examples_for_holdout=self.evaluation_plan.min_examples_for_holdout,
                anchors=self.evaluation_plan.anchors,
                baseline_lora=current.path if current else None,
                options=self.evaluation_plan.options,
            )
            extra: dict[str, Any] = {
                "queue_examples": len(batch.selected),
                "memory_examples": len(batch.memory_examples),
                "memory_blocks": batch.memory.blocks_selected,
                "resumed_from": str(resume_from) if resume_from else None,
            }
            if self.run_repo:
                run_id = await self.run_repo.create_run(
                    run_type="auto_sft",
                    status="started",
                    base_model_path=self.trainer.base_model_path,
                    trigger_reason=trigger_reason,
                    examples_total=len(batch.reserved) + len(batch.memory_examples),
                    examples_used=len(examples),
                    extra_metadata=extra,
                )

            result = await self._train(examples, output_dir, resume_from, plan)
            self.state = WorkerState.VALIDATING
            report = result.evaluation
            passed = result.validation_passed
            if report is not None:
                self.events.publish(
                    Event(
                        "training_evaluated",
                        {"passed": passed, "summary": report.summary(), "run_id": run_id},
                    )
                )

            if self.config.gate_promotion and not passed:
                await self.queue.release(release_ids)
                release_ids = []
                self._cooldown_until = time.monotonic() + self.config.rejection_cooldown_seconds
                await self._record(run_id, "rejected", result, trigger_reason, batch, extra)
                self.events.publish(
                    Event(
                        "training_validation_failed",
                        {
                            "output_path": str(result.output_dir),
                            "reason": report.summary() if report else "",
                        },
                    )
                )
                return self._finish(
                    {"status": "rejected", "output_path": str(result.output_dir), "run_id": run_id}
                )

            self.state = WorkerState.PROMOTING
            version_id = f"auto-{result.output_dir.name}"
            await self.lora_manager.swap(
                result.output_dir,
                version_id=version_id,
                source="auto",
                metadata={
                    "trigger_reason": trigger_reason,
                    "example_count": len(examples),
                    "evaluation": _evaluation_summary(result),
                },
            )
            await self.queue.ack([item.id for item in batch.selected])
            release_ids = []
            if self.memory_source and batch.memory.consumed:
                await self.memory_source.mark_used(batch.memory)
            await self.scheduler.record_training_complete()
            self._consecutive_errors = 0
            await self._record(run_id, "completed", result, trigger_reason, batch, extra)
            self.events.publish(
                Event(
                    "training_cycle_complete",
                    {
                        "version_id": version_id,
                        "examples_used": len(examples),
                        "output_path": str(result.output_dir),
                    },
                )
            )
            return self._finish(
                {
                    "status": "promoted",
                    "version_id": version_id,
                    "output_path": str(result.output_dir),
                    "run_id": run_id,
                }
            )
        except BaseException as e:  # includes cancellation at shutdown: never leak leases
            if release_ids:
                with contextlib.suppress(Exception):
                    await asyncio.shield(self.queue.release(release_ids))
            if self.run_repo and run_id:
                await self.run_repo.update_run(
                    run_id, status="failed", error=str(e), completed_at=datetime.now()
                )
            self.events.publish(
                Event("training_cycle_failed", {"error": str(e), "error_type": type(e).__name__})
            )
            raise
        finally:
            self.state = WorkerState.IDLE

    # Back-compat alias used by older tests/integrations.
    async def _execute_training_cycle(self, trigger_reason: str) -> dict[str, Any]:
        return await self.run_cycle(trigger_reason)

    def _finish(self, summary: dict[str, Any]) -> dict[str, Any]:
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        self._last_cycle = summary
        if summary.get("status") == "skipped":
            self.events.publish(Event("training_skipped", {"reason": summary.get("reason")}))
        return summary

    async def _train(
        self,
        examples: list[TrainingExample],
        output_dir: Path | None,
        resume_from: Path | None,
        plan: EvaluationPlan,
    ) -> TrainingResult:
        kwargs: dict[str, Any] = {
            "output_dir": output_dir,
            "resume_from_lora": resume_from,
            "evaluation": plan,
        }
        if self.config.train_in_background_thread:
            return await asyncio.to_thread(self.trainer.train_sft, examples, **kwargs)
        return self.trainer.train_sft(examples, **kwargs)

    async def _record(
        self,
        run_id: str | None,
        status: str,
        result: TrainingResult,
        trigger_reason: str,
        batch: _Batch,
        extra: dict[str, Any],
    ) -> None:
        if not (self.run_repo and run_id):
            return
        completed_at = datetime.now()
        validation = result.validation or {}
        await self.run_repo.update_run(
            run_id,
            status=status,
            output_path=str(result.output_dir),
            metrics=result.metrics,
            validation_metrics=validation,
            completed_at=completed_at,
        )
        lineage = build_training_lineage_artifact(
            run_id=run_id,
            run_type="auto_sft",
            status=status,
            base_model_path=self.trainer.base_model_path,
            output_path=str(result.output_dir),
            trigger_reason=trigger_reason,
            examples_total=len(batch.reserved) + len(batch.memory_examples),
            examples_used=len(batch.examples),
            metrics=result.metrics,
            validation_metrics=validation,
            extra_metadata=extra,
            completed_at=completed_at,
        )
        write_training_lineage_artifact(result.output_dir, lineage)

    # -------------------------------------------------------- batch building

    async def _prepare_batch(self) -> tuple[_Batch | None, list[str], str]:
        """Reserve and clean a batch. Returns (batch or None, ids to release, skip reason)."""
        reserved = await self.queue.reserve_batch(
            self.scheduler.config.max_examples, lease_seconds=self.config.queue_lease_seconds
        )
        if not reserved:
            return None, [], "no_examples"
        try:
            return await self._clean_batch(reserved)
        except BaseException:
            # Safety/filter/selector/memory failure: return the leases now instead of
            # waiting for them to expire (only still-reserved items are affected).
            with contextlib.suppress(Exception):
                await asyncio.shield(self.queue.release([i.id for i in reserved]))
            raise

    async def _clean_batch(
        self, reserved: list[QueuedTrainingExample]
    ) -> tuple[_Batch | None, list[str], str]:
        if self.config.max_reserve_attempts > 0:
            over = [i for i in reserved if i.attempts > self.config.max_reserve_attempts]
            if over:
                await self.queue.discard([i.id for i in over])
                self.events.publish(
                    Event(
                        "training_examples_discarded",
                        {"reason": "max_attempts_exceeded", "count": len(over)},
                    )
                )
                reserved = [i for i in reserved if i.attempts <= self.config.max_reserve_attempts]
        if not reserved:
            return None, [], "max_attempts_exceeded"

        items = reserved
        examples = [i.example for i in items]
        if self.safety_processor:
            outcome = self.safety_processor.process_examples(examples)
            kept: list[QueuedTrainingExample] = []
            blocked: list[str] = []
            for o in outcome.outcomes:
                item = reserved[o.index]
                if o.action == SafetyAction.BLOCK or o.example is None:
                    blocked.append(item.id)
                    continue
                item.example = o.example
                kept.append(item)
            if blocked:
                await self.queue.discard(blocked)
            self.events.publish(
                Event(
                    "training_safety_complete",
                    {
                        "blocked_count": outcome.blocked,
                        "redacted_count": outcome.redacted,
                        "reasons": outcome.reasons,
                    },
                )
            )
            items = kept
        if not items:
            return None, [], "all_blocked"

        passed = self.filter_pipeline.apply([i.example for i in items])
        keys = {(e.conversation_id, e.message_id) for e in passed}
        filtered = [i for i in items if (i.example.conversation_id, i.example.message_id) in keys]
        rejected = [i for i in items if i not in filtered]
        if rejected:
            await self.queue.discard([i.id for i in rejected])
        self.events.publish(
            Event(
                "training_filtering_complete",
                {
                    "original_count": len(items),
                    "filtered_count": len(filtered),
                    "rejected_count": len(rejected),
                },
            )
        )
        if not filtered:
            return None, [], "all_filtered"

        selected = filtered
        if self.selector:
            selection = self.selector.select([i.example for i in filtered])
            sel_keys = {(e.conversation_id, e.message_id) for e in selection.selected}
            selected = [
                i for i in filtered if (i.example.conversation_id, i.example.message_id) in sel_keys
            ]
            unselected = [i.id for i in filtered if i not in selected]
            if unselected:
                if self.selection_action == "discard":
                    await self.queue.discard(unselected)
                else:
                    # Not trained on this cycle: don't count it as an attempt.
                    await self.queue.release(unselected, refund_attempt=True)
            self.events.publish(
                Event(
                    "training_selection_complete",
                    {
                        "original_count": len(filtered),
                        "selected_count": len(selected),
                        "dropped_count": len(unselected),
                        "deduped_count": selection.stats.deduped,
                        "signal_selected": selection.stats.signal_selected,
                        "diversity_selected": selection.stats.diversity_selected,
                    },
                )
            )
        if not selected:
            return None, [], "all_unselected"

        memory = MemoryTrainingBatch(examples=[], blocks_selected=0, chains_considered=0)
        memory_examples: list[TrainingExample] = []
        if self.memory_source:
            memory = await self.memory_source.load_examples()
            memory_examples = memory.examples
            if memory_examples and self.safety_processor:
                outcome = self.safety_processor.process_examples(memory_examples)
                memory_examples = [
                    o.example
                    for o in outcome.outcomes
                    if o.action != SafetyAction.BLOCK and o.example is not None
                ]
            if memory_examples:
                # Filter jointly with the queue batch so replay can't duplicate fresh data.
                combined = self.filter_pipeline.apply(
                    [i.example for i in selected] + memory_examples
                )
                queue_keys = {(i.example.conversation_id, i.example.message_id) for i in selected}
                memory_examples = [
                    e for e in combined if (e.conversation_id, e.message_id) not in queue_keys
                ]
            self.events.publish(
                Event(
                    "memory_examples_loaded",
                    {
                        "blocks_selected": memory.blocks_selected,
                        "chains_considered": memory.chains_considered,
                        "examples_loaded": len(memory_examples),
                    },
                )
            )

        batch = _Batch(
            reserved=reserved, selected=selected, memory=memory, memory_examples=memory_examples
        )
        return batch, [i.id for i in selected], ""

    # ---------------------------------------------------------------- errors

    async def _handle_error(self, error: Exception) -> None:
        self._consecutive_errors += 1
        self.state = WorkerState.ERROR
        self.events.publish(
            Event(
                "worker_error",
                {
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "consecutive_errors": self._consecutive_errors,
                },
            )
        )
        if self._consecutive_errors < self.config.max_retries:
            if self.config.enable_auto_resume:
                await asyncio.sleep(self.config.retry_delay_seconds)
                self.state = WorkerState.IDLE
                self.events.publish(Event("worker_auto_resumed"))
        else:
            self.state = WorkerState.PAUSED
            self.events.publish(
                Event(
                    "worker_paused_due_to_errors", {"consecutive_errors": self._consecutive_errors}
                )
            )

    def get_status(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "running": self._running,
            "consecutive_errors": self._consecutive_errors,
            "current_lora": (
                self.lora_manager.current.version_id if self.lora_manager.current else None
            ),
            "last_cycle": self._last_cycle,
            "scheduler_status": self.scheduler.get_status(),
        }


def _evaluation_summary(result: TrainingResult) -> dict[str, Any]:
    report = result.evaluation
    if report is None:
        return {}
    data = report.to_dict()
    return {
        "passed": data["passed"],
        "checks": data["checks"],
        "holdout_relative_change": (data.get("holdout") or {}).get("relative_change"),
        "anchor_relative_change": (data.get("anchors") or {}).get("relative_change"),
    }
