"""
Always-on learning stack.

:func:`build_training_stack` wires storage, queue, scheduler, trainer, adapter
registry, (experimental) memory and the background worker from config in one
place, so the chat CLI, API server and ``livemodels worker`` behave the same.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

from livemodels.config import Config
from livemodels.core.events import EventBus
from livemodels.inference.engine import InferenceEngine
from livemodels.inference.lora_manager import LoRAManager, LoRAVersion
from livemodels.memory.adapter import MemoryTrainingAdapter
from livemodels.memory.manager import MemoryManager
from livemodels.memory.policy import TieredMemoryPolicy
from livemodels.memory.store import SQLiteMemoryStore
from livemodels.memory.training import MemoryTrainingOptions, MemoryTrainingSource
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_runs import TrainingRunRepository
from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training import builders
from livemodels.training.adapters import AdapterRegistry
from livemodels.training.filters import FilterPipeline
from livemodels.training.formatter import TrainingFormatter
from livemodels.training.integration import ConversationHandler
from livemodels.training.lora_trainer import LoRATrainer
from livemodels.training.queue import SQLiteTrainingQueue
from livemodels.training.safety import SafetyProcessor, build_safety_processor
from livemodels.training.scheduler import ScheduleConfig, TrainingScheduler, TriggerType
from livemodels.training.selection import TrainingExampleSelector, build_example_selector
from livemodels.training.worker import TrainingWorker, WorkerConfig

log = logging.getLogger(__name__)


@dataclass
class TrainingStack:
    """Container for always-on learning components."""

    storage: ConversationRepository
    queue: SQLiteTrainingQueue
    formatter: TrainingFormatter
    filter_pipeline: FilterPipeline
    scheduler: TrainingScheduler
    trainer: LoRATrainer
    lora_manager: LoRAManager
    worker: TrainingWorker
    events: EventBus
    handler: ConversationHandler
    runs: TrainingRunRepository
    state_repo: TrainingStateRepository
    adapters: AdapterRegistry
    safety_processor: SafetyProcessor | None
    selector: TrainingExampleSelector | None
    memory_source: MemoryTrainingSource | None
    memory_store: SQLiteMemoryStore | None = None

    async def close(self) -> None:
        """Release trainer memory and database connections."""
        self.trainer.cleanup()
        await self.queue.close()
        await self.runs.close()
        await self.state_repo.close()
        if self.memory_store is not None:
            await self.memory_store.close()


async def build_training_stack(
    config: Config,
    engine: InferenceEngine,
    storage: ConversationRepository | None = None,
    base_model_path: str | None = None,
    save_conversation: bool = True,
    auto_enqueue: bool | None = None,
    events: EventBus | None = None,
) -> TrainingStack:
    """Build the always-on training stack from config."""
    events = events or EventBus()
    db_url = config.storage.db_url

    storage = storage or ConversationRepository(db_url)
    await storage.initialize()
    queue = SQLiteTrainingQueue(db_url)
    await queue.initialize()
    state_repo = TrainingStateRepository(db_url)
    await state_repo.initialize()
    run_repo = TrainingRunRepository(db_url)
    await run_repo.initialize()
    adapters = AdapterRegistry(state_repo)

    formatter = builders.formatter(config)
    filter_pipeline = builders.filter_pipeline(config, engine=engine)
    safety_processor = build_safety_processor(config)

    selector = build_example_selector(config.selection)
    if config.extensions.training_selector:
        from livemodels.extensions.runtime import load_validated_extension_instance

        plugin, _, _ = load_validated_extension_instance(
            contract_name="training_selector",
            spec=config.extensions.training_selector,
            default_version=config.extensions.training_selector_version,
            auto_discover_entry_points=config.extensions.auto_discover_entry_points,
            constructor_kwargs={
                "config": config,
                "selection_config": config.selection,
                "engine": engine,
                "default_selector": selector,
            },
        )
        selector = cast(TrainingExampleSelector, plugin)

    scheduler = TrainingScheduler(
        ScheduleConfig(
            trigger_type=TriggerType(config.training.trigger_type),
            time_interval_hours=config.training.training_interval_hours,
            min_examples=config.training.min_examples_for_training,
            max_examples=config.training.max_examples_per_batch,
        ),
        queue,
        state_repo=state_repo,
    )
    await scheduler.load_state()

    trainer = LoRATrainer(
        base_model_path=base_model_path or config.model.model_path,
        output_dir=config.storage.loras_dir,
        lora_config=builders.lora_config(config),
        training_config=builders.training_config(config),
        chat_format=formatter.format,
        train_on_inputs=config.training.train_on_inputs,
        load_options=builders.load_options(config, for_training=True),
    )

    lora_manager = LoRAManager(engine, registry=adapters)
    if engine.current_lora:
        active = await adapters.get_active()
        lora_manager.current = LoRAVersion(
            path=Path(engine.current_lora),
            version_id=active.version_id if active else "startup",
            loaded_at=datetime.now(),
            metadata={"source": "engine"},
        )

    memory_manager = None
    memory_source = None
    memory_store = None
    if config.memory.enabled:
        log.warning("experimental feature enabled: memory chains (see docs/EXPERIMENTAL.md)")
        memory_store = SQLiteMemoryStore(db_url)
        await memory_store.initialize()
        m = config.memory
        memory_manager = MemoryManager(
            store=memory_store,
            policy=TieredMemoryPolicy(
                max_tokens_per_block=m.max_tokens_per_block,
                max_seconds_per_block=m.max_seconds_per_block,
                high_resolution_blocks=m.high_resolution_blocks,
                consolidation_factor=m.consolidation_factor,
                consolidation_strategy=m.consolidation_strategy,
                consolidation_max_messages=m.consolidation_max_messages,
                pruning_enabled=m.pruning_enabled,
                pruning_max_tokens=m.pruning_max_tokens,
                pruning_max_blocks=m.pruning_max_blocks,
                pruning_max_age_seconds=m.pruning_max_age_seconds,
                pruning_keep_min_blocks=m.pruning_keep_min_blocks,
            ),
            event_bus=events,
        )
        if config.memory_training.enabled:
            mt = config.memory_training
            memory_source = MemoryTrainingSource(
                store=memory_store,
                adapter=MemoryTrainingAdapter(formatter),
                options=MemoryTrainingOptions(
                    max_blocks_per_run=mt.max_blocks_per_run,
                    max_chains_per_run=mt.max_chains_per_run,
                    include_consolidated=mt.include_consolidated,
                    include_high_res=mt.include_high_res,
                    min_block_age_seconds=mt.min_block_age_seconds,
                    min_reuse_seconds=mt.min_reuse_seconds,
                    block_order=mt.block_order,
                    max_examples_per_block=mt.max_examples_per_block,
                ),
            )
    elif config.memory_training.enabled:
        log.warning("memory_training.enabled has no effect unless memory.enabled is true")

    output_dir_root = config.storage.loras_dir / "auto"
    output_dir_root.mkdir(parents=True, exist_ok=True)
    worker = TrainingWorker(
        queue=queue,
        scheduler=scheduler,
        trainer=trainer,
        lora_manager=lora_manager,
        filter_pipeline=filter_pipeline,
        event_bus=events,
        config=WorkerConfig(
            poll_interval_seconds=config.training.poll_interval_seconds,
            queue_lease_seconds=config.training.queue_lease_seconds,
            max_reserve_attempts=config.training.max_queue_attempts,
            gate_promotion=config.evaluation.gate_promotion,
            rejection_cooldown_seconds=config.training.rejection_cooldown_seconds,
        ),
        output_dir_root=output_dir_root,
        run_repo=run_repo,
        safety_processor=safety_processor,
        selector=selector,
        selection_action=config.selection.unselected_action,
        memory_source=memory_source,
        evaluation_plan=builders.evaluation_plan(config),
    )

    handler = ConversationHandler(
        storage=storage,
        training_queue=queue,
        formatter=formatter,
        event_bus=events,
        auto_enqueue=auto_enqueue
        if auto_enqueue is not None
        else (config.training.auto_enqueue or config.training.auto_train),
        save_conversation=save_conversation,
        memory_manager=memory_manager,
    )

    return TrainingStack(
        storage=storage,
        queue=queue,
        formatter=formatter,
        filter_pipeline=filter_pipeline,
        scheduler=scheduler,
        trainer=trainer,
        lora_manager=lora_manager,
        worker=worker,
        events=events,
        handler=handler,
        runs=run_repo,
        state_repo=state_repo,
        adapters=adapters,
        safety_processor=safety_processor,
        selector=selector,
        memory_source=memory_source,
        memory_store=memory_store,
    )
