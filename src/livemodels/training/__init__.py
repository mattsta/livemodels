"""
Training pipeline components.

Exports are resolved lazily so importing a light module (e.g. the formatter)
doesn't pull in torch/transformers/TRL, and so subpackages can import each
other without cycles.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from livemodels.training.dpo_trainer import DPOConfig, DPOLoRATrainer, DPOTrainingConfig
    from livemodels.training.filters import FilterPipeline, QualityFilter
    from livemodels.training.formatter import TrainingExample, TrainingFormatter
    from livemodels.training.lora_trainer import LoRAConfig, LoRATrainer, TrainingConfig
    from livemodels.training.queue import SQLiteTrainingQueue, TrainingQueue
    from livemodels.training.runtime import TrainingStack, build_training_stack
    from livemodels.training.scheduler import ScheduleConfig, TrainingScheduler, TriggerType
    from livemodels.training.worker import TrainingWorker, WorkerConfig, WorkerState

_EXPORTS = {
    "DPOConfig": "dpo_trainer",
    "DPOLoRATrainer": "dpo_trainer",
    "DPOTrainingConfig": "dpo_trainer",
    "FilterPipeline": "filters",
    "QualityFilter": "filters",
    "TrainingExample": "formatter",
    "TrainingFormatter": "formatter",
    "LoRAConfig": "lora_trainer",
    "LoRATrainer": "lora_trainer",
    "TrainingConfig": "lora_trainer",
    "SQLiteTrainingQueue": "queue",
    "TrainingQueue": "queue",
    "ScheduleConfig": "scheduler",
    "TrainingScheduler": "scheduler",
    "TriggerType": "scheduler",
    "TrainingStack": "runtime",
    "build_training_stack": "runtime",
    "TrainingWorker": "worker",
    "WorkerConfig": "worker",
    "WorkerState": "worker",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'livemodels.training' has no attribute {name!r}")
    return getattr(importlib.import_module(f"livemodels.training.{module}"), name)
