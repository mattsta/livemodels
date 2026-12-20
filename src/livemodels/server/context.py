"""Per-application server state shared by all routes."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import Request

from livemodels.config import Config
from livemodels.core.events import EventBus
from livemodels.inference.engine import InferenceEngine
from livemodels.observability import EventMetrics
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training.adapters import AdapterRegistry
from livemodels.training.queue import SQLiteTrainingQueue

if TYPE_CHECKING:
    from livemodels.lora.registry import LoRARegistry
    from livemodels.personality.registry import PersonalityRegistry
    from livemodels.training.runtime import TrainingStack


@dataclass
class ServerContext:
    """Everything a request handler needs, created once per app in the lifespan."""

    config: Config
    engine: InferenceEngine
    storage: ConversationRepository
    state_repo: TrainingStateRepository
    adapters: AdapterRegistry
    queue: SQLiteTrainingQueue
    events: EventBus
    metrics: EventMetrics
    persona_registry: PersonalityRegistry
    lora_registry: LoRARegistry
    training_stack: TrainingStack | None = None
    pinned_lora: str | None = None  # explicit --lora: don't follow promotions
    engine_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started_at: float = field(default_factory=time.time)
    startup_error: str | None = None
    background: list[asyncio.Task[Any]] = field(default_factory=list)
    persona_file: Path | None = None
    lora_file: Path | None = None

    @property
    def state_store(self) -> TrainingStateRepository:
        return self.training_stack.state_repo if self.training_stack else self.state_repo


def get_ctx(request: Request) -> ServerContext:
    ctx: ServerContext = request.app.state.ctx
    return ctx
