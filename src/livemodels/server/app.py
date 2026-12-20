"""
FastAPI application factory.

Lifecycle (``lifespan``):

1. Initialize storage and state.
2. Create the engine (unless injected) and load the startup adapter:
   ``--lora`` > promoted adapter > ``model.lora_path``.
3. Optionally warm up (load weights before accepting traffic; ``/readyz``
   reports 503 until then).
4. With auto-enqueue/auto-train, build the training stack (and start the worker).
5. Start the adapter watcher, which loads newly promoted adapters (e.g. from a
   standalone ``livemodels worker run``) without a restart.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from livemodels import __version__
from livemodels.config import Config
from livemodels.core.events import Event, EventBus
from livemodels.inference.engine import InferenceEngine
from livemodels.observability import EventLogger, EventMetrics
from livemodels.server.context import ServerContext
from livemodels.server.loras import load_lora_registry
from livemodels.server.personas import load_personality_registry
from livemodels.server.routes import admin, chat, conversations, experiments, health
from livemodels.server.security import install_security
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training.adapters import AdapterRegistry, apply_startup_adapter
from livemodels.training.queue import SQLiteTrainingQueue

log = logging.getLogger(__name__)


async def _watch_adapters(ctx: ServerContext, interval: float) -> None:
    """Follow the promoted adapter (unless pinned with --lora)."""
    while True:
        await asyncio.sleep(interval)
        if ctx.pinned_lora:
            continue
        try:
            active = await ctx.adapters.get_active()
            target = active.path if active and await anyio.Path(active.path).exists() else None
            if target != ctx.engine.current_lora:
                if target:
                    await ctx.engine.load_lora(target)
                else:
                    await ctx.engine.unload_lora()
                ctx.events.publish(Event("adapter_reloaded", {"path": target}))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("adapter watcher failed")


def create_app(
    config: Config,
    auto_train: bool = False,
    engine_override: str | None = None,
    persona_file: Path | None = None,
    lora_file: Path | None = None,
    engine: InferenceEngine | None = None,
    default_lora: str | None = None,
    warmup: bool = False,
) -> FastAPI:
    """Create the API application. ``engine`` may be injected (tests, embedding)."""
    if engine_override:
        config.model.engine = engine_override  # type: ignore[assignment]
    auto_train = auto_train or config.training.auto_train
    auto_enqueue = auto_train or config.training.auto_enqueue

    if engine is None:
        from livemodels.inference.factory import create_engine

        engine = create_engine(config)
    resolved_engine = engine

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config.ensure_directories()
        events = EventBus()
        storage = ConversationRepository(config.storage.db_url)
        await storage.initialize()
        state_repo = TrainingStateRepository(config.storage.db_url)
        await state_repo.initialize()
        queue = SQLiteTrainingQueue(config.storage.db_url)
        await queue.initialize()
        ctx = ServerContext(
            config=config,
            engine=resolved_engine,
            storage=storage,
            state_repo=state_repo,
            adapters=AdapterRegistry(state_repo),
            queue=queue,
            events=events,
            metrics=EventMetrics(events),
            persona_registry=load_personality_registry(persona_file),
            lora_registry=load_lora_registry(lora_file),
            pinned_lora=default_lora,
            persona_file=persona_file,
            lora_file=lora_file,
        )
        app.state.ctx = ctx
        EventLogger(events)
        try:
            reason = await apply_startup_adapter(
                resolved_engine,
                ctx.adapters,
                explicit=default_lora,
                configured=config.model.lora_path,
            )
            log.info("startup adapter: %s", reason)
            if warmup:
                await resolved_engine.warmup()
        except Exception as exc:
            ctx.startup_error = f"{type(exc).__name__}: {exc}"
            log.exception("startup failed; /readyz will report not ready")

        if auto_enqueue:
            from livemodels.training.runtime import build_training_stack

            ctx.training_stack = await build_training_stack(
                config=config,
                engine=resolved_engine,
                storage=storage,
                auto_enqueue=True,
                events=events,
            )
            # Pinned with --lora: record promotions, but keep serving the pinned adapter.
            ctx.training_stack.lora_manager.apply_to_engine = default_lora is None
            if auto_train:
                ctx.background.append(asyncio.create_task(ctx.training_stack.worker.start()))
        if config.api.adapter_watch_seconds > 0:
            ctx.background.append(
                asyncio.create_task(_watch_adapters(ctx, config.api.adapter_watch_seconds))
            )
        try:
            yield
        finally:
            if ctx.training_stack is not None:
                await ctx.training_stack.worker.stop()
            for task in ctx.background:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            if ctx.training_stack is not None:
                await ctx.training_stack.close()
            await resolved_engine.close()
            await queue.close()
            await state_repo.close()
            await storage.close()

    app = FastAPI(
        title="LiveModels API",
        description="OpenAI-compatible chat with continuous learning from feedback.",
        version=__version__,
        lifespan=lifespan,
    )
    install_security(app, config.api)
    headers = list(config.api.allow_headers)
    if config.api.api_key_header not in headers:
        headers.append(config.api.api_key_header)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.api.allow_origins),
        allow_credentials=config.api.allow_credentials,
        allow_methods=list(config.api.allow_methods),
        allow_headers=headers,
    )
    for module in (health, chat, conversations, admin, experiments):
        app.include_router(module.router)
    return app
