"""Liveness, readiness, metrics, and model listing."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, PlainTextResponse

from livemodels import __version__
from livemodels.server.context import ServerContext, get_ctx

router = APIRouter()


@router.get("/")
async def root() -> dict[str, Any]:
    return {"name": "LiveModels API", "version": __version__, "docs": "/docs"}


@router.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Liveness: the process is up and serving HTTP."""
    return {"status": "ok"}


@router.get("/readyz", tags=["ops"])
async def readyz(ctx: ServerContext = Depends(get_ctx)) -> JSONResponse:
    """Readiness: model weights loaded and the database reachable (503 otherwise)."""
    checks: dict[str, Any] = {"model_loaded": ctx.engine.is_loaded}
    try:
        await ctx.storage.count()
        checks["database"] = True
    except Exception as exc:
        checks["database"] = False
        checks["database_error"] = str(exc)
    if ctx.startup_error:
        checks["startup_error"] = ctx.startup_error
    ready = bool(checks["model_loaded"] and checks["database"] and not ctx.startup_error)
    return JSONResponse(status_code=200 if ready else 503, content={"ready": ready, **checks})


@router.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
async def metrics(ctx: ServerContext = Depends(get_ctx)) -> str:
    """Prometheus metrics: event counters, queue depth, adapter state."""
    gauges: list[tuple[str, float, str]] = [
        ("model_loaded", 1.0 if ctx.engine.is_loaded else 0.0, "Model weights are loaded."),
        (
            "adapter_active",
            1.0 if ctx.engine.current_lora else 0.0,
            "A default LoRA adapter is active.",
        ),
    ]
    stack = ctx.training_stack
    if stack is not None:
        stats = await stack.queue.get_stats()
        gauges += [
            ("queue_pending", float(stats.get("pending_size", 0)), "Training examples waiting."),
            (
                "queue_reserved",
                float(stats.get("reserved_size", 0)),
                "Training examples leased by the worker.",
            ),
            (
                "worker_errors",
                float(stack.worker.get_status()["consecutive_errors"]),
                "Consecutive worker errors.",
            ),
        ]
        last = await stack.state_repo.get_last_training()
        if last:
            gauges.append(
                ("last_training_timestamp_seconds", last.timestamp(), "Unix time of last training.")
            )
    return ctx.metrics.render(gauges)


@router.get("/v1/models", tags=["openai"])
async def list_models(ctx: ServerContext = Depends(get_ctx)) -> dict[str, Any]:
    """OpenAI-compatible model list. Any listed id (or any string) may be used as ``model``."""
    created = int(ctx.started_at)
    data = [
        {"id": "livemodels", "object": "model", "created": created, "owned_by": "livemodels"},
        {
            "id": ctx.config.model.model_path,
            "object": "model",
            "created": created,
            "owned_by": "livemodels",
        },
    ]
    for variant in (ctx.lora_registry.variants or {}).values():
        data.append(
            {
                "id": f"lora:{variant.name}",
                "object": "model",
                "created": created,
                "owned_by": "livemodels",
            }
        )
    return {"object": "list", "data": data}


def uptime(ctx: ServerContext) -> float:
    return time.time() - ctx.started_at
