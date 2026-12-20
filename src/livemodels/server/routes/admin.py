"""Status, worker control, adapter promotion, personas and LoRA variants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, Depends, HTTPException

from livemodels import __version__
from livemodels.server.context import ServerContext, get_ctx
from livemodels.server.schemas import PromoteRequest, SystemStatus, WorkerTriggerRequest

router = APIRouter()


@router.get("/v1/status", response_model=SystemStatus, tags=["ops"])
async def get_status(ctx: ServerContext = Depends(get_ctx)) -> SystemStatus:
    queue_size = await ctx.queue.size()
    return SystemStatus(
        version=__version__,
        status="operational" if not ctx.startup_error else "degraded",
        conversations_total=await ctx.storage.count(),
        queue_size=queue_size,
        current_lora=ctx.engine.current_lora,
        engine=ctx.engine.describe(),
    )


@router.get("/v1/worker/status", tags=["ops"])
async def worker_status(ctx: ServerContext = Depends(get_ctx)) -> dict[str, Any]:
    stats = await ctx.queue.get_stats()
    repo = ctx.state_store
    last = await repo.get_last_training()
    trigger = await repo.get_manual_trigger()
    worker = ctx.training_stack.worker.get_status() if ctx.training_stack else None
    return {
        "worker_available": worker is not None,
        "worker_running": bool(worker and worker.get("running")),
        "worker_state": worker.get("state") if worker else None,
        "last_cycle": worker.get("last_cycle") if worker else None,
        "scheduler_status": worker.get("scheduler_status") if worker else None,
        "queue": {
            "pending_size": stats.get("pending_size", 0),
            "reserved_size": stats.get("reserved_size", 0),
            "discarded_size": stats.get("discarded_size", 0),
            "priority": stats.get("priority", {}),
        },
        "last_training": last.isoformat() if last else None,
        "manual_trigger_pending": trigger is not None,
        "manual_trigger_force": bool(trigger.get("force")) if trigger else None,
        "manual_trigger_requested_at": str(trigger.get("requested_at")) if trigger else None,
    }


@router.post("/v1/worker/trigger", tags=["admin"])
async def trigger_worker(
    body: WorkerTriggerRequest, ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    """Ask the worker (in-process or standalone) to train on its next poll."""
    repo = ctx.state_store
    existing = await repo.get_manual_trigger()
    await repo.set_manual_trigger(force=body.force, source="api.v1.worker.trigger")
    return {
        "status": "ok",
        "force": body.force,
        "replaced_existing": existing is not None,
        "min_examples_for_non_force": ctx.config.training.min_examples_for_training,
    }


@router.get("/v1/admin/adapters", tags=["admin"])
async def adapters_current(ctx: ServerContext = Depends(get_ctx)) -> dict[str, Any]:
    active = await ctx.adapters.get_active()
    history = await ctx.adapters.history()
    return {
        "active": active.__dict__ if active else None,
        "engine_default": ctx.engine.current_lora,
        "pinned": ctx.pinned_lora,
        "history": [h.__dict__ for h in history],
    }


@router.post("/v1/admin/adapters/promote", tags=["admin"])
async def adapters_promote(
    body: PromoteRequest, ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    from livemodels.evaluation import REPORT_FILENAME
    from livemodels.inference.lora_manager import validate_adapter_dir

    path = Path(await anyio.Path(body.path).expanduser())
    try:
        validate_adapter_dir(path)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    report = path / REPORT_FILENAME
    passed: bool | None = None
    if report.exists():
        passed = bool(json.loads(report.read_text()).get("passed"))
    if passed is False and not body.force:
        raise HTTPException(status_code=409, detail="Adapter failed evaluation; pass force=true")
    await ctx.engine.load_lora(str(path))
    record = await ctx.adapters.promote(path, source="api", evaluation={"passed": passed})
    return {"status": "ok", "active": record.__dict__}


@router.post("/v1/admin/adapters/rollback", tags=["admin"])
async def adapters_rollback(ctx: ServerContext = Depends(get_ctx)) -> dict[str, Any]:
    record = await ctx.adapters.rollback()
    if record is None:
        await ctx.engine.unload_lora()
    else:
        await ctx.engine.load_lora(record.path)
    return {"status": "ok", "active": record.__dict__ if record else None}


@router.get("/v1/personas", tags=["personas"])
async def list_personas(ctx: ServerContext = Depends(get_ctx)) -> dict[str, Any]:
    return {
        "personalities": [
            {
                "name": p.name,
                "description": p.description,
                "has_system_prompt": bool(p.system_prompt),
                "generation_overrides": {
                    "temperature": p.generation.temperature,
                    "top_p": p.generation.top_p,
                    "top_k": p.generation.top_k,
                    "max_tokens": p.generation.max_tokens,
                    "stop_sequences": list(p.generation.stop_sequences or []),
                },
            }
            for p in (ctx.persona_registry.personalities or {}).values()
        ]
    }


@router.get("/v1/loras", tags=["personas"])
async def list_loras(ctx: ServerContext = Depends(get_ctx)) -> dict[str, Any]:
    return {
        "loras": [
            {
                "name": v.name,
                "description": v.description,
                "path": str(v.path),
                "exists": v.path.exists(),
            }
            for v in (ctx.lora_registry.variants or {}).values()
        ]
    }


@router.delete("/v1/admin/conversations/{conversation_id}", tags=["admin"])
async def erase_conversation(
    conversation_id: str, ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    """Erase a conversation and all derived training data (queue, pairs, memory)."""
    from livemodels.storage.privacy import purge_conversations

    report = await purge_conversations(
        ctx.config.storage.db_url, [conversation_id], adapters_dir=ctx.config.storage.loras_dir
    )
    if report.missing:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "ok", **report.to_dict()}
