"""Experiment observability (persona / LoRA routing experiments, policy replay)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from livemodels.experiments.replay import (
    ReplayCandidatePolicy,
    ReplayEvaluationConfig,
    evaluate_policy_replay_from_conversations,
)
from livemodels.experiments.report import (
    build_experiment_report,
    build_experiment_report_entry,
    normalize_experiment_namespace,
)
from livemodels.server.context import ServerContext, get_ctx

router = APIRouter(tags=["experiments"])


def _namespace(namespace: str) -> str:
    try:
        return normalize_experiment_namespace(namespace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/v1/experiments/replay/policy")
async def policy_replay_report(
    since: str | None = None,
    limit: int = Query(2000, ge=1, le=100_000),
    min_confidence: float | None = None,
    candidate_name: str = "candidate",
    candidate_min_confidence: float | None = None,
    candidate_allow_action: list[str] = Query(default_factory=list),
    candidate_block_action: list[str] = Query(default_factory=list),
    ctx: ServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """
    [Experimental] Descriptive scorecard of logged policy decisions.

    The "candidate" is a filter over logged records, not a counterfactual
    (off-policy) estimate; treat deltas as descriptive only.
    """
    since_dt = None
    if since and since.strip():
        try:
            since_dt = datetime.fromisoformat(since.strip())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid 'since'; use YYYY-MM-DD") from None
    conversations = await ctx.storage.list_for_training(since=since_dt, limit=limit)
    candidate = None
    if candidate_min_confidence is not None or candidate_allow_action or candidate_block_action:
        candidate = ReplayCandidatePolicy(
            name=candidate_name,
            min_confidence=candidate_min_confidence,
            allowed_actions=tuple(candidate_allow_action),
            blocked_actions=tuple(candidate_block_action),
        )
    report = evaluate_policy_replay_from_conversations(
        conversations,
        config=ReplayEvaluationConfig(min_confidence=min_confidence),
        candidate=candidate,
    )
    report["interpretation"] = "descriptive_subset_scorecard (not an off-policy estimate)"
    return report


@router.get("/v1/experiments/{namespace}")
async def list_experiments(
    namespace: str, limit: int = Query(200, ge=1, le=10_000), ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    ns = _namespace(namespace)
    prefix = f"{ns}_experiment:"
    states = await ctx.state_store.list_states(prefix=prefix, limit=limit)
    return {
        "namespace": ns,
        "experiments": [
            {
                "experiment_id": key.removeprefix(prefix),
                "key": key,
                "updated_at": updated_at.isoformat(),
                "state": {k: v for k, v in value.items() if k != "events"},
            }
            for key, value, updated_at in states
        ],
    }


@router.get("/v1/experiments/{namespace}/report")
async def namespace_report(
    namespace: str,
    limit: int = Query(200, ge=1, le=10_000),
    include_state: bool = False,
    ctx: ServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    ns = _namespace(namespace)
    states = await ctx.state_store.list_states(prefix=f"{ns}_experiment:", limit=limit)
    return build_experiment_report(namespace=ns, states=states, include_state=include_state)


@router.get("/v1/experiments/{namespace}/{experiment_id}/report")
async def experiment_report(
    namespace: str,
    experiment_id: str,
    include_state: bool = False,
    ctx: ServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    ns = _namespace(namespace)
    record = await ctx.state_store.get_state_with_updated_at(f"{ns}_experiment:{experiment_id}")
    if record is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    state, updated_at = record
    return build_experiment_report_entry(
        namespace=ns,
        experiment_id=experiment_id,
        state=state,
        updated_at=updated_at,
        include_state=include_state,
    )


@router.get("/v1/experiments/{namespace}/{experiment_id}")
async def get_experiment(
    namespace: str, experiment_id: str, ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    ns = _namespace(namespace)
    key = f"{ns}_experiment:{experiment_id}"
    state = await ctx.state_store.get_state(key)
    if state is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    state.pop("events", None)
    return {"namespace": ns, "experiment_id": experiment_id, "key": key, "state": state}


@router.post("/v1/experiments/{namespace}/{experiment_id}/reset", tags=["admin"])
async def reset_experiment(
    namespace: str, experiment_id: str, ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    """Delete an experiment's state (admin)."""
    ns = _namespace(namespace)
    deleted = await ctx.state_store.delete_state(f"{ns}_experiment:{experiment_id}")
    return {"status": "ok", "namespace": ns, "experiment_id": experiment_id, "deleted": deleted}
