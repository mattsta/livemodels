"""
Persistent record of which LoRA adapter is "promoted" (served by default).

The active adapter and a bounded promotion history live in the
``training_state`` table under ``active_adapter`` so that:

* the API server / chat CLI load the promoted adapter on restart,
* the background worker continues training from it,
* operators can roll back (``livemodels adapters rollback``) after a bad promotion.

Startup precedence for the default adapter:
explicit ``--lora`` flag > promoted adapter > ``model.lora_path`` in config.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio

from livemodels.inference.engine import InferenceEngine
from livemodels.storage.training_state import ACTIVE_ADAPTER_KEY, TrainingStateRepository

log = logging.getLogger(__name__)

MAX_HISTORY = 20


@dataclass
class AdapterRecord:
    path: str
    version_id: str
    promoted_at: str
    source: str = "manual"
    evaluation: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdapterRecord:
        return cls(
            path=str(data["path"]),
            version_id=str(data.get("version_id", Path(str(data["path"])).name)),
            promoted_at=str(data.get("promoted_at", "")),
            source=str(data.get("source", "manual")),
            evaluation=dict(data.get("evaluation") or {}),
        )


class AdapterRegistry:
    """Promotion state for LoRA adapters, persisted in ``training_state``."""

    def __init__(self, state_repo: TrainingStateRepository) -> None:
        self.state_repo = state_repo

    async def _state(self) -> dict[str, Any]:
        return await self.state_repo.get_state(ACTIVE_ADAPTER_KEY) or {
            "active": None,
            "history": [],
        }

    async def get_active(self) -> AdapterRecord | None:
        active = (await self._state()).get("active")
        return AdapterRecord.from_dict(active) if active else None

    async def history(self) -> list[AdapterRecord]:
        """Previously active adapters, most recent first."""
        items = (await self._state()).get("history") or []
        return [AdapterRecord.from_dict(i) for i in reversed(items) if i]

    async def promote(
        self,
        path: str | Path,
        *,
        version_id: str | None = None,
        source: str = "manual",
        evaluation: dict[str, Any] | None = None,
    ) -> AdapterRecord:
        """Make ``path`` the active adapter; the previous one moves to history."""
        resolved = str(await (await anyio.Path(path).expanduser()).resolve())
        record = AdapterRecord(
            path=resolved,
            version_id=version_id or Path(resolved).name,
            promoted_at=datetime.now().isoformat(timespec="seconds"),
            source=source,
            evaluation=evaluation or {},
        )

        def _apply(state: dict[str, Any] | None) -> dict[str, Any]:
            state = state or {"active": None, "history": []}
            history = list(state.get("history") or [])
            if state.get("active"):
                history.append(state["active"])
            return {"active": asdict(record), "history": history[-MAX_HISTORY:]}

        await self.state_repo.update_state(ACTIVE_ADAPTER_KEY, _apply)
        log.info("promoted adapter %s (%s)", record.version_id, record.path)
        return record

    async def rollback(self) -> AdapterRecord | None:
        """
        Restore the previously active adapter. Returns the new active record
        (None means "base model"). The rolled-back adapter is *not* re-added to
        history, so repeated rollbacks walk further back.
        """
        result: dict[str, Any] = {}

        def _apply(state: dict[str, Any] | None) -> dict[str, Any]:
            state = state or {"active": None, "history": []}
            history = list(state.get("history") or [])
            previous = history.pop() if history else None
            result["active"] = previous
            return {"active": previous, "history": history}

        await self.state_repo.update_state(ACTIVE_ADAPTER_KEY, _apply)
        active = result.get("active")
        return AdapterRecord.from_dict(active) if active else None

    async def clear(self) -> None:
        """Serve the base model (current adapter moves to history)."""

        def _apply(state: dict[str, Any] | None) -> dict[str, Any]:
            state = state or {"active": None, "history": []}
            history = list(state.get("history") or [])
            if state.get("active"):
                history.append(state["active"])
            return {"active": None, "history": history[-MAX_HISTORY:]}

        await self.state_repo.update_state(ACTIVE_ADAPTER_KEY, _apply)


async def resolve_startup_adapter(
    registry: AdapterRegistry | None,
    *,
    explicit: str | None = None,
    configured: str | None = None,
) -> tuple[str | None, str]:
    """Pick the default adapter at startup. Returns (path or None, reason)."""
    if explicit:
        return explicit, "explicit"
    if registry is not None:
        active = await registry.get_active()
        if active is not None:
            if await anyio.Path(active.path).exists():
                return active.path, f"promoted:{active.version_id}"
            log.warning("promoted adapter %s no longer exists; ignoring", active.path)
    if configured:
        return configured, "config"
    return None, "base"


async def apply_startup_adapter(
    engine: InferenceEngine,
    registry: AdapterRegistry | None,
    *,
    explicit: str | None = None,
    configured: str | None = None,
) -> str:
    """Load the startup adapter into ``engine``; returns a human-readable reason."""
    path, reason = await resolve_startup_adapter(registry, explicit=explicit, configured=configured)
    if path:
        await engine.load_lora(path)
        log.info("default adapter: %s (%s)", path, reason)
    return reason
