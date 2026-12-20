"""
LoRA hot-swapping.

:class:`LoRAManager` validates an adapter directory, makes it the engine's
default adapter, and (when given an :class:`AdapterRegistry`) persists the
promotion so it survives restarts and can be rolled back.

The engine's own lock makes the swap atomic with respect to in-flight
generations: a request either completes on the old adapter or starts on the new
one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio

from livemodels.inference.engine import InferenceEngine

if TYPE_CHECKING:
    from livemodels.training.adapters import AdapterRegistry


@dataclass
class LoRAVersion:
    """An adapter that has been made the engine's default."""

    path: Path
    version_id: str
    loaded_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_adapter_dir(path: Path) -> None:
    """Raise if ``path`` is not a loadable PEFT adapter directory."""
    if not path.exists():
        raise FileNotFoundError(f"LoRA path not found: {path}")
    config_file = path / "adapter_config.json"
    if not config_file.exists():
        raise RuntimeError(f"LoRA validation failed: missing adapter_config.json in {path}")
    if not any(
        (path / name).exists() for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise RuntimeError(f"LoRA validation failed: missing adapter weights in {path}")
    try:
        json.loads(config_file.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"LoRA validation failed: invalid adapter_config.json in {path}"
        ) from exc


def adapter_base_model(path: Path) -> str | None:
    """The base model an adapter was trained on (from adapter_config.json)."""
    try:
        data = json.loads((path / "adapter_config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    value = data.get("base_model_name_or_path")
    return str(value) if value else None


class LoRAManager:
    """Swap the engine's default adapter, optionally persisting promotions."""

    def __init__(
        self,
        engine: InferenceEngine,
        registry: AdapterRegistry | None = None,
        max_history: int = 10,
    ):
        self.engine = engine
        self.registry = registry
        self.max_history = max_history
        self.current: LoRAVersion | None = None
        self.history: list[LoRAVersion] = []
        # False when the serving process is pinned to an explicit adapter (--lora):
        # promotions are then recorded in the registry but not loaded into the engine.
        self.apply_to_engine = True

    async def sync_from_registry(self) -> None:
        """Adopt the registry's active adapter (it may have changed via CLI/API/rollback)."""
        if self.registry is None:
            return
        active = await self.registry.get_active()
        if active is None or not await anyio.Path(active.path).exists():
            self.current = None
            return
        current = str(await anyio.Path(self.current.path).resolve()) if self.current else None
        if current != active.path:
            self.current = LoRAVersion(Path(active.path), active.version_id, datetime.now())

    async def swap(
        self,
        lora_path: Path,
        version_id: str,
        metadata: dict[str, Any] | None = None,
        validate: bool = True,
        source: str = "manual",
    ) -> None:
        """Make ``lora_path`` the default adapter. On failure the old adapter stays active."""
        lora_path = Path(lora_path)
        if validate:
            validate_adapter_dir(lora_path)
        if self.apply_to_engine:
            await self.engine.load_lora(str(lora_path))
        if self.registry is not None:
            await self.registry.promote(
                lora_path,
                version_id=version_id,
                source=source,
                evaluation=dict((metadata or {}).get("evaluation") or {}),
            )
        if self.current:
            self.history.append(self.current)
            self.history = self.history[-self.max_history :]
        self.current = LoRAVersion(
            path=lora_path,
            version_id=version_id,
            loaded_at=datetime.now(),
            metadata=metadata or {},
        )

    async def rollback(self, steps: int = 1) -> LoRAVersion | None:
        """
        Restore an earlier adapter (persisted history if a registry is set).
        Returns the new current version, or None for the base model.
        """
        for _ in range(max(1, steps) - 1):
            await self._rollback_once()
        return await self._rollback_once()

    async def _rollback_once(self) -> LoRAVersion | None:
        if self.registry is not None:
            record = await self.registry.rollback()
            if record is None:
                await self.engine.unload_lora()
                self.current = None
                return None
            await self.engine.load_lora(record.path)
            self.current = LoRAVersion(Path(record.path), record.version_id, datetime.now())
            return self.current
        if not self.history:
            return self.current
        target = self.history.pop()
        await self.engine.load_lora(str(target.path))
        self.current = target
        return target

    async def unload(self) -> None:
        """Serve the base model."""
        await self.engine.unload_lora()
        if self.registry is not None:
            await self.registry.clear()
        if self.current:
            self.history.append(self.current)
        self.current = None

    def get_current_version(self) -> LoRAVersion | None:
        return self.current

    def get_version_history(self) -> list[LoRAVersion]:
        """Previous versions, most recent first."""
        return list(reversed(self.history))
