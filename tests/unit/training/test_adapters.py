"""Persistent adapter promotion registry."""

from pathlib import Path

import pytest

from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training.adapters import AdapterRegistry, resolve_startup_adapter


@pytest.mark.asyncio
async def test_promote_rollback_clear(tmp_path: Path) -> None:
    store = TrainingStateRepository(f"sqlite+aiosqlite:///{tmp_path / 's.db'}")
    await store.initialize()
    reg = AdapterRegistry(store)
    for name in ("a1", "a2", "a3"):
        (tmp_path / name).mkdir()
        await reg.promote(tmp_path / name)
    active = await reg.get_active()
    assert active is not None and active.version_id == "a3"
    assert [h.version_id for h in await reg.history()] == ["a2", "a1"]
    assert (await reg.rollback()).version_id == "a2"  # type: ignore[union-attr]
    assert (await reg.rollback()).version_id == "a1"  # type: ignore[union-attr]
    assert await reg.rollback() is None  # back to base
    await reg.promote(tmp_path / "a3")
    await reg.clear()
    assert await reg.get_active() is None
    await store.close()


@pytest.mark.asyncio
async def test_startup_precedence(tmp_path: Path) -> None:
    store = TrainingStateRepository(f"sqlite+aiosqlite:///{tmp_path / 's.db'}")
    await store.initialize()
    reg = AdapterRegistry(store)
    (tmp_path / "promoted").mkdir()
    assert await resolve_startup_adapter(reg, configured="cfg") == ("cfg", "config")
    await reg.promote(tmp_path / "promoted")
    path, reason = await resolve_startup_adapter(reg, configured="cfg")
    assert path == str((tmp_path / "promoted").resolve()) and reason.startswith("promoted")
    assert await resolve_startup_adapter(reg, explicit="x", configured="cfg") == ("x", "explicit")
    (tmp_path / "promoted").rmdir()  # promoted adapter deleted -> fall back to config
    assert await resolve_startup_adapter(reg, configured="cfg") == ("cfg", "config")
    await store.close()
