"""Tests for LoRAManager swap/rollback correctness."""

from pathlib import Path

import pytest

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.inference.lora_manager import LoRAManager


class FakeEngine(InferenceEngine):
    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on
        self._current_lora: str | None = None

    async def generate(self, messages, config: GenerationConfig | None = None) -> GenerationResult:
        raise RuntimeError("not used in tests")

    async def generate_stream(self, messages, config: GenerationConfig | None = None):
        raise RuntimeError("not used in tests")

    async def load_lora(self, lora_path: str) -> None:
        if self.fail_on and lora_path == self.fail_on:
            raise RuntimeError("load failed")
        self._current_lora = lora_path

    async def unload_lora(self) -> None:
        self._current_lora = None

    @property
    def current_lora(self) -> str | None:
        return self._current_lora

    async def close(self) -> None:
        return None


def test_swap_and_rollback(tmp_path: Path) -> None:
    engine = FakeEngine()
    manager = LoRAManager(engine)

    lora1 = tmp_path / "lora1"
    lora2 = tmp_path / "lora2"
    lora1.mkdir()
    lora2.mkdir()

    import asyncio

    asyncio.run(manager.swap(lora1, version_id="v1", validate=False))
    asyncio.run(manager.swap(lora2, version_id="v2", validate=False))

    assert manager.current is not None
    assert manager.current.version_id == "v2"
    assert [v.version_id for v in manager.history] == ["v1"]

    asyncio.run(manager.rollback(steps=1))

    assert manager.current is not None
    assert manager.current.version_id == "v1"
    # Rolled-back versions are not re-added, so repeated rollbacks walk further back.
    assert [v.version_id for v in manager.history] == []


def test_repeated_rollback_walks_back(tmp_path: Path) -> None:
    import asyncio

    manager = LoRAManager(FakeEngine())
    for name in ("v1", "v2", "v3"):
        (tmp_path / name).mkdir()
        asyncio.run(manager.swap(tmp_path / name, version_id=name, validate=False))
    asyncio.run(manager.rollback())
    asyncio.run(manager.rollback())
    assert manager.current is not None and manager.current.version_id == "v1"


def test_swap_failure_keeps_current(tmp_path: Path) -> None:
    engine = FakeEngine(fail_on=str(tmp_path / "bad"))
    manager = LoRAManager(engine)

    good = tmp_path / "good"
    bad = tmp_path / "bad"
    good.mkdir()
    bad.mkdir()

    import asyncio

    asyncio.run(manager.swap(good, version_id="v1", validate=False))
    current = manager.current

    with pytest.raises(RuntimeError):
        asyncio.run(manager.swap(bad, version_id="v2", validate=False))

    assert manager.current == current
