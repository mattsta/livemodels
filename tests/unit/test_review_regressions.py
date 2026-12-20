"""Regression tests for issues found in independent review."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from livemodels.config import Config
from livemodels.inference.lora_manager import LoRAManager
from livemodels.storage.training_state import TrainingStateRepository
from livemodels.training.adapters import AdapterRegistry
from livemodels.training.formatter import TrainingExample
from livemodels.training.queue import SQLiteTrainingQueue
from livemodels.training.rendering import tokenize_for_loss


class _Tok:
    eos_token = "|"

    def __call__(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def test_eval_truncation_keeps_completion_tokens() -> None:
    ids, mask = tokenize_for_loss({"prompt": "P" * 50, "completion": "abc"}, _Tok(), max_length=10)
    assert len(ids) == 10
    assert "".join(chr(i) for i, m in zip(ids, mask, strict=True) if m) == "abc|"


@pytest.mark.asyncio
async def test_unselected_release_refunds_attempt(tmp_path: Path) -> None:
    queue = SQLiteTrainingQueue(f"sqlite+aiosqlite:///{tmp_path / 'q.db'}")
    await queue.initialize()
    await queue.enqueue(
        TrainingExample(prompt="p", completion="c", conversation_id="x", message_id="1")
    )
    for _ in range(5):
        (item,) = await queue.reserve_batch(10, lease_seconds=60)
        assert item.attempts == 1
        await queue.release([item.id], refund_attempt=True)
    await queue.close()


@pytest.mark.asyncio
async def test_release_does_not_resurrect_discarded(tmp_path: Path) -> None:
    queue = SQLiteTrainingQueue(f"sqlite+aiosqlite:///{tmp_path / 'q.db'}")
    await queue.initialize()
    await queue.enqueue(
        TrainingExample(prompt="p", completion="c", conversation_id="x", message_id="1")
    )
    (item,) = await queue.reserve_batch(10, lease_seconds=60)
    await queue.discard([item.id])
    assert await queue.release([item.id]) == 0
    assert (await queue.get_stats())["pending_size"] == 0
    await queue.close()


class _Engine:
    current_lora = None

    async def load_lora(self, path: str) -> None:
        raise AssertionError("pinned engine must not be reloaded")


@pytest.mark.asyncio
async def test_manager_follows_registry_and_respects_pinning(tmp_path: Path) -> None:
    store = TrainingStateRepository(f"sqlite+aiosqlite:///{tmp_path / 's.db'}")
    await store.initialize()
    registry = AdapterRegistry(store)
    manager = LoRAManager(_Engine(), registry=registry)  # type: ignore[arg-type]
    manager.apply_to_engine = False
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        await manager.swap(tmp_path / name, version_id=name, validate=False)
    await registry.rollback()  # operator rolls back outside the manager
    await manager.sync_from_registry()
    assert manager.current is not None and manager.current.version_id == "a"
    await store.close()


def test_random_keys_do_not_get_fresh_rate_limit_buckets(tmp_path: Path) -> None:
    from livemodels.server.app import create_app
    from tests.unit.server.test_ops_and_security import Engine

    config = Config(
        storage={"data_dir": str(tmp_path)},
        api={
            "adapter_watch_seconds": 0,
            "rate_limit_enabled": True,
            "rate_limit_requests_per_minute": 2,
        },
    )
    with TestClient(create_app(config, engine=Engine())) as client:
        codes = [
            client.get(
                "/v1/status", headers={"Authorization": f"Bearer random-{i}-{time.time()}"}
            ).status_code
            for i in range(4)
        ]
    assert codes.count(429) == 2
