from __future__ import annotations

from typing import Any

import pytest

from livemodels.experiments.split import HashSplitExperiment


class _MemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}

    async def get_state(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    async def set_state(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = dict(value or {})


@pytest.mark.asyncio
async def test_hash_split_is_deterministic_and_order_insensitive() -> None:
    store = _MemoryStore()
    exp1 = HashSplitExperiment(
        namespace="personality",
        experiment_id="exp1",
        variants=["thorough", "concise"],
        store=store,
    )
    await exp1.ensure_loaded()

    chosen_a = exp1.select_variant_for_key("user-123")
    chosen_b = exp1.select_variant_for_key("user-123")
    assert chosen_a == chosen_b

    exp2 = HashSplitExperiment(
        namespace="personality",
        experiment_id="exp1",
        variants=["concise", "thorough"],
        store=store,
    )
    chosen_c = exp2.select_variant_for_key("user-123")
    assert chosen_c == chosen_a

    snap = await exp1.snapshot()
    assert snap["algorithm"] == "fixed_hash_split_v1"
    assert snap["variants"] == ["concise", "thorough"]


@pytest.mark.asyncio
async def test_hash_split_update_tracks_outcomes() -> None:
    store = _MemoryStore()
    exp = HashSplitExperiment(
        namespace="lora",
        experiment_id="support-style",
        variants=["baseline", "support"],
        store=store,
    )
    await exp.ensure_loaded()

    chosen = exp.select_variant_for_key("user-123")
    await exp.update(chosen, 1.0)
    await exp.update(chosen, 0.0)

    snap = await exp.snapshot()
    observations = snap["observations"]
    assert observations[chosen]["count"] == 2
    assert float(observations[chosen]["reward_sum"]) == 1.0
