"""
Tests for personality primitives (registry + bandit + experiment controller).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from livemodels.personality.bandit import BetaArm, ThompsonSamplingBandit
from livemodels.personality.experiment import PersonalityExperiment
from livemodels.personality.registry import PersonalityRegistry


def test_registry_builtins_contains_expected_names() -> None:
    registry = PersonalityRegistry.builtins()
    names = set(registry.list_names())
    assert {"default", "concise", "thorough", "socratic"}.issubset(names)


def test_registry_from_yaml_supports_list_format(tmp_path: Path) -> None:
    path = tmp_path / "personalities.yaml"
    path.write_text(
        """
- name: custom
  description: Custom persona
  system_prompt: "Be extremely concise."
  generation:
    temperature: 0.1
""".strip()
        + "\n",
        encoding="utf-8",
    )

    registry = PersonalityRegistry.from_yaml(path)
    personality = registry.get("custom")
    assert personality.name == "custom"
    assert "concise" in personality.system_prompt.lower()
    assert personality.generation.temperature == 0.1


def test_thompson_sampling_bandit_select_uses_samples() -> None:
    class FakeRng:
        def __init__(self, values: list[float]) -> None:
            self._values = list(values)
            self._idx = 0

        def betavariate(self, a: float, b: float) -> float:
            value = self._values[self._idx]
            self._idx += 1
            return value

    arms = {"a": BetaArm(), "b": BetaArm()}
    bandit = ThompsonSamplingBandit(arms=arms, rng=FakeRng([0.1, 0.9]))  # b wins
    assert bandit.select() == "b"


def test_beta_arm_updates_are_clamped() -> None:
    arm = BetaArm()
    arm.update(2.0)  # clamp to 1.0
    assert arm.alpha == 2.0
    assert arm.beta == 1.0

    arm.update(-1.0)  # clamp to 0.0
    assert arm.alpha == 2.0
    assert arm.beta == 2.0


@dataclass
class _MemoryStore:
    data: dict[str, dict]

    async def get_state(self, key: str) -> dict | None:
        return self.data.get(key)

    async def set_state(self, key: str, value: dict) -> None:
        self.data[key] = value


@pytest.mark.asyncio
async def test_personality_experiment_persists_state_and_updates() -> None:
    class FakeRng:
        def __init__(self, values: list[float]) -> None:
            self._values = list(values)
            self._idx = 0

        def betavariate(self, a: float, b: float) -> float:
            value = self._values[self._idx]
            self._idx += 1
            return value

    store = _MemoryStore(data={})
    experiment = PersonalityExperiment(
        experiment_id="exp1",
        variants=["v1", "v2"],
        store=store,
        rng=FakeRng([0.2, 0.8]),  # pick v2
    )

    chosen = await experiment.select_variant()
    assert chosen == "v2"
    assert store.data == {}  # selection never writes

    await experiment.update("v2", reward=1.0)
    assert "personality_experiment:exp1" in store.data
    snapshot = await experiment.snapshot()
    assert snapshot["algorithm"] == "thompson_beta_bernoulli"
    assert "v2" in snapshot["arms"]
