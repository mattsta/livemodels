"""
Tests for LoRA registry + experiment wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from livemodels.lora.experiment import LoRAExperiment
from livemodels.lora.registry import LoRARegistry


def test_lora_registry_from_yaml_resolves_relative_paths(tmp_path: Path) -> None:
    lora_dir = tmp_path / "loras" / "variant-a"
    lora_dir.mkdir(parents=True)

    yaml_path = tmp_path / "loras.yaml"
    yaml_path.write_text(
        """
- name: a
  path: ./loras/variant-a
  description: Variant A
""".strip()
        + "\n",
        encoding="utf-8",
    )

    registry = LoRARegistry.from_yaml(yaml_path)
    variant = registry.get("a")
    assert variant.name == "a"
    assert variant.path == lora_dir.resolve()
    assert "Variant A" in variant.description


@dataclass
class _MemoryStore:
    data: dict[str, dict]

    async def get_state(self, key: str) -> dict | None:
        return self.data.get(key)

    async def set_state(self, key: str, value: dict) -> None:
        self.data[key] = value


@pytest.mark.asyncio
async def test_lora_experiment_state_key_and_update() -> None:
    store = _MemoryStore(data={})
    experiment = LoRAExperiment(
        experiment_id="exp1",
        variants=["a", "b"],
        store=store,
    )

    chosen = await experiment.select_variant()
    assert chosen in {"a", "b"}
    assert store.data == {}  # selection never writes (avoids clobbering concurrent updates)

    await experiment.update(chosen, reward=1.0)
    assert "lora_experiment:exp1" in store.data
    snapshot = await experiment.snapshot()
    assert snapshot["algorithm"] == "thompson_beta_bernoulli"
    assert chosen in snapshot["arms"]
