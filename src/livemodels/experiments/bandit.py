"""
Bandit primitives for simple online experiments.

These primitives are deliberately small and dependency-free. They are intended
to power low-friction A/B (or multi-variant) experiments over platform control
surfaces like:
- personalities (system prompts + generation overrides)
- LoRA adapters (behavior in weights)
- routing policies (future)
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class BetaArm:
    """Beta-Bernoulli arm state (supports fractional updates)."""

    alpha: float = 1.0
    beta: float = 1.0

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)

    def update(self, reward: float) -> None:
        # Allow fractional rewards; clamp to [0, 1] defensively.
        reward = max(0.0, min(1.0, float(reward)))
        self.alpha += reward
        self.beta += 1.0 - reward

    def to_dict(self) -> dict[str, float]:
        return {"alpha": float(self.alpha), "beta": float(self.beta)}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> BetaArm:
        return cls(alpha=float(data.get("alpha", 1.0)), beta=float(data.get("beta", 1.0)))


class ThompsonSamplingBandit:
    """
    Thompson sampling for Beta-Bernoulli rewards.

    Use this when your feedback signal is binary-ish (good/bad). It provides a
    strong default for online A/B or multi-variant testing without tuning.
    """

    def __init__(self, arms: dict[str, BetaArm], rng: random.Random | None = None):
        if not arms:
            raise ValueError("Bandit requires at least one arm")
        self.arms = arms
        self.rng = rng or random.Random()

    def select(self) -> str:
        best_name = None
        best_score = -1.0
        for name, arm in self.arms.items():
            score = arm.sample(self.rng)
            if score > best_score:
                best_score = score
                best_name = name
        assert best_name is not None
        return best_name

    def update(self, arm_name: str, reward: float) -> None:
        if arm_name not in self.arms:
            raise KeyError(f"Unknown arm: {arm_name}")
        self.arms[arm_name].update(reward)

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {name: arm.to_dict() for name, arm in self.arms.items()}

    @classmethod
    def from_dict(
        cls,
        data: dict[str, dict[str, float]],
        rng: random.Random | None = None,
    ) -> ThompsonSamplingBandit:
        arms = {name: BetaArm.from_dict(state) for name, state in (data or {}).items()}
        return cls(arms=arms, rng=rng)
