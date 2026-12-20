"""
Online variant experiments.

Two strategies share one interface (:class:`Experiment`):

* ``bandit`` (:class:`VariantExperiment`): Thompson sampling over Beta-Bernoulli
  arms; routing adapts toward better-rated variants.
* ``split`` (:class:`~livemodels.experiments.split.HashSplitExperiment`): stable
  hash-based cohorts; routing is fixed and outcomes are only recorded.

State is stored under ``{namespace}_experiment:{experiment_id}`` and every
write goes through the store's atomic ``update_state`` so concurrent feedback
can't lose updates. Rewards are idempotent per ``event_id`` (normally the
assistant message id): re-sending the same feedback is a no-op and changing it
(good -> bad) replaces the earlier observation instead of adding another.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from livemodels.experiments.bandit import BetaArm, ThompsonSamplingBandit

BANDIT_ALGORITHM = "thompson_beta_bernoulli"
MAX_TRACKED_EVENTS = 10_000


class StateStore(Protocol):
    async def get_state(self, key: str) -> dict[str, Any] | None: ...

    async def set_state(self, key: str, value: dict[str, Any]) -> None: ...


@runtime_checkable
class AtomicStateStore(StateStore, Protocol):
    async def update_state(
        self, key: str, fn: Callable[[dict[str, Any] | None], dict[str, Any] | None]
    ) -> dict[str, Any] | None: ...


async def atomic_update(
    store: StateStore, key: str, fn: Callable[[dict[str, Any] | None], dict[str, Any] | None]
) -> dict[str, Any] | None:
    """Use the store's atomic update when available (plain get/set otherwise)."""
    if isinstance(store, AtomicStateStore):
        return await store.update_state(key, fn)
    new = fn(await store.get_state(key))
    if new is not None:
        await store.set_state(key, new)
    return new


def state_key(namespace: str, experiment_id: str) -> str:
    ns = (namespace or "").strip().lower() or "experiment"
    return f"{ns}_experiment:{experiment_id}"


class StrategyMismatchError(ValueError):
    """An experiment id is already in use with a different strategy."""


def clamp_reward(reward: float) -> float:
    return max(0.0, min(1.0, float(reward)))


def _record_event(
    state: dict[str, Any], variant: str, reward: float, event_id: str | None
) -> tuple[float, float] | None:
    """
    Track per-event rewards for idempotency.

    Returns ``(delta_reward, delta_count)`` to apply, or None if nothing changes.
    """
    if event_id is None:
        return reward, 1.0
    events: dict[str, list[Any]] = state.setdefault("events", {})
    previous = events.get(event_id)
    events[event_id] = [variant, reward]
    if len(events) > MAX_TRACKED_EVENTS:
        for stale in list(events)[: len(events) - MAX_TRACKED_EVENTS]:
            events.pop(stale, None)
    if previous is None:
        return reward, 1.0
    prev_variant, prev_reward = previous[0], float(previous[1])
    if prev_variant != variant:
        # Shouldn't happen (an event belongs to one variant); treat as new.
        return reward, 1.0
    if prev_reward == reward:
        return None
    return reward - prev_reward, 0.0


@dataclass
class VariantExperiment:
    """Thompson-sampling experiment over named variants (strategy ``bandit``)."""

    namespace: str
    experiment_id: str
    variants: list[str]
    store: StateStore
    rng: random.Random = field(default_factory=random.Random)

    strategy = "bandit"

    @property
    def state_key(self) -> str:
        return state_key(self.namespace, self.experiment_id)

    def _bandit_from(self, saved: dict[str, Any] | None) -> ThompsonSamplingBandit:
        if isinstance(saved, dict) and saved.get("algorithm") not in (None, BANDIT_ALGORITHM):
            raise StrategyMismatchError(
                f"experiment {self.experiment_id!r} already exists with strategy "
                f"{saved.get('algorithm')!r}; use a new experiment id to change strategy"
            )
        arms = saved.get("arms") if isinstance(saved, dict) else None
        if isinstance(arms, dict):
            bandit = ThompsonSamplingBandit.from_dict(arms, rng=self.rng)
        else:
            bandit = ThompsonSamplingBandit(
                arms={name: BetaArm() for name in self.variants}, rng=self.rng
            )
        for name in self.variants:
            bandit.arms.setdefault(name, BetaArm())
        return bandit

    async def ensure_loaded(self) -> None:
        """Validate stored state (no write)."""
        self._bandit_from(await self.store.get_state(self.state_key))

    async def select_variant(self, unit_key: str | None = None) -> str:
        bandit = self._bandit_from(await self.store.get_state(self.state_key))
        scores = {name: bandit.arms[name].sample(self.rng) for name in self.variants}
        return max(scores, key=lambda name: scores[name])

    async def update(self, variant: str, reward: float, event_id: str | None = None) -> bool:
        """Record a reward in [0, 1]. Returns False if it was a duplicate."""
        reward = clamp_reward(reward)
        changed = {"value": True}

        def _apply(saved: dict[str, Any] | None) -> dict[str, Any] | None:
            bandit = self._bandit_from(saved)
            state = dict(saved or {})
            delta = _record_event(state, variant, reward, event_id)
            if delta is None:
                changed["value"] = False
                return saved if saved is not None else self._state(bandit, state)
            d_reward, d_count = delta
            arm = bandit.arms.setdefault(variant, BetaArm())
            arm.alpha += d_reward
            arm.beta += d_count - d_reward
            return self._state(bandit, state)

        await atomic_update(self.store, self.state_key, _apply)
        return changed["value"]

    def _state(self, bandit: ThompsonSamplingBandit, state: dict[str, Any]) -> dict[str, Any]:
        return {
            **state,
            "algorithm": BANDIT_ALGORITHM,
            "strategy": "bandit",
            "arms": bandit.to_dict(),
            "variants": sorted(set(self.variants) | set(state.get("variants") or [])),
        }

    async def snapshot(self) -> dict[str, Any]:
        saved = await self.store.get_state(self.state_key)
        bandit = self._bandit_from(saved)
        return {
            "algorithm": BANDIT_ALGORITHM,
            "arms": bandit.to_dict(),
            "variants": list(self.variants),
        }


class Experiment(Protocol):
    """Common interface for bandit and split experiments."""

    namespace: str
    experiment_id: str
    variants: list[str]
    strategy: str

    async def select_variant(self, unit_key: str | None = None) -> str: ...

    async def update(self, variant: str, reward: float, event_id: str | None = None) -> bool: ...

    async def snapshot(self) -> dict[str, Any]: ...


def build_experiment(
    *,
    namespace: str,
    experiment_id: str,
    variants: list[str],
    strategy: str,
    store: StateStore,
    rng: random.Random | None = None,
) -> Experiment:
    """Construct an experiment for ``strategy`` ("bandit" or "split")."""
    from livemodels.experiments.split import HashSplitExperiment

    cleaned = [str(v).strip() for v in variants if str(v).strip()]
    if len(cleaned) < 2:
        raise ValueError("experiments need at least two variants")
    strategy = (strategy or "bandit").strip().lower()
    if strategy == "split":
        return HashSplitExperiment(
            namespace=namespace, experiment_id=experiment_id, variants=cleaned, store=store
        )
    if strategy == "bandit":
        return VariantExperiment(
            namespace=namespace,
            experiment_id=experiment_id,
            variants=cleaned,
            store=store,
            rng=rng or random.Random(),
        )
    raise ValueError(f"unknown experiment strategy {strategy!r} (use bandit or split)")
