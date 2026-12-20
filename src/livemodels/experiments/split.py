"""
Deterministic split experiments (strategy ``split``).

Bandits adapt routing toward winners; splits hold routing fixed (stable cohorts
by hashing a unit key such as a user id) and only record outcomes, which gives
clean comparisons where selection itself doesn't bias the measurement.

Assignment hashes over the *sorted* variant list, so adding or removing a
variant reshuffles cohorts; start a new experiment id when changing variants.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from livemodels.experiments.variant import (
    StateStore,
    StrategyMismatchError,
    _record_event,
    atomic_update,
    clamp_reward,
    state_key,
)

_ALGORITHM = "fixed_hash_split_v1"


def _stable_bucket(value: str, *, buckets: int) -> int:
    if buckets <= 0:
        raise ValueError("buckets must be > 0")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % buckets


def _clamp_reward(reward: float) -> float:  # kept for backwards compatibility
    return clamp_reward(reward)


@dataclass
class HashSplitExperiment:
    """Deterministic assignment over named variants + outcome tracking."""

    namespace: str
    experiment_id: str
    variants: list[str]
    store: StateStore
    salt: str | None = None

    strategy = "split"

    @property
    def state_key(self) -> str:
        return state_key(self.namespace, self.experiment_id)

    def _normalized_variants(self) -> list[str]:
        cleaned = sorted({str(v).strip() for v in (self.variants or []) if str(v).strip()})
        if len(cleaned) < 2:
            raise ValueError("split experiment requires at least two variants")
        return cleaned

    def select_variant_for_key(self, cohort_key: str) -> str:
        variants = self._normalized_variants()
        salt = self.salt or self.experiment_id
        idx = _stable_bucket(
            f"{self.namespace}:{self.experiment_id}:{salt}:{cohort_key}", buckets=len(variants)
        )
        return variants[idx]

    async def select_variant(self, unit_key: str | None = None) -> str:
        """Assign by ``unit_key`` (a random key if none: then it's a per-call random split)."""
        await self.ensure_loaded()
        return self.select_variant_for_key(unit_key or uuid.uuid4().hex)

    def _state_from(self, saved: dict[str, Any] | None) -> dict[str, Any]:
        if isinstance(saved, dict) and saved.get("algorithm") not in (None, _ALGORITHM):
            raise StrategyMismatchError(
                f"experiment {self.experiment_id!r} already exists with strategy "
                f"{saved.get('algorithm')!r}; use a new experiment id to change strategy"
            )
        observations: dict[str, dict[str, Any]] = {}
        saved_obs = saved.get("observations") if isinstance(saved, dict) else None
        if isinstance(saved_obs, dict):
            for name, data in saved_obs.items():
                if isinstance(data, dict):
                    observations[str(name)] = {
                        "count": float(data.get("count", 0) or 0),
                        "reward_sum": float(data.get("reward_sum", 0.0) or 0.0),
                    }
        for name in self._normalized_variants():
            observations.setdefault(name, {"count": 0, "reward_sum": 0.0})
        state = dict(saved or {})
        state.update(
            algorithm=_ALGORITHM,
            strategy="split",
            variants=self._normalized_variants(),
            observations=observations,
            salt=self.salt,
        )
        return state

    async def ensure_loaded(self) -> None:
        """Validate stored state (no write)."""
        self._state_from(await self.store.get_state(self.state_key))

    async def update(self, variant: str, reward: float, event_id: str | None = None) -> bool:
        variant_name = str(variant).strip()
        if not variant_name:
            raise ValueError("variant must be non-empty")
        reward = clamp_reward(reward)
        changed = {"value": True}

        def _apply(saved: dict[str, Any] | None) -> dict[str, Any]:
            state = self._state_from(saved)
            delta = _record_event(state, variant_name, reward, event_id)
            if delta is None:
                changed["value"] = False
                return state
            d_reward, d_count = delta
            row = state["observations"].setdefault(variant_name, {"count": 0, "reward_sum": 0.0})
            row["count"] = row["count"] + d_count
            row["reward_sum"] = row["reward_sum"] + d_reward
            return state

        await atomic_update(self.store, self.state_key, _apply)
        return changed["value"]

    async def snapshot(self) -> dict[str, Any]:
        state = self._state_from(await self.store.get_state(self.state_key))
        state.pop("events", None)
        return state
