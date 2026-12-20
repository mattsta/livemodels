"""
Unified experiment reporting helpers.

Transforms raw experiment state blobs into stable, comparable report payloads
for both API and CLI surfaces.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

SUPPORTED_EXPERIMENT_NAMESPACES = frozenset({"lora", "personality"})


def normalize_experiment_namespace(namespace: str) -> str:
    """Normalize and validate an experiment namespace."""
    normalized = (namespace or "").strip().lower()
    if normalized not in SUPPORTED_EXPERIMENT_NAMESPACES:
        raise ValueError("Unsupported experiment namespace")
    return normalized


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _sorted_variants_from_state(state: dict[str, Any]) -> list[str]:
    variants = state.get("variants")
    if not isinstance(variants, list):
        return []
    cleaned = [str(item).strip() for item in variants if str(item).strip()]
    return sorted(dict.fromkeys(cleaned))


def _summarize_bandit_state(state: dict[str, Any]) -> dict[str, Any]:
    arms_raw = state.get("arms")
    arms = arms_raw if isinstance(arms_raw, dict) else {}
    variant_names = sorted(dict.fromkeys([*arms.keys(), *_sorted_variants_from_state(state)]))
    rows: list[dict[str, Any]] = []
    total_observations = 0

    for variant in variant_names:
        arm_data = arms.get(variant)
        data = arm_data if isinstance(arm_data, dict) else {}
        alpha = max(0.0, _coerce_float(data.get("alpha"), default=1.0))
        beta = max(0.0, _coerce_float(data.get("beta"), default=1.0))
        pulls = max(0.0, alpha + beta - 2.0)
        observations = round(pulls)
        successes = max(0.0, alpha - 1.0)
        mean_reward = (successes / pulls) if pulls > 0 else None
        posterior_total = alpha + beta
        posterior_mean = alpha / posterior_total if posterior_total > 0 else 0.5
        total_observations += observations
        rows.append(
            {
                "variant": str(variant),
                "observations": observations,
                "mean_reward": mean_reward,
                "posterior_mean": posterior_mean,
                "alpha": alpha,
                "beta": beta,
            }
        )

    best_variant = None
    if rows:
        best_variant = max(
            rows,
            # Rank by posterior mean (Beta(1,1) prior) so 1/1 doesn't beat 900/1000.
            key=lambda row: (
                float(row["posterior_mean"]),
                int(row["observations"]),
                str(row["variant"]),
            ),
        )["variant"]

    return {
        "algorithm": "thompson_beta_bernoulli",
        "variant_metrics": rows,
        "total_observations": total_observations,
        "best_variant": best_variant,
    }


def _summarize_split_state(state: dict[str, Any]) -> dict[str, Any]:
    observations_raw = state.get("observations")
    observations = observations_raw if isinstance(observations_raw, dict) else {}
    variant_names = sorted(
        dict.fromkeys([*observations.keys(), *_sorted_variants_from_state(state)])
    )
    rows: list[dict[str, Any]] = []
    total_observations = 0

    for variant in variant_names:
        row_raw = observations.get(variant)
        row = row_raw if isinstance(row_raw, dict) else {}
        count = max(0, _coerce_int(row.get("count"), default=0))
        reward_sum = max(0.0, _coerce_float(row.get("reward_sum"), default=0.0))
        mean_reward = (reward_sum / count) if count > 0 else None
        total_observations += count
        rows.append(
            {
                "variant": str(variant),
                "observations": count,
                "mean_reward": mean_reward,
                "posterior_mean": (reward_sum + 1.0) / (count + 2.0),
                "reward_sum": reward_sum,
            }
        )

    best_variant = None
    if rows:
        best_variant = max(
            rows,
            key=lambda row: (
                float(row["posterior_mean"]),
                int(row["observations"]),
                str(row["variant"]),
            ),
        )["variant"]

    return {
        "algorithm": "fixed_hash_split_v1",
        "variant_metrics": rows,
        "total_observations": total_observations,
        "best_variant": best_variant,
    }


def summarize_experiment_state(state: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize a raw experiment state blob."""
    blob = dict(state or {})
    algorithm = str(blob.get("algorithm") or "unknown").strip()

    if algorithm == "thompson_beta_bernoulli":
        return _summarize_bandit_state(blob)

    if algorithm == "fixed_hash_split_v1":
        return _summarize_split_state(blob)

    variants = _sorted_variants_from_state(blob)
    return {
        "algorithm": algorithm or "unknown",
        "variant_metrics": [
            {"variant": name, "observations": 0, "mean_reward": None} for name in variants
        ],
        "total_observations": 0,
        "best_variant": None,
    }


def build_experiment_report_entry(
    *,
    namespace: str,
    experiment_id: str,
    state: dict[str, Any] | None,
    updated_at: datetime | None = None,
    include_state: bool = False,
) -> dict[str, Any]:
    """Build a normalized report entry for one experiment."""
    namespace_norm = normalize_experiment_namespace(namespace)
    experiment_state = dict(state or {})
    summary = summarize_experiment_state(experiment_state)
    entry: dict[str, Any] = {
        "namespace": namespace_norm,
        "experiment_id": experiment_id,
        "key": f"{namespace_norm}_experiment:{experiment_id}",
        "updated_at": updated_at.isoformat() if updated_at is not None else None,
        **summary,
    }
    if include_state:
        entry["state"] = experiment_state
    return entry


def build_experiment_report(
    *,
    namespace: str,
    states: list[tuple[str, dict[str, Any], datetime]],
    include_state: bool = False,
) -> dict[str, Any]:
    """Build a unified namespace report from stored state records."""
    namespace_norm = normalize_experiment_namespace(namespace)
    prefix = f"{namespace_norm}_experiment:"
    entries: list[dict[str, Any]] = []
    algorithm_counts: dict[str, int] = {}
    total_observations = 0

    for key, state, updated_at in states:
        if not key.startswith(prefix):
            continue
        experiment_id = key.removeprefix(prefix)
        entry = build_experiment_report_entry(
            namespace=namespace_norm,
            experiment_id=experiment_id,
            state=state,
            updated_at=updated_at,
            include_state=include_state,
        )
        entries.append(entry)
        algorithm = str(entry["algorithm"])
        algorithm_counts[algorithm] = algorithm_counts.get(algorithm, 0) + 1
        total_observations += int(entry.get("total_observations", 0) or 0)

    return {
        "namespace": namespace_norm,
        "generated_at": datetime.now(UTC).isoformat(),
        "summary": {
            "experiments": len(entries),
            "total_observations": total_observations,
            "algorithms": algorithm_counts,
        },
        "experiments": entries,
    }
