from __future__ import annotations

from datetime import datetime

from livemodels.experiments.report import (
    build_experiment_report,
    build_experiment_report_entry,
    summarize_experiment_state,
)


def test_summarize_bandit_state_computes_observations_and_winner() -> None:
    summary = summarize_experiment_state(
        {
            "algorithm": "thompson_beta_bernoulli",
            "arms": {
                "a": {"alpha": 4.0, "beta": 2.0},
                "b": {"alpha": 2.0, "beta": 4.0},
            },
            "variants": ["a", "b"],
        }
    )

    assert summary["algorithm"] == "thompson_beta_bernoulli"
    assert summary["best_variant"] == "a"
    assert summary["total_observations"] == 8
    rows = summary["variant_metrics"]
    assert len(rows) == 2
    assert rows[0]["variant"] == "a"
    assert rows[0]["observations"] == 4
    assert rows[0]["posterior_mean"] == 4.0 / 6.0


def test_summarize_split_state_computes_mean_reward() -> None:
    summary = summarize_experiment_state(
        {
            "algorithm": "fixed_hash_split_v1",
            "observations": {
                "baseline": {"count": 10, "reward_sum": 4.0},
                "new": {"count": 10, "reward_sum": 7.0},
            },
            "variants": ["baseline", "new"],
        }
    )

    assert summary["algorithm"] == "fixed_hash_split_v1"
    assert summary["best_variant"] == "new"
    assert summary["total_observations"] == 20
    rows = summary["variant_metrics"]
    assert len(rows) == 2
    assert rows[1]["variant"] == "new"
    assert rows[1]["mean_reward"] == 0.7


def test_build_report_entry_and_namespace_report() -> None:
    updated_at = datetime(2026, 2, 10, 12, 0, 0)
    entry = build_experiment_report_entry(
        namespace="lora",
        experiment_id="exp1",
        state={"algorithm": "unknown", "variants": ["a", "b"]},
        updated_at=updated_at,
    )
    assert entry["experiment_id"] == "exp1"
    assert entry["updated_at"] == "2026-02-10T12:00:00"
    assert entry["total_observations"] == 0

    report = build_experiment_report(
        namespace="lora",
        states=[
            (
                "lora_experiment:exp1",
                {
                    "algorithm": "fixed_hash_split_v1",
                    "observations": {
                        "a": {"count": 3, "reward_sum": 2.0},
                        "b": {"count": 2, "reward_sum": 0.5},
                    },
                },
                updated_at,
            ),
            (
                "lora_experiment:exp2",
                {
                    "algorithm": "thompson_beta_bernoulli",
                    "arms": {
                        "a": {"alpha": 2.0, "beta": 1.0},
                        "b": {"alpha": 1.0, "beta": 2.0},
                    },
                },
                updated_at,
            ),
        ],
    )
    assert report["namespace"] == "lora"
    assert report["summary"]["experiments"] == 2
    assert report["summary"]["total_observations"] == 7
    assert report["summary"]["algorithms"]["fixed_hash_split_v1"] == 1
    assert report["summary"]["algorithms"]["thompson_beta_bernoulli"] == 1
