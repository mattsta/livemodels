"""Paired comparison of two models' losses on the same examples."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from livemodels.evaluation.loss import ExampleLoss, LossSummary


@dataclass(frozen=True)
class LossComparison:
    """
    Candidate vs baseline on identical examples.

    ``relative_change`` is the change in token-weighted NLL relative to the
    baseline (negative = candidate is better). ``win_rate`` is the fraction of
    examples where the candidate's per-token NLL is lower. ``ci95`` is a paired
    bootstrap interval for the mean per-example NLL delta (candidate - baseline).
    """

    baseline_name: str
    candidate_name: str
    baseline: LossSummary
    candidate: LossSummary
    delta_nll: float
    relative_change: float
    win_rate: float
    ci95: tuple[float, float] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "delta_nll": self.delta_nll,
            "relative_change": self.relative_change,
            "win_rate": self.win_rate,
            "ci95": list(self.ci95) if self.ci95 else None,
        }


def paired_bootstrap_ci(
    deltas: Sequence[float], *, resamples: int = 1000, seed: int = 0
) -> tuple[float, float] | None:
    """95% percentile bootstrap CI of the mean of paired deltas (None if < 2 samples)."""
    values = [d for d in deltas if not math.isnan(d)]
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = means[int(0.025 * (resamples - 1))]
    hi = means[int(0.975 * (resamples - 1))]
    return (lo, hi)


def compare_losses(
    baseline: Sequence[ExampleLoss],
    candidate: Sequence[ExampleLoss],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> LossComparison:
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must be scored on the same examples")
    base_summary = LossSummary.from_losses(baseline)
    cand_summary = LossSummary.from_losses(candidate)
    paired = [
        (c.mean_nll - b.mean_nll)
        for b, c in zip(baseline, candidate, strict=True)
        if b.n_tokens and c.n_tokens
    ]
    wins = sum(1 for d in paired if d < 0)
    delta = cand_summary.mean_nll - base_summary.mean_nll
    rel = delta / base_summary.mean_nll if base_summary.mean_nll else 0.0
    return LossComparison(
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        baseline=base_summary,
        candidate=cand_summary,
        delta_nll=delta,
        relative_change=rel,
        win_rate=(wins / len(paired)) if paired else float("nan"),
        ci95=paired_bootstrap_ci(paired),
    )
