"""
Backwards-compatible re-exports for bandit primitives.

The generic implementation lives in `livemodels.experiments.bandit`.
"""

from livemodels.experiments.bandit import BetaArm, ThompsonSamplingBandit

__all__ = ["BetaArm", "ThompsonSamplingBandit"]
