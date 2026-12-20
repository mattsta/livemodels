"""Experiment primitives (bandits, stateful variant experiments)."""

from livemodels.experiments.bandit import BetaArm, ThompsonSamplingBandit
from livemodels.experiments.replay import (
    PolicyReplayRecord,
    ReplayCandidatePolicy,
    ReplayEvaluationConfig,
    build_policy_replay_scorecard,
    evaluate_candidate_policy,
    evaluate_policy_replay_from_conversations,
    extract_policy_replay_records,
)
from livemodels.experiments.replay_artifacts import (
    ReplayArtifact,
    diff_policy_replay_artifacts,
    diff_policy_replay_reports,
    list_policy_replay_artifacts,
    read_policy_replay_artifact,
    resolve_policy_replay_artifact_reference,
    summarize_policy_replay_artifact,
    write_policy_replay_artifact,
)
from livemodels.experiments.report import (
    SUPPORTED_EXPERIMENT_NAMESPACES,
    build_experiment_report,
    build_experiment_report_entry,
    normalize_experiment_namespace,
    summarize_experiment_state,
)
from livemodels.experiments.variant import StateStore, VariantExperiment

__all__ = [
    "SUPPORTED_EXPERIMENT_NAMESPACES",
    "BetaArm",
    "PolicyReplayRecord",
    "ReplayArtifact",
    "ReplayCandidatePolicy",
    "ReplayEvaluationConfig",
    "StateStore",
    "ThompsonSamplingBandit",
    "VariantExperiment",
    "build_experiment_report",
    "build_experiment_report_entry",
    "build_policy_replay_scorecard",
    "diff_policy_replay_artifacts",
    "diff_policy_replay_reports",
    "evaluate_candidate_policy",
    "evaluate_policy_replay_from_conversations",
    "extract_policy_replay_records",
    "list_policy_replay_artifacts",
    "normalize_experiment_namespace",
    "read_policy_replay_artifact",
    "resolve_policy_replay_artifact_reference",
    "summarize_experiment_state",
    "summarize_policy_replay_artifact",
    "write_policy_replay_artifact",
]
