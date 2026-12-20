"""
Accuracy validation for trained adapters.

See ``docs/EVALUATION.md`` for methodology. Heavy dependencies (torch) are only
imported when losses are actually computed.
"""

from livemodels.evaluation.compare import LossComparison, compare_losses, paired_bootstrap_ci
from livemodels.evaluation.evaluator import (
    BASE,
    HOLDOUT_FILENAME,
    REPORT_FILENAME,
    AdapterEvaluator,
    EvaluationOptions,
    EvaluationReport,
    GateCheck,
    GateThresholds,
    PromotionGate,
    load_anchor_examples,
    read_examples_jsonl,
    split_holdout,
    write_examples_jsonl,
)
from livemodels.evaluation.loss import ExampleLoss, LossSummary
from livemodels.evaluation.smoke import SmokeResult, SmokeThresholds

__all__ = [
    "BASE",
    "HOLDOUT_FILENAME",
    "REPORT_FILENAME",
    "AdapterEvaluator",
    "EvaluationOptions",
    "EvaluationReport",
    "ExampleLoss",
    "GateCheck",
    "GateThresholds",
    "LossComparison",
    "LossSummary",
    "PromotionGate",
    "SmokeResult",
    "SmokeThresholds",
    "compare_losses",
    "load_anchor_examples",
    "paired_bootstrap_ci",
    "read_examples_jsonl",
    "split_holdout",
    "write_examples_jsonl",
]
