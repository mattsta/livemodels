"""
Adapter evaluation and promotion gating.

The evaluator answers three questions about a candidate LoRA adapter:

1. **Did it learn?** Held-out completion loss vs the baseline (the adapter
   currently in production, or the base model if none) on examples the
   candidate was *not* trained on.
2. **Did it forget?** Loss on a fixed *anchor* set of general-capability
   prompts vs the base model. Large increases signal catastrophic forgetting.
3. **Does it still talk?** Greedy-generation smoke checks for empty or
   prompt-echoing output.

:class:`PromotionGate` turns those measurements into a pass/fail decision with
explicit reasons, which the background worker uses before hot-swapping and the
CLI prints after training.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from livemodels.evaluation.compare import LossComparison, compare_losses
from livemodels.evaluation.loss import ExampleLoss, compute_losses
from livemodels.evaluation.smoke import SmokeResult, SmokeThresholds, run_smoke_checks
from livemodels.training.formatter import ChatFormat, TrainingExample
from livemodels.training.rendering import generation_prompt, sft_record

log = logging.getLogger(__name__)

HOLDOUT_FILENAME = "livemodels_holdout.jsonl"
REPORT_FILENAME = "livemodels_eval.json"
BASE = "base"


# --------------------------------------------------------------------------- gate


@dataclass(frozen=True)
class GateThresholds:
    """
    Promotion thresholds.

    Attributes:
        max_holdout_regression: Max allowed *relative* increase in held-out NLL vs
            the baseline (0.02 = candidate may be up to 2% worse; negative values
            require a strict improvement).
        min_holdout_examples: Below this many held-out examples the held-out check
            is reported as skipped rather than pass/fail.
        max_anchor_regression: Max relative increase in anchor-set NLL vs the base
            model (forgetting guard). ``None`` disables the check.
        require_smoke: Fail the gate if generation smoke checks fail.
    """

    max_holdout_regression: float = 0.02
    min_holdout_examples: int = 2
    max_anchor_regression: float | None = 0.10
    require_smoke: bool = True


CheckStatus = Literal["pass", "fail", "skip"]


@dataclass(frozen=True)
class GateCheck:
    name: str
    status: CheckStatus
    detail: str
    value: float | None = None
    threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "value": self.value,
            "threshold": self.threshold,
        }


class PromotionGate:
    """Combine evaluation results into a promotion decision."""

    def __init__(self, thresholds: GateThresholds | None = None) -> None:
        self.t = thresholds or GateThresholds()

    def checks(
        self,
        holdout: LossComparison | None,
        anchors: LossComparison | None,
        smoke: SmokeResult | None,
    ) -> list[GateCheck]:
        out: list[GateCheck] = []

        if (
            holdout is None
            or holdout.candidate.examples < self.t.min_holdout_examples
            or holdout.candidate.tokens == 0
        ):
            n = 0 if holdout is None else holdout.candidate.examples
            out.append(
                GateCheck(
                    "holdout_loss",
                    "skip",
                    f"only {n} held-out example(s); need >= {self.t.min_holdout_examples}",
                )
            )
        else:
            ok = holdout.relative_change <= self.t.max_holdout_regression
            out.append(
                GateCheck(
                    "holdout_loss",
                    "pass" if ok else "fail",
                    f"held-out NLL {holdout.baseline.mean_nll:.4f} ({holdout.baseline_name}) -> "
                    f"{holdout.candidate.mean_nll:.4f} ({holdout.relative_change:+.1%}), "
                    f"win rate {holdout.win_rate:.0%}",
                    value=holdout.relative_change,
                    threshold=self.t.max_holdout_regression,
                )
            )

        if self.t.max_anchor_regression is None or anchors is None or anchors.candidate.tokens == 0:
            out.append(GateCheck("anchor_forgetting", "skip", "anchor check disabled"))
        else:
            ok = anchors.relative_change <= self.t.max_anchor_regression
            out.append(
                GateCheck(
                    "anchor_forgetting",
                    "pass" if ok else "fail",
                    f"anchor NLL vs base {anchors.relative_change:+.1%} "
                    f"over {anchors.candidate.examples} prompts",
                    value=anchors.relative_change,
                    threshold=self.t.max_anchor_regression,
                )
            )

        if smoke is None or smoke.prompts_used == 0:
            out.append(GateCheck("generation_smoke", "skip", "no smoke prompts"))
        else:
            status: CheckStatus = "pass" if smoke.passed or not self.t.require_smoke else "fail"
            out.append(
                GateCheck(
                    "generation_smoke",
                    status,
                    f"empty {smoke.empty_ratio:.0%}, echo {smoke.echo_ratio:.0%} "
                    f"over {smoke.prompts_used} prompts",
                )
            )
        return out


# ------------------------------------------------------------------------- report


@dataclass
class EvaluationReport:
    """Everything measured about one candidate adapter, plus the gate decision."""

    candidate: str
    baseline: str
    holdout: LossComparison | None
    holdout_vs_base: LossComparison | None
    anchors: LossComparison | None
    smoke: SmokeResult | None
    checks: list[GateCheck]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.status != "fail" for c in self.checks)

    @property
    def failures(self) -> list[GateCheck]:
        return [c for c in self.checks if c.status == "fail"]

    def summary(self) -> str:
        if self.passed:
            return "PASS"
        return "FAIL: " + "; ".join(f"{c.name} ({c.detail})" for c in self.failures)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "baseline": self.baseline,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "holdout": self.holdout.to_dict() if self.holdout else None,
            "holdout_vs_base": self.holdout_vs_base.to_dict() if self.holdout_vs_base else None,
            "anchors": self.anchors.to_dict() if self.anchors else None,
            "smoke": self.smoke.to_dict() if self.smoke else None,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    def write_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path


# ---------------------------------------------------------------------- datasets


def load_anchor_examples(source: str | Path | None = "builtin") -> list[TrainingExample]:
    """
    Load anchor examples.

    ``source`` is ``"builtin"`` (packaged general-capability set), ``"none"`` /
    ``None`` (no anchors), or a path to a JSONL file of ``{"messages", "response"}``
    (or full TrainingExample) rows.
    """
    if source is None or source in ("", "none"):
        return []
    if source == "builtin":
        path = Path(__file__).parent / "data" / "anchors.jsonl"
    else:
        path = Path(source).expanduser()
    return read_examples_jsonl(path, source_tag="anchor")


def read_examples_jsonl(path: Path, *, source_tag: str = "file") -> list[TrainingExample]:
    """Read examples from JSONL (TrainingExample dicts or ``{"messages", "response"}`` rows)."""
    examples: list[TrainingExample] = []
    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" in row and "completion" in row:
                examples.append(TrainingExample.from_dict(row))
                continue
            if "messages" not in row or "response" not in row:
                raise ValueError(f"{path}:{lineno}: expected 'messages' and 'response' keys")
            row_id = str(row.get("id", f"{source_tag}-{lineno}"))
            examples.append(
                TrainingExample(
                    prompt="",
                    completion=row["response"],
                    conversation_id=row_id,
                    message_id=row_id,
                    metadata={"format": ChatFormat.AUTO.value, "source": source_tag},
                    messages=row["messages"],
                    response=row["response"],
                )
            )
    return examples


def write_examples_jsonl(path: Path, examples: Sequence[TrainingExample]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), default=str) + "\n")
    return path


def split_holdout(
    examples: Sequence[TrainingExample],
    fraction: float,
    *,
    min_examples: int = 5,
    max_holdout: int = 200,
) -> tuple[list[TrainingExample], list[TrainingExample]]:
    """
    Deterministically split ``examples`` into (train, holdout).

    Uses a stable hash of the message id so the same example always lands on the
    same side. With fewer than ``min_examples`` examples nothing is held out
    (training on tiny batches is more valuable than a 0-1 example eval).
    Corrections are never held out: they are the highest-value training signal.
    """
    import hashlib

    if fraction <= 0 or len(examples) < min_examples:
        return list(examples), []

    def bucket(ex: TrainingExample) -> float:
        digest = hashlib.sha256(f"{ex.conversation_id}:{ex.message_id}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    train: list[TrainingExample] = []
    holdout: list[TrainingExample] = []
    for ex in examples:
        is_correction = ex.metadata.get("completion_source") == "correction"
        if not is_correction and bucket(ex) < fraction and len(holdout) < max_holdout:
            holdout.append(ex)
        else:
            train.append(ex)
    if not holdout and len(train) >= min_examples:
        # Guarantee at least one held-out example when the batch is large enough.
        candidates = [e for e in train if e.metadata.get("completion_source") != "correction"]
        if candidates:
            pick = min(candidates, key=bucket)
            train.remove(pick)
            holdout.append(pick)
    return train, holdout


# --------------------------------------------------------------------- evaluator


@dataclass(frozen=True)
class EvaluationOptions:
    batch_size: int = 4
    max_length: int = 1024
    smoke_sample_size: int = 3
    smoke: SmokeThresholds = field(default_factory=SmokeThresholds)
    gate: GateThresholds = field(default_factory=GateThresholds)


class AdapterEvaluator:
    """
    Evaluate adapters attached to a single ``PeftModel``.

    Adapters are referenced by PEFT adapter name; the special name ``"base"``
    means "adapters disabled". The model is restored to its original active
    adapter afterwards.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        chat_format: ChatFormat | None = ChatFormat.AUTO,
        options: EvaluationOptions | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.chat_format = chat_format
        self.options = options or EvaluationOptions()

    @contextlib.contextmanager
    def _using(self, adapter: str) -> Iterator[None]:
        model = self.model
        if adapter == BASE:
            disable = getattr(model, "disable_adapter", None)
            if disable is None:
                yield  # plain model: it *is* the base
                return
            with disable():
                yield
            return
        previous = getattr(model, "active_adapter", None)
        model.set_adapter(adapter)
        try:
            yield
        finally:
            if previous and previous != adapter:
                model.set_adapter(previous)

    def losses(self, adapter: str, examples: Sequence[TrainingExample]) -> list[ExampleLoss]:
        records = [sft_record(ex, self.chat_format, self.tokenizer) for ex in examples]
        with self._using(adapter):
            return compute_losses(
                self.model,
                self.tokenizer,
                records,
                batch_size=self.options.batch_size,
                max_length=self.options.max_length,
            )

    def smoke(self, adapter: str, examples: Sequence[TrainingExample]) -> SmokeResult:
        sample = list(examples)[: self.options.smoke_sample_size]
        prompts = [generation_prompt(ex, self.chat_format, self.tokenizer) for ex in sample]
        templated = bool(getattr(self.tokenizer, "chat_template", None)) and self.chat_format in (
            None,
            ChatFormat.AUTO,
        )
        with self._using(adapter):
            return run_smoke_checks(
                self.model,
                self.tokenizer,
                prompts,
                self.options.smoke,
                prompts_are_templated=templated,
            )

    def evaluate(
        self,
        *,
        candidate: str,
        baseline: str = BASE,
        holdout: Sequence[TrainingExample] = (),
        anchors: Sequence[TrainingExample] = (),
        smoke_examples: Sequence[TrainingExample] = (),
        metadata: dict[str, Any] | None = None,
    ) -> EvaluationReport:
        """Run all checks for ``candidate`` and return a gated report."""
        base_cache: dict[int, list[ExampleLoss]] = {}

        def base_losses(examples: Sequence[TrainingExample]) -> list[ExampleLoss]:
            key = id(examples)
            if key not in base_cache:
                base_cache[key] = self.losses(BASE, examples)
            return base_cache[key]

        holdout_cmp = holdout_vs_base = anchors_cmp = None
        if holdout:
            cand = self.losses(candidate, holdout)
            base_h = base_losses(holdout)
            holdout_vs_base = compare_losses(
                base_h, cand, baseline_name=BASE, candidate_name=candidate
            )
            if baseline == BASE:
                holdout_cmp = holdout_vs_base
            else:
                holdout_cmp = compare_losses(
                    self.losses(baseline, holdout),
                    cand,
                    baseline_name=baseline,
                    candidate_name=candidate,
                )
        if anchors:
            anchors_cmp = compare_losses(
                base_losses(anchors),
                self.losses(candidate, anchors),
                baseline_name=BASE,
                candidate_name=candidate,
            )
        smoke_result = self.smoke(candidate, smoke_examples or holdout or anchors)

        gate = PromotionGate(self.options.gate)
        report = EvaluationReport(
            candidate=candidate,
            baseline=baseline,
            holdout=holdout_cmp,
            holdout_vs_base=holdout_vs_base,
            anchors=anchors_cmp,
            smoke=smoke_result,
            checks=gate.checks(holdout_cmp, anchors_cmp, smoke_result),
            metadata=dict(metadata or {}),
        )
        log.info("adapter evaluation complete", extra={"result": report.summary()})
        return report
