"""Evaluation math, gating, holdout splitting and dataset IO (no model needed)."""

from pathlib import Path

import pytest

from livemodels.evaluation import (
    ExampleLoss,
    GateThresholds,
    LossSummary,
    PromotionGate,
    compare_losses,
    load_anchor_examples,
    paired_bootstrap_ci,
    read_examples_jsonl,
    split_holdout,
    write_examples_jsonl,
)
from livemodels.evaluation.smoke import SmokeResult
from livemodels.training.formatter import TrainingExample


def _ex(i: int, *, correction: bool = False) -> TrainingExample:
    return TrainingExample(
        prompt=f"user: q{i}\nassistant:",
        completion=f"a{i}",
        conversation_id=f"c{i}",
        message_id=f"m{i}",
        metadata={
            "completion_source": "correction" if correction else "assistant",
            "format": "auto",
        },
        messages=[{"role": "user", "content": f"q{i}"}],
        response=f"a{i}",
    )


def test_loss_summary_is_token_weighted() -> None:
    summary = LossSummary.from_losses([ExampleLoss(10.0, 10), ExampleLoss(2.0, 1)])
    assert summary.tokens == 11
    assert summary.mean_nll == pytest.approx(12 / 11)
    assert summary.perplexity == pytest.approx(2.718281828 ** (12 / 11), rel=1e-6)


def test_compare_losses_reports_improvement_and_win_rate() -> None:
    base = [ExampleLoss(20.0, 10), ExampleLoss(20.0, 10), ExampleLoss(10.0, 10)]
    cand = [ExampleLoss(10.0, 10), ExampleLoss(10.0, 10), ExampleLoss(12.0, 10)]
    cmp = compare_losses(base, cand)
    assert cmp.relative_change == pytest.approx((32 / 30 - 50 / 30) / (50 / 30))
    assert cmp.win_rate == pytest.approx(2 / 3)
    assert cmp.ci95 is not None and cmp.ci95[0] <= cmp.ci95[1]


def test_compare_losses_requires_same_examples() -> None:
    with pytest.raises(ValueError):
        compare_losses([ExampleLoss(1, 1)], [])


def test_bootstrap_ci_is_deterministic_and_brackets_mean() -> None:
    deltas = [-1.0, -0.5, -0.2, 0.1, -0.8]
    lo, hi = paired_bootstrap_ci(deltas)  # type: ignore[misc]
    assert (lo, hi) == paired_bootstrap_ci(deltas)
    assert lo <= sum(deltas) / len(deltas) <= hi
    assert paired_bootstrap_ci([0.5]) is None


def _cmp(rel: float, n: int = 5):
    base = [ExampleLoss(10.0, 10)] * n
    cand = [ExampleLoss(10.0 * (1 + rel), 10)] * n
    return compare_losses(base, cand)


def test_gate_passes_improvement_and_fails_regression() -> None:
    gate = PromotionGate(GateThresholds(max_holdout_regression=0.02, max_anchor_regression=0.1))
    smoke = SmokeResult(3, 0.0, 0.0, 40.0, True)
    passed = gate.checks(_cmp(-0.2), _cmp(0.05), smoke)
    assert {c.name: c.status for c in passed} == {
        "holdout_loss": "pass",
        "anchor_forgetting": "pass",
        "generation_smoke": "pass",
    }
    failed = gate.checks(_cmp(0.1), _cmp(0.3), SmokeResult(3, 1.0, 0.0, 0.0, False))
    assert all(c.status == "fail" for c in failed)


def test_gate_skips_tiny_holdouts() -> None:
    gate = PromotionGate(GateThresholds(min_holdout_examples=3))
    checks = gate.checks(_cmp(0.5, n=2), None, None)
    assert checks[0].status == "skip"
    assert all(c.status != "fail" for c in checks)


def test_split_holdout_is_deterministic_and_keeps_corrections() -> None:
    examples = [_ex(i, correction=(i % 4 == 0)) for i in range(40)]
    train1, hold1 = split_holdout(examples, 0.25)
    _, hold2 = split_holdout(examples, 0.25)
    assert [e.message_id for e in hold1] == [e.message_id for e in hold2]
    assert hold1 and len(train1) + len(hold1) == 40
    assert all(e.metadata["completion_source"] != "correction" for e in hold1)
    assert {e.message_id for e in train1}.isdisjoint({e.message_id for e in hold1})


def test_split_holdout_skips_small_batches() -> None:
    train, hold = split_holdout([_ex(i) for i in range(3)], 0.5, min_examples=5)
    assert len(train) == 3 and hold == []


def test_jsonl_roundtrip_and_simple_rows(tmp_path: Path) -> None:
    path = write_examples_jsonl(tmp_path / "x.jsonl", [_ex(1), _ex(2)])
    loaded = read_examples_jsonl(path)
    assert [e.response for e in loaded] == ["a1", "a2"]
    simple = tmp_path / "s.jsonl"
    simple.write_text('{"messages": [{"role": "user", "content": "hi"}], "response": "hello"}\n')
    (row,) = read_examples_jsonl(simple)
    assert row.messages == [{"role": "user", "content": "hi"}] and row.target_text == "hello"
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "nope"}\n')
    with pytest.raises(ValueError, match="messages"):
        read_examples_jsonl(bad)


def test_builtin_anchors_load() -> None:
    anchors = load_anchor_examples("builtin")
    assert len(anchors) >= 30
    assert all(a.messages and a.response for a in anchors)
    assert load_anchor_examples("none") == []
