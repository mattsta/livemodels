"""Tests for benchmark profiles and threshold evaluators."""

from __future__ import annotations

from livemodels.benchmarks import (
    BENCHMARK_PROFILES,
    APISummaryThresholds,
    QueueSummaryThresholds,
    evaluate_api_summary,
    evaluate_queue_summary,
)


def test_benchmark_profiles_defined() -> None:
    assert {"local", "single_gpu", "multi_gpu"}.issubset(BENCHMARK_PROFILES.keys())


def test_evaluate_api_summary_pass_and_fail() -> None:
    thresholds = APISummaryThresholds(max_failure_rate=0.02, max_p95_latency_ms=2000.0)
    passing_summary = {
        "requests_total": 100,
        "requests_failed": 1,
        "latency_ms": {"p95": 1500.0},
    }
    failing_summary = {
        "requests_total": 100,
        "requests_failed": 5,
        "latency_ms": {"p95": 2500.0},
    }

    passed, checks = evaluate_api_summary(passing_summary, thresholds)
    assert passed is True
    assert checks["failure_rate"] == 0.01

    failed, checks = evaluate_api_summary(failing_summary, thresholds)
    assert failed is False
    assert checks["failure_rate"] == 0.05


def test_evaluate_queue_summary_pass_and_fail() -> None:
    thresholds = QueueSummaryThresholds(
        min_enqueue_examples_per_second=200.0,
        min_consume_examples_per_second=400.0,
    )
    passing_summary = {
        "enqueue_examples_per_second": 220.0,
        "consume_examples_per_second": 450.0,
    }
    failing_summary = {
        "enqueue_examples_per_second": 150.0,
        "consume_examples_per_second": 300.0,
    }

    passed, _ = evaluate_queue_summary(passing_summary, thresholds)
    assert passed is True

    failed, checks = evaluate_queue_summary(failing_summary, thresholds)
    assert failed is False
    assert checks["enqueue_examples_per_second"] == 150.0
