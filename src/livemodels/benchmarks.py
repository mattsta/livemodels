"""Benchmark profile definitions and threshold evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class APISummaryThresholds:
    """Pass/fail thresholds for API load test summaries."""

    max_failure_rate: float
    max_p95_latency_ms: float


@dataclass(frozen=True)
class QueueSummaryThresholds:
    """Pass/fail thresholds for queue stress summaries."""

    min_enqueue_examples_per_second: float
    min_consume_examples_per_second: float


@dataclass(frozen=True)
class BenchmarkProfile:
    """Profile for repeatable API + queue benchmark runs."""

    name: str
    api_requests: int
    api_concurrency: int
    queue_examples: int
    queue_batch_size: int
    api_thresholds: APISummaryThresholds
    queue_thresholds: QueueSummaryThresholds


BENCHMARK_PROFILES: dict[str, BenchmarkProfile] = {
    "local": BenchmarkProfile(
        name="local",
        api_requests=200,
        api_concurrency=20,
        queue_examples=5000,
        queue_batch_size=256,
        api_thresholds=APISummaryThresholds(
            max_failure_rate=0.05,
            max_p95_latency_ms=5000.0,
        ),
        queue_thresholds=QueueSummaryThresholds(
            min_enqueue_examples_per_second=200.0,
            min_consume_examples_per_second=500.0,
        ),
    ),
    "single_gpu": BenchmarkProfile(
        name="single_gpu",
        api_requests=500,
        api_concurrency=50,
        queue_examples=20000,
        queue_batch_size=512,
        api_thresholds=APISummaryThresholds(
            max_failure_rate=0.02,
            max_p95_latency_ms=3000.0,
        ),
        queue_thresholds=QueueSummaryThresholds(
            min_enqueue_examples_per_second=300.0,
            min_consume_examples_per_second=1000.0,
        ),
    ),
    "multi_gpu": BenchmarkProfile(
        name="multi_gpu",
        api_requests=1500,
        api_concurrency=150,
        queue_examples=50000,
        queue_batch_size=1024,
        api_thresholds=APISummaryThresholds(
            max_failure_rate=0.01,
            max_p95_latency_ms=2500.0,
        ),
        queue_thresholds=QueueSummaryThresholds(
            min_enqueue_examples_per_second=500.0,
            min_consume_examples_per_second=1500.0,
        ),
    ),
}


def evaluate_api_summary(
    summary: dict[str, Any],
    thresholds: APISummaryThresholds,
) -> tuple[bool, dict[str, float]]:
    """Evaluate API benchmark summary against thresholds."""
    total = int(summary.get("requests_total", 0) or 0)
    failed = int(summary.get("requests_failed", 0) or 0)
    latency = summary.get("latency_ms", {}) or {}
    p95 = float(latency.get("p95", 0.0) or 0.0)
    failure_rate = (failed / total) if total > 0 else 1.0

    checks = {
        "failure_rate": failure_rate,
        "max_failure_rate": thresholds.max_failure_rate,
        "p95_latency_ms": p95,
        "max_p95_latency_ms": thresholds.max_p95_latency_ms,
    }
    passed = failure_rate <= thresholds.max_failure_rate and p95 <= thresholds.max_p95_latency_ms
    return passed, checks


def evaluate_queue_summary(
    summary: dict[str, Any],
    thresholds: QueueSummaryThresholds,
) -> tuple[bool, dict[str, float]]:
    """Evaluate queue benchmark summary against thresholds."""
    enqueue_eps = float(summary.get("enqueue_examples_per_second", 0.0) or 0.0)
    consume_eps = float(summary.get("consume_examples_per_second", 0.0) or 0.0)

    checks = {
        "enqueue_examples_per_second": enqueue_eps,
        "min_enqueue_examples_per_second": thresholds.min_enqueue_examples_per_second,
        "consume_examples_per_second": consume_eps,
        "min_consume_examples_per_second": thresholds.min_consume_examples_per_second,
    }
    passed = (
        enqueue_eps >= thresholds.min_enqueue_examples_per_second
        and consume_eps >= thresholds.min_consume_examples_per_second
    )
    return passed, checks
