#!/usr/bin/env python3
"""Simple async load test harness for the LiveModels chat API."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass
class RequestResult:
    ok: bool
    status_code: int | None
    latency_ms: float
    error: str | None = None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if p <= 0:
        return min(values)
    if p >= 100:
        return max(values)
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (p / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


async def one_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    message: str,
    stream: bool,
    request_id: int,
) -> RequestResult:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{message} #{request_id}"}],
        "stream": stream,
    }

    start = time.perf_counter()
    try:
        if stream:
            async with client.stream("POST", url, json=payload) as response:
                async for _ in response.aiter_lines():
                    pass
                latency_ms = (time.perf_counter() - start) * 1000
                return RequestResult(
                    ok=response.status_code < 400,
                    status_code=response.status_code,
                    latency_ms=latency_ms,
                    error=None if response.status_code < 400 else response.text,
                )

        response = await client.post(url, json=payload)
        latency_ms = (time.perf_counter() - start) * 1000
        if response.status_code >= 400:
            return RequestResult(
                ok=False,
                status_code=response.status_code,
                latency_ms=latency_ms,
                error=response.text,
            )

        _ = response.json()
        return RequestResult(ok=True, status_code=response.status_code, latency_ms=latency_ms)
    except Exception as exc:  # pragma: no cover - network runtime branch
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(
            ok=False,
            status_code=None,
            latency_ms=latency_ms,
            error=str(exc),
        )


async def run_load_test(
    base_url: str,
    api_key: str | None,
    model: str,
    message: str,
    requests: int,
    concurrency: int,
    timeout_seconds: float,
    stream: bool,
) -> dict[str, object]:
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 20), max_keepalive_connections=concurrency
    )
    timeout = httpx.Timeout(timeout_seconds)

    results: list[RequestResult] = []
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits) as client:

        async def task(request_id: int) -> None:
            async with semaphore:
                result = await one_request(
                    client=client,
                    url=endpoint,
                    model=model,
                    message=message,
                    stream=stream,
                    request_id=request_id,
                )
                results.append(result)

        start = time.perf_counter()
        await asyncio.gather(*(task(i) for i in range(requests)))
        elapsed = time.perf_counter() - start

    latencies = [r.latency_ms for r in results]
    success = [r for r in results if r.ok]
    failures = [r for r in results if not r.ok]

    status_counts: dict[str, int] = {}
    for result in results:
        code = str(result.status_code) if result.status_code is not None else "exception"
        status_counts[code] = status_counts.get(code, 0) + 1

    summary = {
        "requests_total": requests,
        "requests_succeeded": len(success),
        "requests_failed": len(failures),
        "duration_seconds": elapsed,
        "throughput_rps": (requests / elapsed) if elapsed > 0 else 0.0,
        "latency_ms": {
            "mean": statistics.mean(latencies) if latencies else 0.0,
            "p50": percentile(latencies, 50),
            "p90": percentile(latencies, 90),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies) if latencies else 0.0,
        },
        "status_counts": status_counts,
        "sample_errors": [r.error for r in failures[:5] if r.error],
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load test LiveModels API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="LiveModels base URL")
    parser.add_argument("--api-key", default=os.getenv("LIVEMODELS_API_KEY"), help="API key")
    parser.add_argument("--model", default="livemodels", help="Model name for request payload")
    parser.add_argument("--message", default="Load test ping", help="User message")
    parser.add_argument("--requests", type=int, default=200, help="Total requests")
    parser.add_argument("--concurrency", type=int, default=20, help="Concurrent in-flight requests")
    parser.add_argument("--timeout-seconds", type=float, default=60.0, help="Per-request timeout")
    parser.add_argument("--stream", action="store_true", help="Use streaming mode")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.requests < 1:
        raise SystemExit("--requests must be >= 1")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")

    summary = asyncio.run(
        run_load_test(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            message=args.message,
            requests=args.requests,
            concurrency=args.concurrency,
            timeout_seconds=args.timeout_seconds,
            stream=args.stream,
        )
    )

    print(json.dumps(summary, indent=2))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
