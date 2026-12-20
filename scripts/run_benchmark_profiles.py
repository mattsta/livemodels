#!/usr/bin/env python3
"""Run predefined benchmark profiles and evaluate pass/fail thresholds."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from livemodels.benchmarks import (
    BENCHMARK_PROFILES,
    evaluate_api_summary,
    evaluate_queue_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LiveModels benchmark profiles")
    parser.add_argument(
        "--profile",
        choices=sorted(BENCHMARK_PROFILES.keys()),
        default="local",
        help="Benchmark profile",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="LiveModels base URL for API benchmark",
    )
    parser.add_argument("--api-key", default=None, help="API key for API benchmark")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./artifacts/benchmarks"),
        help="Directory for benchmark artifacts",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Optional DB URL for queue benchmark",
    )
    parser.add_argument("--skip-api", action="store_true", help="Skip API benchmark")
    parser.add_argument("--skip-queue", action="store_true", help="Skip queue benchmark")
    return parser.parse_args()


def _run_command(cmd: list[str]) -> None:
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)
    if completed.stdout:
        print(completed.stdout.strip())


def main() -> None:
    args = parse_args()
    profile = BENCHMARK_PROFILES[args.profile]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_dir / profile.name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    script_dir = Path(__file__).resolve().parent
    api_script = script_dir / "load_test_api.py"
    queue_script = script_dir / "stress_training_queue.py"

    summary: dict[str, object] = {
        "profile": profile.name,
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "api": None,
        "queue": None,
        "overall_passed": True,
    }

    if not args.skip_api:
        api_json = run_dir / "api_summary.json"
        cmd = [
            sys.executable,
            str(api_script),
            "--base-url",
            args.base_url,
            "--requests",
            str(profile.api_requests),
            "--concurrency",
            str(profile.api_concurrency),
            "--json-out",
            str(api_json),
        ]
        if args.api_key:
            cmd.extend(["--api-key", args.api_key])

        _run_command(cmd)

        api_summary = json.loads(api_json.read_text(encoding="utf-8"))
        api_passed, api_checks = evaluate_api_summary(api_summary, profile.api_thresholds)
        summary["api"] = {
            "summary_path": str(api_json),
            "passed": api_passed,
            "checks": api_checks,
        }
        if not api_passed:
            summary["overall_passed"] = False

    if not args.skip_queue:
        queue_json = run_dir / "queue_summary.json"
        default_db_url = f"sqlite+aiosqlite:///{run_dir / 'queue-benchmark.db'}"
        db_url = args.db_url or default_db_url
        cmd = [
            sys.executable,
            str(queue_script),
            "--db-url",
            db_url,
            "--examples",
            str(profile.queue_examples),
            "--batch-size",
            str(profile.queue_batch_size),
            "--output-json",
            str(queue_json),
        ]

        _run_command(cmd)

        queue_summary = json.loads(queue_json.read_text(encoding="utf-8"))
        queue_passed, queue_checks = evaluate_queue_summary(
            queue_summary,
            profile.queue_thresholds,
        )
        summary["queue"] = {
            "summary_path": str(queue_json),
            "passed": queue_passed,
            "checks": queue_checks,
        }
        if not queue_passed:
            summary["overall_passed"] = False

    summary_path = run_dir / "benchmark_result.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if not bool(summary["overall_passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
