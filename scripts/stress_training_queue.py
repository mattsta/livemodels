#!/usr/bin/env python3
"""Queue stress harness for LiveModels training queue throughput."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from livemodels.training.formatter import TrainingExample
from livemodels.training.queue import SQLiteTrainingQueue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stress test the LiveModels training queue")
    parser.add_argument(
        "--db-url",
        default="sqlite+aiosqlite:///./livemodels-queue-stress.db",
        help="Database URL used for queue storage",
    )
    parser.add_argument("--examples", type=int, default=5000, help="Synthetic examples to enqueue")
    parser.add_argument("--batch-size", type=int, default=256, help="Reservation batch size")
    parser.add_argument("--priority", choices=["high", "normal", "low"], default="normal")
    parser.add_argument(
        "--consume-mode",
        choices=["ack", "release"],
        default="ack",
        help="How consumers handle reserved items",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path")
    return parser.parse_args()


async def run_harness(
    db_url: str,
    examples: int,
    batch_size: int,
    priority: str,
    consume_mode: str,
) -> dict[str, object]:
    queue = SQLiteTrainingQueue(db_url)
    await queue.initialize()

    try:
        enqueue_start = time.perf_counter()
        for i in range(examples):
            ex = TrainingExample(
                prompt=f"Prompt {i}",
                completion=f"Completion {i}",
                conversation_id=f"conv-{i // 4}",
                message_id=f"msg-{i}",
                metadata={"synthetic": True, "index": i},
            )
            await queue.enqueue(ex, priority=priority)
        enqueue_elapsed = time.perf_counter() - enqueue_start

        consume_start = time.perf_counter()
        consumed = 0
        while consumed < examples:
            reserved = await queue.reserve_batch(batch_size, lease_seconds=3600)
            if not reserved:
                break

            ids = [item.id for item in reserved]
            if consume_mode == "ack":
                await queue.ack(ids)
            else:
                await queue.release(ids)
            consumed += len(reserved)
        consume_elapsed = time.perf_counter() - consume_start

        stats = await queue.get_stats()

        summary: dict[str, object] = {
            "examples": examples,
            "batch_size": batch_size,
            "priority": priority,
            "consume_mode": consume_mode,
            "enqueue_seconds": enqueue_elapsed,
            "enqueue_examples_per_second": (examples / enqueue_elapsed)
            if enqueue_elapsed > 0
            else 0.0,
            "consumed": consumed,
            "consume_seconds": consume_elapsed,
            "consume_examples_per_second": (consumed / consume_elapsed)
            if consume_elapsed > 0
            else 0.0,
            "final_queue_stats": stats,
        }
        return summary
    finally:
        await queue.close()


def main() -> None:
    args = parse_args()
    if args.examples < 1:
        raise SystemExit("--examples must be >= 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    summary = asyncio.run(
        run_harness(
            db_url=args.db_url,
            examples=args.examples,
            batch_size=args.batch_size,
            priority=args.priority,
            consume_mode=args.consume_mode,
        )
    )

    print(json.dumps(summary, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
