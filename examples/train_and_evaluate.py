#!/usr/bin/env python3
"""
Train a LoRA adapter from JSONL data and evaluate it, using the library API.

    python examples/train_and_evaluate.py [MODEL] [DATA.jsonl]

Defaults: HuggingFaceTB/SmolLM2-135M-Instruct (fast on a laptop) and
examples/data/sample_sft.jsonl. The CLI equivalent is:

    livemodels train sft --model MODEL --data DATA.jsonl -o ./example-adapter
"""

from __future__ import annotations

import sys
from pathlib import Path

from livemodels.evaluation import EvaluationOptions, GateThresholds, read_examples_jsonl
from livemodels.training.formatter import ChatFormat
from livemodels.training.lora_trainer import EvaluationPlan, LoRAConfig, LoRATrainer, TrainingConfig

MODEL = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M-Instruct"
DATA = Path(
    sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "data" / "sample_sft.jsonl"
)


def main() -> None:
    examples = read_examples_jsonl(DATA)
    print(f"{len(examples)} examples from {DATA}")

    trainer = LoRATrainer(
        base_model_path=MODEL,
        output_dir=Path("example-adapter"),
        lora_config=LoRAConfig(rank=8, alpha=16),
        training_config=TrainingConfig(
            epochs=4,
            batch_size=4,
            gradient_accumulation_steps=1,
            learning_rate=3e-4,
            logging_steps=2,
        ),
        chat_format=ChatFormat.AUTO,  # render with the model's own chat template
    )
    result = trainer.train_sft(
        examples,
        progress_callback=lambda step, total, logs: print(
            f"step {step}/{total} {logs.get('loss', '')}"
        ),
        evaluation=EvaluationPlan(
            holdout_fraction=0.3,
            min_examples_for_holdout=5,
            anchors="builtin",
            options=EvaluationOptions(gate=GateThresholds(max_anchor_regression=0.10)),
        ),
    )
    trainer.cleanup()

    print("\nadapter:", result.output_dir)
    print(
        "metrics:",
        {
            k: result.metrics[k]
            for k in ("first_logged_loss", "last_logged_loss")
            if k in result.metrics
        },
    )
    report = result.evaluation
    if report is not None:
        print("gate:", report.summary())
        for check in report.checks:
            print(f"  {check.name:18} {check.status:5} {check.detail}")


if __name__ == "__main__":
    main()
