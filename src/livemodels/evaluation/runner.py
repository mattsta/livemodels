"""Evaluate adapters on disk (used by ``livemodels eval`` and the API)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from livemodels.evaluation.evaluator import (
    BASE,
    HOLDOUT_FILENAME,
    AdapterEvaluator,
    EvaluationOptions,
    EvaluationReport,
    load_anchor_examples,
    read_examples_jsonl,
)
from livemodels.inference.lora_manager import adapter_base_model, validate_adapter_dir
from livemodels.modeling import (
    ModelLoadOptions,
    load_causal_lm,
    load_tokenizer,
    module_device,
    resolve_training_precision,
)
from livemodels.torch_device import empty_torch_cache
from livemodels.training.formatter import ChatFormat, TrainingExample

log = logging.getLogger(__name__)


def default_eval_examples(adapter: Path) -> list[TrainingExample]:
    """The held-out set saved next to an adapter at training time (if any)."""
    path = adapter / HOLDOUT_FILENAME
    return read_examples_jsonl(path, source_tag="holdout") if path.exists() else []


def evaluate_adapter(
    adapter: Path,
    *,
    examples: Sequence[TrainingExample],
    baseline: Path | None = None,
    base_model: str | None = None,
    anchors: str | None = "builtin",
    chat_format: ChatFormat | None = ChatFormat.AUTO,
    load_options: ModelLoadOptions | None = None,
    options: EvaluationOptions | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvaluationReport:
    """
    Load the base model once, attach ``adapter`` (and optionally ``baseline``),
    and run held-out, anchor and smoke evaluation.

    Loss is computed in the training precision (fp32 on CPU/MPS) for accuracy.
    """
    from peft import PeftModel

    validate_adapter_dir(adapter)
    if baseline is not None:
        validate_adapter_dir(baseline)
    opts = load_options or ModelLoadOptions()
    model_id = base_model or adapter_base_model(adapter)
    if not model_id:
        raise ValueError(f"Cannot determine base model for {adapter}; pass --model explicitly")
    precision = resolve_training_precision("auto", opts.device)
    tokenizer = load_tokenizer(model_id, trust_remote_code=opts.trust_remote_code)
    model = load_causal_lm(
        model_id,
        device=opts.device,
        dtype=precision.load_dtype,
        trust_remote_code=opts.trust_remote_code,
    )
    try:
        device = module_device(model)
        peft_model = PeftModel.from_pretrained(
            model, str(adapter), adapter_name="candidate", torch_device=device
        )
        baseline_name = BASE
        if baseline is not None:
            peft_model.load_adapter(str(baseline), adapter_name="baseline", torch_device=device)
            baseline_name = "baseline"
        peft_model.set_adapter("candidate")
        evaluator = AdapterEvaluator(
            peft_model, tokenizer, chat_format=chat_format, options=options
        )
        report = evaluator.evaluate(
            candidate="candidate",
            baseline=baseline_name,
            holdout=list(examples),
            anchors=load_anchor_examples(anchors),
            metadata={
                "adapter": str(adapter),
                "baseline_adapter": str(baseline) if baseline else None,
                "base_model": model_id,
                "precision": precision.describe(),
                **(metadata or {}),
            },
        )
        return report
    finally:
        del model
        empty_torch_cache()
