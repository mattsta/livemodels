"""
Build training components from :class:`~livemodels.config.Config`.

These helpers are the single translation layer from user configuration to the
objects the CLI, background worker and API use, so the same config always
produces the same behaviour regardless of entry point.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from livemodels.config import Config
from livemodels.evaluation.evaluator import EvaluationOptions, GateThresholds
from livemodels.evaluation.smoke import SmokeThresholds
from livemodels.modeling import ModelLoadOptions
from livemodels.training.filters import (
    DeduplicationFilter,
    FeedbackFilter,
    FilterPipeline,
    LengthFilter,
    PolicySignalFilter,
    QualityFilter,
)
from livemodels.training.formatter import ChatFormat, TrainingFormatter

if TYPE_CHECKING:
    from livemodels.training.lora_trainer import EvaluationPlan, LoRAConfig, TrainingConfig


def load_options(config: Config, *, for_training: bool = False) -> ModelLoadOptions:
    """Model loading options (quantization only applies to training)."""
    return ModelLoadOptions(
        device=config.model.device,
        dtype=config.model.dtype,
        quantization=config.training.quantization if for_training else "none",
        trust_remote_code=config.model.trust_remote_code,
    )


def chat_format(config: Config) -> ChatFormat:
    return ChatFormat(config.training.chat_format)


def formatter(config: Config) -> TrainingFormatter:
    return TrainingFormatter(
        format=chat_format(config), max_context_turns=config.training.max_context_turns
    )


def lora_config(config: Config, *, rank: int | None = None) -> LoRAConfig:
    from livemodels.training.lora_trainer import LoRAConfig

    r = rank or config.training.lora_rank
    alpha = config.training.lora_alpha if rank is None else rank * 2
    return LoRAConfig(
        rank=r,
        alpha=alpha,
        dropout=config.training.lora_dropout,
        target_modules=list(config.training.target_modules),
    )


def training_config(config: Config, **overrides: Any) -> TrainingConfig:
    from livemodels.training.lora_trainer import TrainingConfig

    t = config.training
    values: dict[str, Any] = {
        "batch_size": t.batch_size,
        "gradient_accumulation_steps": t.gradient_accumulation_steps,
        "learning_rate": t.learning_rate,
        "epochs": t.epochs,
        "warmup_ratio": t.warmup_ratio,
        "max_seq_length": t.max_seq_length,
        "precision": t.precision,
        "seed": t.seed,
        "gradient_checkpointing": t.gradient_checkpointing,
    }
    values.update({k: v for k, v in overrides.items() if v is not None})
    return TrainingConfig(**values)


def evaluation_options(config: Config) -> EvaluationOptions:
    e = config.evaluation
    return EvaluationOptions(
        batch_size=e.batch_size,
        max_length=e.max_length,
        smoke_sample_size=e.smoke_sample_size,
        smoke=SmokeThresholds(
            max_new_tokens=e.smoke_max_new_tokens,
            min_chars=e.smoke_min_chars,
            max_empty_ratio=e.smoke_max_empty_ratio,
            max_echo_ratio=e.smoke_max_echo_ratio,
        ),
        gate=GateThresholds(
            max_holdout_regression=e.max_holdout_regression,
            min_holdout_examples=e.min_holdout_examples,
            max_anchor_regression=e.max_anchor_regression,
            require_smoke=e.require_smoke,
        ),
    )


def evaluation_plan(
    config: Config, *, baseline_lora: Path | None = None, enabled: bool | None = None
) -> EvaluationPlan:
    from livemodels.training.lora_trainer import EvaluationPlan

    e = config.evaluation
    return EvaluationPlan(
        enabled=e.enabled if enabled is None else enabled,
        holdout_fraction=e.holdout_fraction,
        min_examples_for_holdout=e.min_examples_for_holdout,
        anchors=e.anchors,
        baseline_lora=baseline_lora,
        options=evaluation_options(config),
    )


def filter_pipeline(
    config: Config,
    *,
    engine: Any = None,
    allow_corrections: bool = True,
) -> FilterPipeline:
    """Quality filters from config (plus any configured filter plugins)."""
    f = config.filter
    filters: list[QualityFilter] = [
        LengthFilter(min_length=f.min_message_length, max_length=f.max_message_length)
    ]
    if f.enable_deduplication:
        filters.append(DeduplicationFilter(similarity_threshold=f.deduplication_threshold))
    if f.require_positive_feedback:
        filters.append(FeedbackFilter(require_positive=True, allow_corrections=allow_corrections))
    if f.policy_min_confidence is not None or f.policy_blocked_actions:
        filters.append(
            PolicySignalFilter(
                min_confidence=f.policy_min_confidence,
                blocked_actions=f.policy_blocked_actions,
            )
        )
    if config.extensions.quality_filters:
        from livemodels.extensions.runtime import load_validated_extension_instance

        for spec in config.extensions.quality_filters:
            plugin, _, _ = load_validated_extension_instance(
                contract_name="quality_filter",
                spec=spec,
                default_version=config.extensions.quality_filter_version,
                auto_discover_entry_points=config.extensions.auto_discover_entry_points,
                constructor_kwargs={
                    "config": config,
                    "engine": engine,
                    "base_filters": tuple(filters),
                },
            )
            filters.append(cast(QualityFilter, plugin))
    return FilterPipeline(filters)
