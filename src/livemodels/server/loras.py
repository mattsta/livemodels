"""
Server-side LoRA selection helpers.

This module keeps LoRA experiment/routing logic out of `api.py` so the HTTP
layer stays readable and testable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from livemodels.core.conversation import Conversation
from livemodels.experiments.variant import StateStore, build_experiment
from livemodels.lora.models import LoRAVariant
from livemodels.lora.registry import LoRARegistry
from livemodels.server.personas import ExperimentStrategy

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoRASelection:
    variant: LoRAVariant | None
    experiment_id: str | None = None
    variants: list[str] | None = None
    experiment_strategy: ExperimentStrategy | None = None


def load_lora_registry(lora_file: Path | None) -> LoRARegistry:
    if not lora_file:
        return LoRARegistry.empty()
    return LoRARegistry.from_yaml(lora_file)


async def select_lora(
    *,
    conversation: Conversation,
    registry: LoRARegistry,
    lora: str | None,
    lora_experiment: str | None,
    lora_variants: list[str] | None,
    lora_experiment_strategy: ExperimentStrategy = "bandit",
    lora_experiment_key: str | None = None,
    state_store: StateStore | None,
) -> LoRASelection:
    """
    Select a LoRA variant for a conversation.

    Priority:
    1) Persisted conversation metadata ("lora"/"lora_variant")
    2) lora_experiment (choose variant via Thompson sampling)
    3) explicit lora (variant name)
    4) None (use engine default / base model)
    """
    meta = conversation.metadata or {}
    persisted = meta.get("lora") or meta.get("lora_variant")
    if persisted:
        try:
            return LoRASelection(variant=registry.get(str(persisted)))
        except KeyError:
            log.warning("LoRA variant %r no longer registered; using default adapter", persisted)
            return LoRASelection(variant=None)

    if lora_experiment:
        variants = [str(v).strip() for v in (lora_variants or []) if str(v).strip()]
        if len(variants) < 2:
            raise ValueError("lora_experiment requires at least two lora_variants")
        if state_store is None:
            raise ValueError("lora_experiment requires server state storage")

        # Validate before choosing so failures are explicit.
        for name in variants:
            registry.get(name)

        strategy: ExperimentStrategy = lora_experiment_strategy or "bandit"
        experiment = build_experiment(
            namespace="lora",
            experiment_id=str(lora_experiment),
            variants=variants,
            strategy=strategy,
            store=state_store,
        )
        chosen = await experiment.select_variant(str(lora_experiment_key or conversation.id))
        variant = registry.get(chosen)
        return LoRASelection(
            variant=variant,
            experiment_id=str(lora_experiment),
            variants=variants,
            experiment_strategy=strategy,
        )

    if lora:
        variant = registry.get(str(lora).strip())
        return LoRASelection(variant=variant)

    return LoRASelection(variant=None)


def persist_lora_metadata(conversation: Conversation, *, selection: LoRASelection) -> None:
    """Persist selected LoRA choice/experiment into conversation metadata."""
    if selection.variant is None and not selection.experiment_id:
        return

    conversation.metadata = conversation.metadata or {}
    if selection.variant is not None:
        conversation.metadata["lora"] = selection.variant.name
        conversation.metadata["lora_path"] = str(selection.variant.path)
    if selection.experiment_id:
        conversation.metadata["lora_experiment"] = selection.experiment_id
    if selection.variants:
        conversation.metadata["lora_variants"] = list(selection.variants)
    if selection.experiment_strategy:
        conversation.metadata["lora_experiment_strategy"] = selection.experiment_strategy
