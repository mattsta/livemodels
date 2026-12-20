"""Apply user feedback on a reply to every experiment that produced it."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from livemodels.core.conversation import Conversation, Message
from livemodels.experiments.variant import StateStore, build_experiment

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentKeys:
    """Conversation-metadata keys that describe one experiment namespace."""

    namespace: str
    experiment: str
    variant: str
    variants: str
    strategy: str


EXPERIMENT_NAMESPACES = (
    ExperimentKeys(
        "personality",
        "persona_experiment",
        "persona",
        "persona_variants",
        "persona_experiment_strategy",
    ),
    ExperimentKeys("lora", "lora_experiment", "lora", "lora_variants", "lora_experiment_strategy"),
)


def feedback_reward(message: Message) -> float | None:
    if message.feedback == "positive":
        return 1.0
    if message.feedback == "negative":
        return 0.0
    return None


async def record_experiment_feedback(
    conversation: Conversation, message: Message, store: StateStore | None
) -> list[str]:
    """
    Update experiment state for ``message``'s feedback.

    Only assistant messages with explicit positive/negative feedback count.
    Updates are idempotent per message id, so retries and repeated ``!good``
    don't inflate counts, and changing a rating replaces the old observation.
    Returns the namespaces updated.
    """
    reward = feedback_reward(message)
    if store is None or reward is None or message.role != "assistant":
        return []
    meta = conversation.metadata or {}
    updated: list[str] = []
    for keys in EXPERIMENT_NAMESPACES:
        experiment_id = meta.get(keys.experiment)
        variant = meta.get(keys.variant)
        variants = meta.get(keys.variants)
        if not (experiment_id and variant and isinstance(variants, list) and len(variants) >= 2):
            continue
        try:
            experiment = build_experiment(
                namespace=keys.namespace,
                experiment_id=str(experiment_id),
                variants=[str(v) for v in variants],
                strategy=str(meta.get(keys.strategy) or "bandit"),
                store=store,
            )
            if await experiment.update(str(variant), reward, event_id=message.id):
                updated.append(keys.namespace)
        except ValueError as exc:
            log.warning("experiment feedback not recorded for %s: %s", keys.namespace, exc)
    return updated
