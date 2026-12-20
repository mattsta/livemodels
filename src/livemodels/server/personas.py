"""
Server-side personality selection and application helpers.

These helpers keep `api.py` focused on HTTP concerns while concentrating the
"persona experiment" and system-prompt injection logic in a small, testable,
dependency-light module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from livemodels.core.conversation import Conversation, Message
from livemodels.experiments.variant import StateStore, build_experiment
from livemodels.personality.models import Personality
from livemodels.personality.registry import PersonalityRegistry

log = logging.getLogger(__name__)

PersonaApplyMode = Literal["if_missing_system", "never", "always_prepend"]
ExperimentStrategy = Literal["bandit", "split"]


@dataclass(frozen=True)
class PersonaSelection:
    personality: Personality
    experiment_id: str | None = None
    variants: list[str] | None = None
    experiment_strategy: ExperimentStrategy | None = None


def load_personality_registry(persona_file: Path | None) -> PersonalityRegistry:
    registry = PersonalityRegistry.builtins()
    if persona_file:
        registry = registry.merged(PersonalityRegistry.from_yaml(persona_file))
    return registry


async def select_persona(
    *,
    conversation: Conversation,
    registry: PersonalityRegistry,
    persona: str | None,
    persona_experiment: str | None,
    persona_variants: list[str] | None,
    persona_experiment_strategy: ExperimentStrategy = "bandit",
    persona_experiment_key: str | None = None,
    state_store: StateStore | None,
) -> PersonaSelection:
    """
    Select a personality for a conversation.

    Priority:
    1) Persisted conversation metadata ("persona"/"personality")
    2) persona_experiment (choose variant via Thompson sampling)
    3) explicit persona
    4) default
    """
    meta = conversation.metadata or {}
    persisted = meta.get("persona") or meta.get("personality")
    if persisted:
        try:
            return PersonaSelection(personality=registry.get(str(persisted)))
        except KeyError:
            # Registry changed since this conversation started (e.g. persona file
            # removed): fall back rather than failing every later request.
            log.warning("persona %r no longer registered; using default", persisted)
            return PersonaSelection(personality=registry.get("default"))

    if persona_experiment:
        variants = [str(v).strip() for v in (persona_variants or []) if str(v).strip()]
        if len(variants) < 2:
            raise ValueError("persona_experiment requires at least two persona_variants")
        if state_store is None:
            raise ValueError("persona_experiment requires server state storage")

        for name in variants:
            registry.get(name)  # validate before persisting any state
        strategy: ExperimentStrategy = persona_experiment_strategy or "bandit"
        experiment = build_experiment(
            namespace="personality",
            experiment_id=str(persona_experiment),
            variants=variants,
            strategy=strategy,
            store=state_store,
        )
        chosen = await experiment.select_variant(str(persona_experiment_key or conversation.id))
        personality = registry.get(chosen)
        return PersonaSelection(
            personality=personality,
            experiment_id=str(persona_experiment),
            variants=variants,
            experiment_strategy=strategy,
        )

    if persona:
        personality = registry.get(str(persona).strip())
        return PersonaSelection(personality=personality)

    return PersonaSelection(personality=registry.get("default"))


def apply_persona_to_messages(
    messages: list[dict[str, str]],
    *,
    personality: Personality,
    apply_mode: PersonaApplyMode = "if_missing_system",
) -> tuple[list[dict[str, str]], bool]:
    """
    Apply a personality system prompt to an OpenAI-style message list.

    Returns:
        (messages, injected_system_prompt)
    """
    if not personality.system_prompt or apply_mode == "never":
        return messages, False

    has_system = bool(messages) and messages[0].get("role") == "system"
    if apply_mode == "if_missing_system" and has_system:
        return messages, False

    injected = {"role": "system", "content": personality.system_prompt}
    return [injected, *messages], True


def ensure_conversation_system_prompt(
    conversation: Conversation,
    *,
    personality: Personality,
    apply_mode: PersonaApplyMode = "if_missing_system",
) -> bool:
    """Ensure the conversation begins with the personality system prompt."""
    if not personality.system_prompt or apply_mode == "never":
        return False

    has_system = bool(conversation.messages) and conversation.messages[0].role == "system"
    if apply_mode == "if_missing_system" and has_system:
        return False

    conversation.messages.insert(0, Message(role="system", content=personality.system_prompt))
    return True


def persist_persona_metadata(
    conversation: Conversation,
    *,
    selection: PersonaSelection,
) -> None:
    """
    Persist selected persona/experiment into conversation metadata.

    This makes routing auditable and allows downstream training/eval pipelines
    to segment by persona or experiment.
    """
    conversation.metadata = conversation.metadata or {}
    conversation.metadata["persona"] = selection.personality.name
    if selection.experiment_id:
        conversation.metadata["persona_experiment"] = selection.experiment_id
    if selection.variants:
        conversation.metadata["persona_variants"] = list(selection.variants)
    if selection.experiment_strategy:
        conversation.metadata["persona_experiment_strategy"] = selection.experiment_strategy


def coerce_stop_sequences(value: Any) -> list[str]:
    """Accept OpenAI-style `stop` as string or list and return a clean list."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    stops: list[str] = []
    for item in value:
        text = str(item)
        if text:
            stops.append(text)
    return stops
