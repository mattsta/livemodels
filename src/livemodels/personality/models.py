"""
Personality data model.

A "personality" is intentionally simple: it is primarily a system prompt and
optional generation overrides. More complex routing (multi-LoRA selection,
bandits, multi-tenant policy) should build on this abstraction rather than
embedding ad-hoc logic into the chat/server paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GenerationOverrides:
    """Optional per-personality generation parameter overrides."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    stop_sequences: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Personality:
    """
    A named system-prompt package.

    Attributes:
        name: Stable identifier (used in CLI/config/metadata)
        description: Human-readable intent and usage
        system_prompt: The system message content (empty means "no system prompt")
        generation: Optional generation overrides
    """

    name: str
    description: str = ""
    system_prompt: str = ""
    generation: GenerationOverrides = field(default_factory=GenerationOverrides)
