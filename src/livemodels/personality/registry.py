"""
Personality registry.

Provides:
- a small set of built-in personalities
- optional loading of additional personalities from YAML
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livemodels.personality.models import GenerationOverrides, Personality


def _default_personalities() -> dict[str, Personality]:
    return {
        "default": Personality(
            name="default",
            description="No explicit system prompt; model behaves normally.",
            system_prompt="",
        ),
        "concise": Personality(
            name="concise",
            description="Short, direct answers with minimal fluff.",
            system_prompt=(
                "You are an assistant that is concise, practical, and concrete. "
                "Prefer short answers unless the user explicitly asks for depth."
            ),
        ),
        "thorough": Personality(
            name="thorough",
            description="Detailed, careful explanations with reasoning and caveats when needed.",
            system_prompt=(
                "You are an assistant that is thorough, methodical, and explicit. "
                "Explain assumptions, edge cases, and tradeoffs. Use examples."
            ),
        ),
        "socratic": Personality(
            name="socratic",
            description="Guides the user by asking clarifying questions and leading them to solutions.",
            system_prompt=(
                "You are an assistant that teaches using the Socratic method. "
                "Ask clarifying questions and guide the user step-by-step."
            ),
        ),
    }


def _parse_generation_overrides(raw: Any) -> GenerationOverrides:
    if not isinstance(raw, dict):
        return GenerationOverrides()
    return GenerationOverrides(
        temperature=raw.get("temperature"),
        top_p=raw.get("top_p"),
        top_k=raw.get("top_k"),
        max_tokens=raw.get("max_tokens"),
        stop_sequences=list(raw.get("stop_sequences") or []),
    )


def _parse_personality(raw: Any) -> Personality | None:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    description = str(raw.get("description") or "")
    system_prompt = str(raw.get("system_prompt") or "")
    generation = _parse_generation_overrides(raw.get("generation"))
    return Personality(
        name=name,
        description=description,
        system_prompt=system_prompt,
        generation=generation,
    )


@dataclass
class PersonalityRegistry:
    """In-memory registry of personalities."""

    personalities: dict[str, Personality]

    @classmethod
    def builtins(cls) -> PersonalityRegistry:
        return cls(personalities=_default_personalities())

    @classmethod
    def from_yaml(cls, path: Path) -> PersonalityRegistry:
        """
        Load personalities from YAML.

        Supported formats:
        1) list at root:
           - name: concise
             system_prompt: ...
        2) dict with key 'personalities':
           personalities:
             - name: ...
        """
        import yaml

        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "personalities" in payload:
            payload = payload.get("personalities")

        if not isinstance(payload, list):
            raise ValueError("Personality YAML must be a list or {personalities: [...]}")

        personalities: dict[str, Personality] = {}
        for item in payload:
            personality = _parse_personality(item)
            if personality:
                personalities[personality.name] = personality
        return cls(personalities=personalities)

    def merged(self, other: PersonalityRegistry) -> PersonalityRegistry:
        merged = dict(self.personalities)
        merged.update(other.personalities)
        return PersonalityRegistry(personalities=merged)

    def list_names(self) -> list[str]:
        return sorted(self.personalities.keys())

    def get(self, name: str) -> Personality:
        key = (name or "").strip()
        if key not in self.personalities:
            raise KeyError(f"Unknown personality: {name}")
        return self.personalities[key]
