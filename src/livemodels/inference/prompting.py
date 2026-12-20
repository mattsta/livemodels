"""
Prompt formatting helpers shared across inference engines.

This module keeps cross-engine behavior consistent (chat templating, stop
sequence handling, streaming simulation) without forcing engines to share
implementation details or dependencies.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any


def format_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """
    Format a chat prompt for generation.

    Engines typically rely on a model-specific chat template when available,
    falling back to a simple role/content concatenation when not.
    """
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_template):
        return str(
            apply_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    prompt = ""
    for msg in messages:
        prompt += f"{msg['role']}: {msg['content']}\n"
    prompt += "assistant: "
    return prompt


def apply_stop_sequences(text: str, stop_sequences: list[str]) -> str:
    """Truncate text at the earliest stop sequence match (if any)."""
    if not text or not stop_sequences:
        return text

    stops = [stop for stop in stop_sequences if stop]
    if not stops:
        return text

    positions = [text.find(stop) for stop in stops]
    positions = [pos for pos in positions if pos != -1]
    if not positions:
        return text

    return text[: min(positions)]


async def stream_by_words(text: str) -> AsyncIterator[str]:
    """
    Simulate streaming by yielding word-sized chunks.

    Some backends do not provide true token-level streaming. This helper creates
    a consistent "good enough" UX for interactive chat and tests.
    """
    words = (text or "").split()
    for i, word in enumerate(words):
        if i < len(words) - 1:
            yield word + " "
        else:
            yield word
