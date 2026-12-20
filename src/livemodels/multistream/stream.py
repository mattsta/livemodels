"""
Stream profile definitions for multi-stream inference.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StreamProfile:
    """Configuration for a single response stream."""

    name: str
    lora_path: str | None = None
    prompt_prefix: str = ""
    prompt_suffix: str = ""
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    weight: float = 1.0
    enabled: bool = True
