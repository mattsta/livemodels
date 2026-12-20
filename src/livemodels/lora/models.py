"""
LoRA model metadata.

A LoRA adapter is a piece of behavior in weights. LiveModels treats LoRAs as
first-class artifacts that can be:
- trained (SFT/DPO)
- hot-swapped (runtime)
- consolidated into a base model (long-term)
- selected as a variant in online experiments (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoRAVariant:
    """A named LoRA adapter path."""

    name: str
    path: Path
    description: str = ""
