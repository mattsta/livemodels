"""
Policy interface for LiveModels inference decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

PolicyAction = Literal["speak", "think", "wait", "clarify"]


@dataclass
class PolicyDecision:
    """Result of a policy decision."""

    action: PolicyAction
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


class PolicyEngine(Protocol):
    """Interface for policy engines."""

    async def decide(self, messages: list[dict[str, str]]) -> PolicyDecision:
        """Return a decision for the current conversation context."""
