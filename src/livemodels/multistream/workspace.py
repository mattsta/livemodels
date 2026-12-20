"""
Workspace aggregation for multi-stream responses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from livemodels.inference.engine import GenerationResult
from livemodels.multistream.stream import StreamProfile


@dataclass
class CandidateResponse:
    """Candidate response from a stream."""

    stream: StreamProfile
    result: GenerationResult
    diversity_score: float = 0.0
    score: float = 0.0


class WorkspaceAggregator(Protocol):
    """Interface for aggregating multi-stream responses."""

    def select(self, candidates: list[CandidateResponse]) -> CandidateResponse:
        """Select a candidate response."""


class DefaultWorkspaceAggregator:
    """Selects candidates based on diversity and stream weight."""

    def __init__(self, diversity_weight: float = 0.5) -> None:
        self.diversity_weight = diversity_weight

    def select(self, candidates: list[CandidateResponse]) -> CandidateResponse:
        if not candidates:
            raise ValueError("No candidates to select from")

        best = None
        best_score = float("-inf")
        for candidate in candidates:
            base = candidate.stream.weight
            candidate.score = base + self.diversity_weight * candidate.diversity_score
            if candidate.score > best_score:
                best = candidate
                best_score = candidate.score

        if best is None:
            return candidates[0]
        return best
