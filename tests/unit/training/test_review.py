"""
Tests for preference-pair review helpers (clustering).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from livemodels.training.embedding import SequenceSimilarity
from livemodels.training.review import cluster_preference_pairs


@dataclass
class _Pair:
    pair_id: str
    prompt: str
    chosen: str = ""
    rejected: str = ""
    pair_type: str = "correction"
    confidence: float = 1.0
    status: str = "pending"
    metadata: dict[str, Any] = field(default_factory=dict)


def test_cluster_preference_pairs_groups_similar_prompts() -> None:
    scorer = SequenceSimilarity()
    pairs = [
        _Pair(pair_id="p1", prompt="What is caching?", confidence=0.9),
        _Pair(pair_id="p2", prompt="What is caching in Python?", confidence=0.8),
        _Pair(pair_id="p3", prompt="Explain SQL joins.", confidence=0.95),
    ]

    clusters = cluster_preference_pairs(pairs, scorer, threshold=0.7)
    sizes = sorted(cluster.size for cluster in clusters)
    assert sizes == [1, 2]


def test_cluster_preference_pairs_calls_preload_when_available() -> None:
    class DummyScorer:
        def __init__(self) -> None:
            self.preloaded: list[str] = []

        def preload_texts(self, texts: list[str]) -> None:
            self.preloaded.extend(texts)

        def score(self, left: str, right: str) -> float:
            return 1.0 if left == right else 0.0

    scorer = DummyScorer()
    pairs = [
        _Pair(pair_id="p1", prompt="A", confidence=0.9),
        _Pair(pair_id="p2", prompt="B", confidence=0.8),
    ]

    _ = cluster_preference_pairs(pairs, scorer, threshold=0.9)
    assert scorer.preloaded == ["A", "B"]
