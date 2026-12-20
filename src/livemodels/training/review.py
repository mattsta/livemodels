"""
Preference-pair review helpers.

This module is intentionally "pure logic" (no database, no CLI). It exists to
keep the review UX fast, testable, and easy to evolve without entangling storage
or UI concerns.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from livemodels.training.embedding import SimilarityScorer


class _PairLike(Protocol):
    pair_id: str
    prompt: str
    confidence: float
    status: str
    pair_type: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class PreferencePairCluster:
    """
    A cluster of preference pairs that share similar prompts.

    Clustering exists to make human review scalable: when many pairs are near
    duplicates (or trivially the same task phrased slightly differently), you
    should be able to approve/reject them in bulk with confidence.
    """

    cluster_id: int
    representative_pair_id: str
    representative_prompt: str
    pair_ids: list[str]
    size: int
    avg_confidence: float
    status_counts: dict[str, int]
    type_counts: dict[str, int]
    tag_counts: dict[str, int]


def cluster_preference_pairs(
    pairs: Sequence[_PairLike],
    similarity_scorer: SimilarityScorer,
    *,
    threshold: float = 0.92,
) -> list[PreferencePairCluster]:
    """
    Group preference pairs by prompt similarity using a greedy online algorithm.

    Algorithm:
    - Sort by confidence descending (higher-signal items become cluster reps).
    - For each pair, assign to the most similar existing cluster rep if the
      similarity exceeds `threshold`; otherwise create a new cluster.

    This is intentionally simple: it is deterministic, dependency-free, and the
    clustering quality is "good enough" for review workflows where the user can
    still drill into a cluster when needed.
    """
    if not pairs:
        return []

    if threshold < 0 or threshold > 1:
        raise ValueError("threshold must be between 0 and 1")

    ordered = sorted(pairs, key=lambda p: (-float(p.confidence), p.pair_id))
    prompts = [pair.prompt for pair in ordered]

    preload = getattr(similarity_scorer, "preload_texts", None)
    if callable(preload):
        preload(prompts)

    clusters: list[list[_PairLike]] = []
    representatives: list[str] = []

    for pair in ordered:
        best_idx: int | None = None
        best_score = -1.0
        for idx, rep_prompt in enumerate(representatives):
            score = float(similarity_scorer.score(pair.prompt, rep_prompt))
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None or best_score < threshold:
            clusters.append([pair])
            representatives.append(pair.prompt)
            continue

        clusters[best_idx].append(pair)

    result: list[PreferencePairCluster] = []
    for cluster_id, items in enumerate(clusters, start=1):
        representative = items[0]
        confidences = [float(item.confidence) for item in items]
        status_counts = Counter(item.status for item in items)
        type_counts = Counter(item.pair_type for item in items)
        tag_counts: Counter[str] = Counter()
        for item in items:
            for tag in (item.metadata or {}).get("tags", []) or []:
                tag_counts[str(tag)] += 1

        result.append(
            PreferencePairCluster(
                cluster_id=cluster_id,
                representative_pair_id=representative.pair_id,
                representative_prompt=representative.prompt,
                pair_ids=[item.pair_id for item in items],
                size=len(items),
                avg_confidence=sum(confidences) / len(confidences) if confidences else 0.0,
                status_counts=dict(status_counts),
                type_counts=dict(type_counts),
                tag_counts=dict(tag_counts),
            )
        )

    return result
