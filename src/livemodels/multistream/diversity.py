"""
Diversity scoring for multi-stream outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from livemodels.training.embedding import Embedder, EmbeddingSimilarity, HashingEmbedder


@dataclass
class DiversityConfig:
    backend: str = "hash"
    embedding_dim: int = 256
    embedding_model: str | None = None
    device: str = "cpu"


class DiversityScorer:
    """Compute diversity scores between candidate responses."""

    def __init__(self, embedder: Embedder) -> None:
        self.similarity = EmbeddingSimilarity(embedder)

    def pairwise_similarity(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.similarity.preload_texts(texts)
        scores: list[list[float]] = []
        for left in texts:
            row = []
            for right in texts:
                row.append(self.similarity.score(left, right))
            scores.append(row)
        return scores

    def diversity_scores(self, texts: list[str]) -> list[float]:
        scores = self.pairwise_similarity(texts)
        if not scores:
            return []
        diversity: list[float] = []
        for i, row in enumerate(scores):
            if len(row) <= 1:
                diversity.append(1.0)
                continue
            avg_sim = sum(row[j] for j in range(len(row)) if j != i) / (len(row) - 1)
            diversity.append(1.0 - avg_sim)
        return diversity


def build_diversity_scorer(config: DiversityConfig) -> DiversityScorer:
    embedder: Embedder
    if config.backend == "hash":
        embedder = HashingEmbedder(dim=config.embedding_dim)
    elif config.backend == "transformers":
        from livemodels.training.embedding import TransformerEmbedder

        if not config.embedding_model:
            raise ValueError("embedding_model is required for transformers backend")
        embedder = TransformerEmbedder(
            model_path=config.embedding_model,
            device=config.device,
        )
    else:
        raise ValueError(f"Unsupported diversity backend: {config.backend}")

    return DiversityScorer(embedder)
