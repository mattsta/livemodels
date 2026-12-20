"""
Tests for embedding backends and similarity scoring.
"""

from livemodels.training.embedding import (
    Embedder,
    EmbeddingSimilarity,
    HashingEmbedder,
    SimilarityConfig,
    create_similarity_scorer,
)


def test_hashing_similarity_scores() -> None:
    """Hashing embeddings should score identical text higher."""
    scorer = EmbeddingSimilarity(HashingEmbedder(dim=64))
    same = scorer.score("hello world", "hello world")
    different = scorer.score("hello world", "completely different")

    assert same > different


def test_similarity_factory_sequence() -> None:
    """Factory returns a scorer for sequence backend."""
    scorer = create_similarity_scorer(SimilarityConfig(backend="sequence"))
    score = scorer.score("abc", "abc")
    assert score > 0.9


def test_embedding_similarity_preload_texts_batches_and_caches() -> None:
    """Preload should batch-embed missing texts and populate the cache."""

    class DummyEmbedder(Embedder):
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return [[float(len(text))] for text in texts]

    embedder = DummyEmbedder()
    scorer = EmbeddingSimilarity(embedder)

    scorer.preload_texts(["alpha", "beta", "alpha"])
    assert embedder.calls == [["alpha", "beta"]]

    # Cache hit: should not call embed again.
    _ = scorer.score("alpha", "beta")
    assert embedder.calls == [["alpha", "beta"]]
