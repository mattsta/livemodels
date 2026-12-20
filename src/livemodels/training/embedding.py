"""
Embedding backends and similarity scoring for preference pairing.

Provides lightweight hash-based embeddings by default and optional
Transformer or SentenceTransformer backends when available.
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass


class _LRU(OrderedDict[str, list[float]]):
    """Bounded LRU dict so long-running servers don't accumulate embeddings forever."""

    def __init__(self, maxsize: int = 10_000) -> None:
        super().__init__()
        self.maxsize = maxsize

    def get(self, key: str, default: list[float] | None = None) -> list[float] | None:  # type: ignore[override]
        if key in self:
            self.move_to_end(key)
            return self[key]
        return default

    def __setitem__(self, key: str, value: list[float]) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.maxsize:
            self.popitem(last=False)


class Embedder(ABC):
    """Interface for embedding backends."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts into vectors."""
        pass


class HashingEmbedder(Embedder):
    """Lightweight hashing-based embedder (offline, deterministic)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = re.findall(r"\b\w+\b", text.lower())

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[idx] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]

        return vector


class TransformerEmbedder(Embedder):
    """Embedding backend using a local transformer model."""

    def __init__(self, model_path: str, device: str = "cpu"):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "transformers backend requires 'torch' and 'transformers' to be installed"
            ) from exc

        self.model_path = model_path
        self.device = device
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModel.from_pretrained(model_path)
        self._model.to(self.device)
        self._model.eval()

    def embed(self, texts: list[str]) -> list[list[float]]:
        torch = self._torch
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        hidden = outputs.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        masked = hidden * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts

        vectors: list[list[float]] = pooled.detach().cpu().tolist()
        return vectors


class SentenceTransformerEmbedder(Embedder):
    """Embedding backend using sentence-transformers if installed."""

    def __init__(self, model_path: str):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("sentence-transformers is not installed") from exc

        self._model = SentenceTransformer(model_path)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        result: list[list[float]] = vectors.tolist()
        return result


class SimilarityScorer(ABC):
    """Interface for prompt similarity scoring."""

    @abstractmethod
    def score(self, left: str, right: str) -> float:
        """Compute similarity score between two prompts."""
        pass


class SequenceSimilarity(SimilarityScorer):
    """String-based similarity fallback."""

    def score(self, left: str, right: str) -> float:
        from difflib import SequenceMatcher

        return SequenceMatcher(None, left, right).ratio()


class EmbeddingSimilarity(SimilarityScorer):
    """Cosine similarity using embedding vectors."""

    def __init__(self, embedder: Embedder, cache_size: int = 10_000):
        self.embedder = embedder
        self._cache = _LRU(cache_size)

    def preload_texts(self, texts: list[str]) -> None:
        """
        Batch-embed a set of texts and populate the cache.

        This is a throughput optimization for workflows that will compute many
        similarities over a fixed pool of prompts (selection, preference review).
        """
        if not texts:
            return

        missing: list[str] = []
        seen: set[str] = set()
        for text in texts:
            if text in self._cache or text in seen:
                continue
            seen.add(text)
            missing.append(text)

        if not missing:
            return

        vectors = self.embedder.embed(missing)
        if len(vectors) != len(missing):
            raise ValueError(f"Embedder returned {len(vectors)} vectors for {len(missing)} texts")
        for text, vector in zip(missing, vectors, strict=False):
            self._cache[text] = vector

    def score(self, left: str, right: str) -> float:
        left_vec = self._get_embedding(left)
        right_vec = self._get_embedding(right)
        return self._cosine(left_vec, right_vec)

    def _get_embedding(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self.embedder.embed([text])[0]
        self._cache[text] = vec
        return vec

    def _cosine(self, left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right, strict=False))
        norm_left = math.sqrt(sum(a * a for a in left))
        norm_right = math.sqrt(sum(b * b for b in right))
        if norm_left == 0.0 or norm_right == 0.0:
            return 0.0
        return dot / (norm_left * norm_right)


@dataclass
class SimilarityConfig:
    """Configuration for similarity backend selection."""

    backend: str = "hash"  # hash/sequence/transformers/sentence_transformers
    model_path: str | None = None
    embedding_dim: int = 256
    device: str = "cpu"


def create_similarity_scorer(config: SimilarityConfig) -> SimilarityScorer:
    """Create a similarity scorer based on configuration."""
    backend = config.backend
    if backend == "sequence":
        return SequenceSimilarity()
    if backend == "hash":
        return EmbeddingSimilarity(HashingEmbedder(dim=config.embedding_dim))
    if backend == "transformers":
        if not config.model_path:
            raise ValueError("Embedding model path required for transformers backend")
        return EmbeddingSimilarity(
            TransformerEmbedder(model_path=config.model_path, device=config.device)
        )
    if backend == "sentence_transformers":
        if not config.model_path:
            raise ValueError("Embedding model path required for sentence_transformers")
        return EmbeddingSimilarity(SentenceTransformerEmbedder(model_path=config.model_path))

    raise ValueError(f"Unsupported similarity backend: {backend}")
