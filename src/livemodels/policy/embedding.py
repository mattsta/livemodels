"""
Embedding providers for policy models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from livemodels.training.embedding import HashingEmbedder, TransformerEmbedder


class EmbeddingProvider(Protocol):
    """Interface for producing embeddings from text."""

    def embed(self, texts: list[str]) -> torch.Tensor:
        """Return embeddings as a tensor of shape (batch, dim)."""


@dataclass
class EmbeddingConfig:
    backend: str = "hash"
    model_path: str | None = None
    embedding_dim: int = 256
    device: str = "cpu"


class HashEmbeddingProvider:
    """Hash-based embedding provider (deterministic, offline)."""

    def __init__(self, dim: int = 256) -> None:
        self.embedder = HashingEmbedder(dim=dim)

    def embed(self, texts: list[str]) -> torch.Tensor:
        vectors = self.embedder.embed(texts)
        return torch.tensor(vectors, dtype=torch.float32)


class TransformerEmbeddingProvider:
    """Transformer embedding provider using local model weights."""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self.embedder = TransformerEmbedder(model_path=model_path, device=device)

    def embed(self, texts: list[str]) -> torch.Tensor:
        vectors = self.embedder.embed(texts)
        return torch.tensor(vectors, dtype=torch.float32)


def build_embedding_provider(config: EmbeddingConfig) -> EmbeddingProvider:
    """Factory for embedding providers."""
    if config.backend == "hash":
        return HashEmbeddingProvider(dim=config.embedding_dim)
    if config.backend == "transformers":
        if not config.model_path:
            raise ValueError("embedding_model is required for transformers backend")
        return TransformerEmbeddingProvider(
            model_path=config.model_path,
            device=config.device,
        )
    raise ValueError(f"Unsupported embedding backend: {config.backend}")
