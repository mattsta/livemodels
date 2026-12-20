"""
Simplified Sambear-inspired policy model.

Implements a trainable sampler that predicts decision logits and per-stream
sampling parameters from stream embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SambearModelConfig:
    embed_dim: int = 256
    hidden_dim: int = 256
    attention_heads: int = 4
    decision_hidden_dim: int = 128
    temperature_range: tuple[float, float] = (0.5, 1.5)
    top_p_range: tuple[float, float] = (0.8, 0.95)


class ConsciousSampler(nn.Module):
    """Minimal trainable policy model inspired by Sambear."""

    def __init__(self, config: SambearModelConfig, num_actions: int = 4) -> None:
        super().__init__()
        self.config = config

        self.input_proj = nn.Linear(config.embed_dim, config.hidden_dim)
        self.stream_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.attention_heads,
            batch_first=True,
        )

        self.decision_mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.decision_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.decision_hidden_dim, num_actions),
        )
        self.confidence_head = nn.Linear(config.hidden_dim, 1)
        self.temperature_head = nn.Linear(config.hidden_dim, 1)
        self.top_p_head = nn.Linear(config.hidden_dim, 1)

    def forward(self, stream_embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            stream_embeddings: Tensor of shape (batch, streams, embed_dim)
        """
        projected = self.input_proj(stream_embeddings)
        attended, _ = self.stream_attention(projected, projected, projected)
        pooled = attended.mean(dim=1)

        decision_logits = self.decision_mlp(pooled)
        confidence = torch.sigmoid(self.confidence_head(attended)).squeeze(-1)

        temp_raw = torch.sigmoid(self.temperature_head(attended)).squeeze(-1)
        top_p_raw = torch.sigmoid(self.top_p_head(attended)).squeeze(-1)
        min_temp, max_temp = self.config.temperature_range
        min_top_p, max_top_p = self.config.top_p_range
        temperature = min_temp + (max_temp - min_temp) * temp_raw
        top_p = min_top_p + (max_top_p - min_top_p) * top_p_raw

        return {
            "decision_logits": decision_logits,
            "stream_confidence": confidence,
            "stream_temperature": temperature,
            "stream_top_p": top_p,
        }
