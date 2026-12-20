"""
Tests for Sambear policy runtime.
"""

import pytest

from livemodels.policy.embedding import HashEmbeddingProvider
from livemodels.policy.sambear.model import SambearModelConfig
from livemodels.policy.sambear.runtime import SambearPolicy, SambearPolicyConfig


@pytest.mark.asyncio
async def test_sambear_policy_decide_returns_action() -> None:
    provider = HashEmbeddingProvider(dim=32)
    model_config = SambearModelConfig(embed_dim=32, hidden_dim=32, attention_heads=4)
    policy_config = SambearPolicyConfig(num_streams=2)
    policy = SambearPolicy(
        embedding_provider=provider,
        model_config=model_config,
        policy_config=policy_config,
    )

    decision = await policy.decide(
        [
            {"role": "user", "content": "What is LiveModels?"},
            {"role": "assistant", "content": "It is a continuous learning system."},
        ]
    )

    assert decision.action in {"speak", "think", "wait", "clarify"}
    assert "policy_confidence" in decision.metadata
