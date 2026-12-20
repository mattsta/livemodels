"""
Tests for policy inference engine wrapper.
"""

import pytest

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.inference.policy_engine import PolicyInferenceEngine
from livemodels.policy.base import PolicyDecision, PolicyEngine


class DummyEngine(InferenceEngine):
    def __init__(self) -> None:
        self.current = None

    async def generate(self, messages, config=None) -> GenerationResult:
        return GenerationResult(
            content="ok",
            finish_reason="stop",
            tokens_used=1,
            latency_ms=0.0,
            metadata={},
        )

    async def generate_stream(self, messages, config=None):
        yield "ok"

    async def load_lora(self, lora_path: str) -> None:
        self.current = lora_path

    async def unload_lora(self) -> None:
        self.current = None

    @property
    def current_lora(self):
        return self.current

    async def close(self) -> None:
        return None


class ClarifyPolicy(PolicyEngine):
    async def decide(self, messages):
        return PolicyDecision(
            action="clarify", confidence=0.1, metadata={"policy_action": "clarify"}
        )


class FailingPolicy(PolicyEngine):
    async def decide(self, messages):
        raise RuntimeError("policy backend unavailable")


@pytest.mark.asyncio
async def test_policy_engine_clarify() -> None:
    engine = PolicyInferenceEngine(
        base_engine=DummyEngine(),
        policy=ClarifyPolicy(),
        mode="full",
        clarify_response="Need more details.",
        max_think_steps=0,
        internal_max_tokens=4,
        internal_prompt="Think.",
    )

    result = await engine.generate([{"role": "user", "content": "Hi"}], GenerationConfig())
    assert result.content == "Need more details."
    assert "policy" in result.metadata


@pytest.mark.asyncio
async def test_policy_engine_compat_passthrough() -> None:
    engine = PolicyInferenceEngine(
        base_engine=DummyEngine(),
        policy=ClarifyPolicy(),
        mode="compat",
        clarify_response="Need more details.",
        max_think_steps=0,
        internal_max_tokens=4,
        internal_prompt="Think.",
    )

    result = await engine.generate([{"role": "user", "content": "Hi"}], GenerationConfig())
    assert result.content == "ok"
    assert result.metadata["policy"]["policy_action"] == "clarify"


@pytest.mark.asyncio
async def test_policy_engine_falls_back_when_policy_decision_fails() -> None:
    engine = PolicyInferenceEngine(
        base_engine=DummyEngine(),
        policy=FailingPolicy(),
        mode="full",
        clarify_response="Need more details.",
        max_think_steps=0,
        internal_max_tokens=4,
        internal_prompt="Think.",
    )

    result = await engine.generate([{"role": "user", "content": "Hi"}], GenerationConfig())
    assert result.content == "ok"
    assert result.metadata["policy"]["policy_fallback"] is True
    assert "policy backend unavailable" in str(result.metadata["policy"]["policy_error"])


@pytest.mark.asyncio
async def test_policy_engine_stream_falls_back_when_policy_decision_fails() -> None:
    engine = PolicyInferenceEngine(
        base_engine=DummyEngine(),
        policy=FailingPolicy(),
        mode="full",
        clarify_response="Need more details.",
        max_think_steps=0,
        internal_max_tokens=4,
        internal_prompt="Think.",
    )

    chunks: list[str] = []
    sink: dict = {}
    async for chunk in engine.generate_stream(
        [{"role": "user", "content": "Hi"}],
        GenerationConfig(metadata_sink=sink),
    ):
        chunks.append(chunk)

    assert chunks == ["ok"]
    # Metadata is delivered per request (no shared engine attributes).
    assert sink["policy"]["policy_fallback"] is True
    assert not hasattr(engine, "last_policy_metadata")
