"""
Tests for multi-stream inference engine.
"""

import pytest

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.inference.multistream_engine import MultiStreamInferenceEngine
from livemodels.multistream.diversity import DiversityConfig, build_diversity_scorer
from livemodels.multistream.orchestrator import MultiStreamOrchestrator
from livemodels.multistream.registry import StreamRegistry
from livemodels.multistream.stream import StreamProfile
from livemodels.multistream.workspace import DefaultWorkspaceAggregator


class DummyEngine(InferenceEngine):
    async def generate(self, messages, config=None) -> GenerationResult:
        config = config or GenerationConfig()
        content = f"{config.lora_path or 'base'}:{messages[-1]['content']}"
        return GenerationResult(
            content=content,
            finish_reason="stop",
            tokens_used=1,
            latency_ms=0.0,
            metadata={},
        )

    async def generate_stream(self, messages, config=None):
        yield "stream"

    async def load_lora(self, lora_path: str) -> None:
        return None

    async def unload_lora(self) -> None:
        return None

    @property
    def current_lora(self):
        return None

    async def close(self) -> None:
        return None


class FailingOrchestrator:
    async def generate(self, messages, config=None):
        raise RuntimeError("orchestrator failed")


@pytest.mark.asyncio
async def test_multistream_engine_metadata() -> None:
    profiles = [
        StreamProfile(name="s1", lora_path="lora-a"),
        StreamProfile(name="s2", lora_path="lora-b"),
    ]
    registry = StreamRegistry.from_profiles(profiles)
    diversity = build_diversity_scorer(DiversityConfig())
    aggregator = DefaultWorkspaceAggregator(diversity_weight=0.5)
    orchestrator = MultiStreamOrchestrator(
        engine=DummyEngine(),
        registry=registry,
        diversity_scorer=diversity,
        aggregator=aggregator,
        max_streams=2,
    )
    engine = MultiStreamInferenceEngine(orchestrator, DummyEngine())

    result = await engine.generate([{"role": "user", "content": "hello"}], GenerationConfig())
    assert "multistream" in result.metadata
    assert result.metadata["multistream"]["selected_stream"] in {"s1", "s2"}


@pytest.mark.asyncio
async def test_multistream_engine_falls_back_to_base_on_orchestrator_error() -> None:
    engine = MultiStreamInferenceEngine(FailingOrchestrator(), DummyEngine())

    result = await engine.generate([{"role": "user", "content": "hello"}], GenerationConfig())
    assert result.content.startswith("base:")
    assert "multistream" in result.metadata
    assert result.metadata["multistream"]["fallback"] is True
    assert result.metadata["multistream"]["selected_stream"] == "fallback_base"


@pytest.mark.asyncio
async def test_multistream_stream_uses_fallback_result_on_orchestrator_error() -> None:
    engine = MultiStreamInferenceEngine(FailingOrchestrator(), DummyEngine())
    chunks = [
        chunk async for chunk in engine.generate_stream([{"role": "user", "content": "hello"}])
    ]
    assert chunks == ["base:hello"]
