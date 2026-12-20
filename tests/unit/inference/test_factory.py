"""
Tests for inference engine factory.
"""

import sys

import pytest

from livemodels.config import Config
from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.inference.factory import create_engine
from livemodels.inference.multistream_engine import MultiStreamInferenceEngine
from livemodels.inference.policy_engine import PolicyInferenceEngine
from livemodels.inference.transformers_engine import TransformersEngine
from livemodels.policy.base import PolicyDecision


class _PluginInferenceEngine(InferenceEngine):
    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path
        self._current_lora: str | None = None

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = messages
        _ = config
        return GenerationResult(
            content="plugin",
            finish_reason="stop",
            tokens_used=1,
            latency_ms=0.0,
            metadata={"engine": "plugin"},
        )

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ):
        _ = messages
        _ = config
        if False:
            yield "plugin"  # pragma: no cover

    async def load_lora(self, lora_path: str) -> None:
        self._current_lora = lora_path

    async def unload_lora(self) -> None:
        self._current_lora = None

    @property
    def current_lora(self) -> str | None:
        return self._current_lora

    async def close(self) -> None:
        return None


class _PluginPolicyEngine:
    def __init__(self, base_engine: InferenceEngine | None = None) -> None:
        self.base_engine = base_engine

    async def decide(self, messages: list[dict[str, str]]) -> PolicyDecision:
        _ = messages
        return PolicyDecision(action="speak", confidence=0.9, metadata={"source": "plugin"})


def test_create_engine_transformers() -> None:
    """Factory returns TransformersEngine with overrides."""
    config = Config()
    engine = create_engine(
        config,
        engine_override="transformers",
        model_path_override="test-model",
    )

    assert isinstance(engine, TransformersEngine)
    assert engine.model_path == "test-model"


def test_create_engine_vllm_unsupported_on_darwin() -> None:
    """vLLM should be rejected on macOS."""
    if sys.platform != "darwin":
        pytest.skip("Only applicable on macOS")

    config = Config()
    with pytest.raises(RuntimeError, match="vLLM is not supported on macOS"):
        create_engine(config, engine_override="vllm")


def test_create_engine_unknown_backend() -> None:
    """Unsupported engine names raise a clear error."""
    config = Config()
    with pytest.raises(ValueError, match="Unsupported inference engine"):
        create_engine(config, engine_override="unknown")


def test_create_engine_multistream_wrap() -> None:
    """Factory wraps engine when multistream enabled."""
    config = Config()
    config.multistream.enabled = True
    config.policy.enabled = False
    engine = create_engine(
        config,
        engine_override="transformers",
        model_path_override="test-model",
    )

    assert isinstance(engine, MultiStreamInferenceEngine)


def test_create_engine_uses_inference_extension_direct_ref() -> None:
    config = Config()
    config.extensions.inference_engine = "tests.unit.inference.test_factory:_PluginInferenceEngine"
    config.extensions.auto_discover_entry_points = False
    config.policy.enabled = False

    engine = create_engine(
        config,
        engine_override="unknown",
        model_path_override="plugin-model",
    )

    assert engine.__class__.__name__ == "_PluginInferenceEngine"
    assert engine.__class__.__module__ == "tests.unit.inference.test_factory"
    assert engine.model_path == "plugin-model"


def test_create_engine_uses_policy_extension_direct_ref() -> None:
    config = Config()
    config.extensions.auto_discover_entry_points = False
    config.extensions.inference_engine = "tests.unit.inference.test_factory:_PluginInferenceEngine"
    config.extensions.policy_engine = "tests.unit.inference.test_factory:_PluginPolicyEngine"
    config.policy.enabled = True
    config.policy.mode = "compat"

    engine = create_engine(config, model_path_override="plugin-model")

    assert isinstance(engine, PolicyInferenceEngine)
    assert engine.base_engine.__class__.__name__ == "_PluginInferenceEngine"
    assert engine.base_engine.__class__.__module__ == "tests.unit.inference.test_factory"
    assert engine.policy.__class__.__name__ == "_PluginPolicyEngine"
    assert engine.policy.__class__.__module__ == "tests.unit.inference.test_factory"
    assert engine.policy.base_engine is engine.base_engine
