"""Tests for extension-aware training runtime wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from livemodels.config import Config, ModelConfig, StorageConfig, TrainingConfig
from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.training.filters import FilterResult, QualityFilter
from livemodels.training.formatter import TrainingExample
from livemodels.training.runtime import TrainingStack, build_training_stack


class _StubEngine(InferenceEngine):
    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = messages
        _ = config
        return GenerationResult(
            content="ok",
            finish_reason="stop",
            tokens_used=1,
            latency_ms=0.0,
            metadata={},
        )

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ):
        _ = messages
        _ = config
        if False:
            yield "ok"  # pragma: no cover

    async def load_lora(self, lora_path: str) -> None:
        _ = lora_path

    async def unload_lora(self) -> None:
        return None

    @property
    def current_lora(self) -> str | None:
        return None

    async def close(self) -> None:
        return None


class _PluginAllowAllFilter(QualityFilter):
    def __init__(self, config: Config | None = None) -> None:
        self.config = config

    def evaluate(self, example: TrainingExample) -> FilterResult:
        _ = example
        return FilterResult(passed=True, score=1.0)


class _PluginSelector:
    def __init__(
        self,
        selection_config: object | None = None,
        default_selector: object | None = None,
    ) -> None:
        self.selection_config = selection_config
        self.default_selector = default_selector

    def select(self, examples: list[TrainingExample]) -> list[TrainingExample]:
        return list(examples)


def _build_config(tmp_path: Path) -> Config:
    storage = StorageConfig(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'training-runtime-ext.db'}",
        models_dir=tmp_path / "models",
        loras_dir=tmp_path / "loras",
        conversations_dir=tmp_path / "conversations",
    )
    return Config(
        model=ModelConfig(model_path="stub", engine="transformers"),
        storage=storage,
        training=TrainingConfig(),
    )


async def _close_stack(stack: TrainingStack) -> None:
    stack.trainer.cleanup()
    await stack.queue.close()
    await stack.runs.close()
    await stack.state_repo.close()
    await stack.storage.close()


@pytest.mark.asyncio
async def test_build_training_stack_loads_quality_filter_plugins(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    config.extensions.auto_discover_entry_points = False
    config.extensions.quality_filters = [
        "tests.unit.training.test_runtime_extensions:_PluginAllowAllFilter",
    ]

    stack = await build_training_stack(config=config, engine=_StubEngine())
    try:
        assert any(
            filter_instance.__class__.__name__ == "_PluginAllowAllFilter"
            and filter_instance.__class__.__module__
            == "tests.unit.training.test_runtime_extensions"
            for filter_instance in stack.filter_pipeline.filters
        )
    finally:
        await _close_stack(stack)


@pytest.mark.asyncio
async def test_build_training_stack_uses_training_selector_plugin_override(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    config.extensions.auto_discover_entry_points = False
    config.extensions.training_selector = (
        "tests.unit.training.test_runtime_extensions:_PluginSelector"
    )

    stack = await build_training_stack(config=config, engine=_StubEngine())
    try:
        assert stack.selector is not None
        assert stack.selector.__class__.__name__ == "_PluginSelector"
        assert stack.selector.__class__.__module__ == "tests.unit.training.test_runtime_extensions"
        assert stack.selector.selection_config is config.selection
        assert stack.selector.default_selector is None
    finally:
        await _close_stack(stack)
