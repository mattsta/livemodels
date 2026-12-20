"""
[Experimental] Inference wrapper that generates several candidates and picks one.

Limitations (documented in docs/EXPERIMENTAL.md):

* Every request costs ``max_streams`` generations.
* ``generate_stream`` cannot stream tokens: the winner is only known after all
  candidates finish, so it yields the selected response as one chunk.
* Selection is diversity-weighted, not a learned quality score.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.multistream.orchestrator import MultiStreamOrchestrator


class MultiStreamInferenceEngine(InferenceEngine):
    """Inference engine wrapper that selects among multiple streams."""

    def __init__(self, orchestrator: MultiStreamOrchestrator, base_engine: InferenceEngine) -> None:
        self.orchestrator = orchestrator
        self.base_engine = base_engine

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        config = config or GenerationConfig()
        try:
            result, trace = await self.orchestrator.generate(messages, config)
            meta: dict[str, Any] = {
                "selected_stream": trace.selected_stream,
                "candidates": trace.candidates,
                "fallback": False,
            }
        except Exception as error:
            result = await self.base_engine.generate(messages, config)
            meta = {
                "selected_stream": "fallback_base",
                "candidates": [],
                "fallback": True,
                "error": str(error),
                "error_type": type(error).__name__,
            }
        result.metadata["multistream"] = meta
        config.record("multistream", meta)
        return result

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[str]:
        result = await self.generate(messages, config)
        yield result.content

    async def load_lora(self, lora_path: str) -> None:
        await self.base_engine.load_lora(lora_path)

    async def unload_lora(self) -> None:
        await self.base_engine.unload_lora()

    @property
    def current_lora(self) -> str | None:
        return self.base_engine.current_lora

    @property
    def is_loaded(self) -> bool:
        return self.base_engine.is_loaded

    def requires_serial_lock(self) -> bool:
        return self.base_engine.requires_serial_lock()

    async def warmup(self) -> None:
        await self.base_engine.warmup()

    def describe(self) -> dict[str, Any]:
        return {**self.base_engine.describe(), "multistream": True}

    async def close(self) -> None:
        await self.base_engine.close()
