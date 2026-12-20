"""
Abstract inference engine interface.

All backends (Transformers, vLLM, plugins) implement :class:`InferenceEngine` so
the chat CLI, API server and training worker can swap them transparently.

Adapter semantics every engine must follow:

* ``GenerationConfig.lora_path is None`` -> use the engine's *default* adapter
  (set via :meth:`InferenceEngine.load_lora`; the base model if none).
* ``lora_path == ""`` -> base model, no adapter.
* ``lora_path == "<path>"`` -> that adapter for this request only; the default
  is unchanged.

Concurrency: built-in engines are safe to call concurrently. Per-request
details (token counts, the adapter actually used, wrapper metadata such as
policy decisions) are returned in :attr:`GenerationResult.metadata`, never
stored on the engine, so concurrent requests can't see each other's metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationConfig:
    """
    Per-request generation settings.

    Attributes:
        max_tokens: Maximum new tokens to generate
        temperature: Sampling temperature (0 = greedy)
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling limit
        stop_sequences: Strings that end generation (not included in output)
        stream: Whether the caller is streaming
        lora_path: Adapter selection (see module docstring)
        metadata_sink: Optional per-request dict that engine *wrappers* (policy,
            multistream) write their traces into. This is how streaming callers
            receive metadata without a GenerationResult.
    """

    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int | None = None
    stop_sequences: list[str] = field(default_factory=list)
    stream: bool = False
    lora_path: str | None = None
    metadata_sink: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def record(self, key: str, value: Any) -> None:
        """Write wrapper metadata to the request's sink (no-op without one)."""
        if self.metadata_sink is not None:
            self.metadata_sink[key] = value


@dataclass
class GenerationResult:
    """
    Result of a generation request.

    Attributes:
        content: Generated text
        finish_reason: "stop" (natural end / stop sequence) or "length"
        tokens_used: Prompt + completion tokens
        latency_ms: Wall time for generation
        metadata: Engine/wrapper details: prompt_tokens, completion_tokens,
            lora, and optional "policy" / "multistream" traces
    """

    content: str
    finish_reason: str
    tokens_used: int
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class InferenceEngine(ABC):
    """Abstract base class for inference engines."""

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        """Generate a complete response to ``messages`` (role/content dicts)."""

    @abstractmethod
    def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream a response as text chunks.

        Implementations are async generators (``async def`` with ``yield``).
        """

    @abstractmethod
    async def load_lora(self, lora_path: str) -> None:
        """Set the default adapter. Raises FileNotFoundError if missing."""

    @abstractmethod
    async def unload_lora(self) -> None:
        """Clear the default adapter (requests without lora_path use the base model)."""

    @property
    @abstractmethod
    def current_lora(self) -> str | None:
        """Path of the default adapter, or None."""

    @abstractmethod
    async def close(self) -> None:
        """Release model memory and other resources."""

    def requires_serial_lock(self) -> bool:
        """
        Whether callers must serialize calls themselves.

        Built-in engines are concurrency-safe, so this defaults to False. Plugin
        engines that are not should return True.
        """
        return False

    async def warmup(self) -> None:  # noqa: B027 - optional hook
        """Load weights eagerly. Default: no-op (load lazily on first request)."""

    @property
    def is_loaded(self) -> bool:
        """Whether weights are loaded (used by readiness checks)."""
        return True

    def describe(self) -> dict[str, Any]:
        """Engine details for status/readiness endpoints."""
        return {"engine": type(self).__name__, "current_lora": self.current_lora}


class DetachedEngine(InferenceEngine):
    """
    An engine with no model, used by a standalone training worker.

    It only tracks the default adapter path, so :class:`LoRAManager` promotions
    are recorded in the adapter registry; serving processes pick them up via
    their adapter watcher.
    """

    def __init__(self, current_lora: str | None = None) -> None:
        self._current_lora = current_lora

    async def generate(
        self, messages: list[dict[str, str]], config: GenerationConfig | None = None
    ) -> GenerationResult:
        raise RuntimeError("DetachedEngine cannot generate; it is used by standalone workers")

    async def generate_stream(
        self, messages: list[dict[str, str]], config: GenerationConfig | None = None
    ) -> AsyncIterator[str]:
        raise RuntimeError("DetachedEngine cannot generate; it is used by standalone workers")
        yield ""  # pragma: no cover - makes this an async generator

    async def load_lora(self, lora_path: str) -> None:
        self._current_lora = lora_path

    async def unload_lora(self) -> None:
        self._current_lora = None

    @property
    def current_lora(self) -> str | None:
        return self._current_lora

    async def close(self) -> None:
        return None
