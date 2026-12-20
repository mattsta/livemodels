"""
Hugging Face Transformers inference engine.

Portable engine for development, Apple Silicon (MPS) and CPU. For high-throughput
CUDA serving use :class:`~livemodels.inference.vllm_engine.VLLMEngine`.

Adapter semantics (shared with the vLLM engine):

* ``GenerationConfig.lora_path is None`` -> the *default* adapter, i.e. the one
  set by :meth:`load_lora` (startup config or the latest promoted adapter), or
  the base model if none.
* ``lora_path == ""`` -> the base model, adapters disabled.
* ``lora_path == "<dir>"`` -> that adapter for this request only. It is loaded
  on first use and kept in a small LRU cache.

A single model instance serves every request, so generation and adapter
switching are serialized by an engine-owned lock. Generation runs in a worker
thread so the event loop (and health checks) stay responsive.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import anyio

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.inference.prompting import apply_stop_sequences, format_messages
from livemodels.modeling import (
    load_causal_lm,
    load_tokenizer,
    module_device,
    resolve_inference_dtype,
)
from livemodels.torch_device import empty_torch_cache, resolve_torch_device

log = logging.getLogger(__name__)


def _canonical(path: str) -> str:
    """One spelling per adapter directory (relative and absolute paths must not alias)."""
    return str(Path(path).expanduser().resolve())


def _adapter_name(path: str) -> str:
    return "a_" + hashlib.sha1(_canonical(path).encode()).hexdigest()[:12]  # noqa: S324


class TransformersEngine(InferenceEngine):
    """Inference with ``transformers`` + PEFT adapters."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
        max_loaded_adapters: int = 4,
    ):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.max_loaded_adapters = max(1, max_loaded_adapters)

        self._model: Any = None  # base model, or PeftModel once an adapter is loaded
        self._tokenizer: Any = None
        self._adapters: OrderedDict[str, str] = OrderedDict()  # path -> adapter name (LRU)
        self._default_lora: str | None = None
        self._lock = asyncio.Lock()
        self._load_lock = asyncio.Lock()

    # ----------------------------------------------------------------- loading

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is not None:
                return
            await asyncio.to_thread(self._load_sync)

    def _load_sync(self) -> None:
        device = resolve_torch_device(self.device)
        dtype = resolve_inference_dtype(self.dtype, device)
        log.info("loading inference model %s on %s (%s)", self.model_path, device, dtype)
        self._tokenizer = load_tokenizer(self.model_path, trust_remote_code=self.trust_remote_code)
        model = load_causal_lm(
            self.model_path,
            device=self.device,
            dtype=dtype,
            trust_remote_code=self.trust_remote_code,
        )
        model.eval()
        self._model = model

    async def warmup(self) -> None:
        """Load weights now (instead of on the first request)."""
        await self._ensure_loaded()

    # ---------------------------------------------------------------- adapters

    def _ensure_adapter_sync(self, path: str) -> str:
        """Load ``path`` as a named adapter if needed; return its name. Caller holds the lock."""
        path = _canonical(path)
        if path in self._adapters:
            self._adapters.move_to_end(path)
            return self._adapters[path]
        if not Path(path).exists():
            raise FileNotFoundError(f"LoRA path not found: {path}")
        from peft import PeftModel

        name = _adapter_name(path)
        if isinstance(self._model, PeftModel):
            self._model.load_adapter(
                path, adapter_name=name, is_trainable=False, torch_device=self._device_str()
            )
        else:
            self._model = PeftModel.from_pretrained(
                self._model,
                path,
                adapter_name=name,
                is_trainable=False,
                torch_device=self._device_str(),
            )
        self._model.eval()
        self._adapters[path] = name
        self._evict_sync()
        log.info("loaded adapter %s (%s)", path, name)
        return name

    def _evict_sync(self) -> None:
        while len(self._adapters) > self.max_loaded_adapters:
            victim = next(
                (p for p in self._adapters if p != self._default_lora),
                None,
            )
            if victim is None:
                return
            name = self._adapters.pop(victim)
            with contextlib.suppress(Exception):
                self._model.delete_adapter(name)
            log.info("evicted adapter %s", victim)

    def _device_str(self) -> str:
        return module_device(self._model)

    @contextlib.contextmanager
    def _activate(self, lora_path: str | None) -> Iterator[str | None]:
        """Select the adapter for one generation. Caller holds the lock."""
        path = (
            self._default_lora
            if lora_path is None
            else (_canonical(lora_path) if lora_path else None)
        )
        if path is None:
            disable = getattr(self._model, "disable_adapter", None)
            if disable is None:
                yield None
            else:
                with disable():
                    yield None
            return
        name = self._ensure_adapter_sync(path)
        self._model.set_adapter(name)
        yield path

    async def load_lora(self, lora_path: str) -> None:
        """Make ``lora_path`` the default adapter (used when requests don't pick one)."""
        await self._ensure_loaded()
        async with self._lock:
            await asyncio.to_thread(self._ensure_adapter_sync, lora_path)
            self._default_lora = _canonical(lora_path)

    async def unload_lora(self) -> None:
        """Revert the default to the base model (adapters stay cached)."""
        async with self._lock:
            self._default_lora = None

    @property
    def current_lora(self) -> str | None:
        return self._default_lora

    # -------------------------------------------------------------- generation

    def _encode(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        prompt = format_messages(self._tokenizer, messages)
        templated = bool(getattr(self._tokenizer, "chat_template", None))
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=not templated)
        device = next(self._model.parameters()).device
        return {k: v.to(device) for k, v in inputs.items()}

    def _eos_ids(self) -> list[int]:
        """Stop tokens: the model's generation config (e.g. <end_of_turn>) plus the tokenizer EOS."""
        ids: list[int] = []
        configured = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        for value in configured if isinstance(configured, list) else [configured]:
            if isinstance(value, int) and value not in ids:
                ids.append(value)
        eos = self._tokenizer.eos_token_id
        if isinstance(eos, int) and eos not in ids:
            ids.append(eos)
        return ids

    def _generate_kwargs(self, config: GenerationConfig) -> dict[str, Any]:
        sample = config.temperature > 0
        kwargs: dict[str, Any] = {
            "max_new_tokens": config.max_tokens,
            "do_sample": sample,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._eos_ids(),
        }
        if sample:
            kwargs.update(temperature=config.temperature, top_p=config.top_p)
            if config.top_k is not None:
                kwargs["top_k"] = config.top_k
        return kwargs

    def _generate_sync(
        self, messages: list[dict[str, str]], config: GenerationConfig
    ) -> GenerationResult:
        import torch

        with self._activate(config.lora_path) as active:
            inputs = self._encode(messages)
            start = time.perf_counter()
            with torch.no_grad():
                output = self._model.generate(**inputs, **self._generate_kwargs(config))
            latency_ms = (time.perf_counter() - start) * 1000

        prompt_tokens = int(inputs["input_ids"].shape[1])
        generated = output[0][prompt_tokens:]
        completion_tokens = int(generated.shape[0])
        text = self._tokenizer.decode(generated, skip_special_tokens=True)
        stopped_text = apply_stop_sequences(text, config.stop_sequences)
        hit_eos = completion_tokens > 0 and int(generated[-1]) in self._eos_ids()
        if stopped_text != text or hit_eos or completion_tokens < config.max_tokens:
            finish_reason = "stop"
        else:
            finish_reason = "length"
        return GenerationResult(
            content=stopped_text,
            finish_reason=finish_reason,
            tokens_used=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            metadata={
                "engine": "transformers",
                "model": self.model_path,
                "lora": active,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        await self._ensure_loaded()
        config = config or GenerationConfig()
        async with self._lock:
            return await asyncio.to_thread(self._generate_sync, messages, config)

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[str]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        await self._ensure_loaded()
        config = config or GenerationConfig()
        cancelled = threading.Event()
        steps = [0]

        class _Cancel(StoppingCriteria):  # type: ignore[misc]
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                steps[0] += 1
                return cancelled.is_set()

        async with self._lock:
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=None
            )
            error: list[BaseException] = []

            def _run() -> None:
                try:
                    with self._activate(config.lora_path):
                        inputs = self._encode(messages)
                        with torch.no_grad():
                            self._model.generate(
                                **inputs,
                                **self._generate_kwargs(config),
                                streamer=streamer,
                                stopping_criteria=StoppingCriteriaList([_Cancel()]),
                            )
                except BaseException as exc:  # surfaced to the consumer below
                    error.append(exc)
                    streamer.end()

            thread = threading.Thread(target=_run, name="livemodels-generate", daemon=True)
            thread.start()
            iterator = iter(streamer)
            stops = [s for s in config.stop_sequences if s]
            hold = max((len(s) for s in stops), default=1) - 1
            pending = ""
            try:
                while True:
                    chunk = await asyncio.to_thread(next, iterator, None)
                    if chunk is None:
                        break
                    if not chunk:
                        continue
                    if not stops:
                        yield chunk
                        continue
                    pending += chunk
                    truncated = apply_stop_sequences(pending, stops)
                    if truncated != pending:
                        if truncated:
                            yield truncated
                        pending = ""
                        cancelled.set()
                        break
                    if len(pending) > hold:
                        yield pending[: len(pending) - hold]
                        pending = pending[len(pending) - hold :]
                if pending:
                    yield pending
            finally:
                # Client disconnected or stop sequence hit: stop the generate() thread, and
                # keep holding the lock until it has really finished (shielded from the
                # cancellation that may have brought us here) so no other request can
                # use the model concurrently.
                stopped_early = cancelled.is_set()
                cancelled.set()
                with anyio.CancelScope(shield=True):
                    await asyncio.to_thread(thread.join)
            if not stopped_early:
                config.record(
                    "finish_reason", "length" if steps[0] >= config.max_tokens else "stop"
                )
            if error:
                raise RuntimeError(f"generation failed: {error[0]}") from error[0]

    # ----------------------------------------------------------------- cleanup

    async def close(self) -> None:
        self._model = None
        self._tokenizer = None
        self._adapters.clear()
        empty_torch_cache()

    def describe(self) -> dict[str, Any]:
        return {
            "engine": "transformers",
            "model": self.model_path,
            "loaded": self.is_loaded,
            "default_lora": self._default_lora,
            "cached_adapters": list(self._adapters),
        }
