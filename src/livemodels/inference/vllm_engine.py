"""
vLLM inference engine.

Provides inference using vLLM for high-throughput serving with optional LoRA support.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import anyio

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.inference.prompting import apply_stop_sequences, format_messages, stream_by_words

log = logging.getLogger(__name__)


class VLLMEngine(InferenceEngine):
    """Inference engine backed by vLLM."""

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        swap_space: int = 4,
        enable_lora: bool = True,
        max_loras: int = 4,
        max_lora_rank: int = 64,
        enforce_eager: bool = False,
        trust_remote_code: bool = False,
    ):
        # Keep imports inside __init__ so importing this module doesn't require
        # vLLM to be installed (optional dependency), but fail early once a user
        # selects the vLLM engine.
        try:
            import vllm
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("vLLM is not installed or failed to import") from exc
        self._vllm = vllm

        self.model_path = model_path
        self.dtype = dtype
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.swap_space = swap_space
        self.enable_lora = enable_lora
        self.max_loras = max_loras
        self.max_lora_rank = max_lora_rank
        self.enforce_eager = enforce_eager
        self.trust_remote_code = trust_remote_code

        try:
            from transformers import AutoTokenizer
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("transformers is required for vLLM chat templating") from exc

        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._current_lora: str | None = None
        self._lora_request: Any | None = None
        self._lora_counter = 0
        self._lora_requests_by_path: dict[str, Any] = {}
        self._async_llm: Any | None = None
        self._sync_llm: Any | None = None

    def requires_serial_lock(self) -> bool:
        # vLLM is designed for concurrent, high-throughput serving. LoRA routing
        # is passed per-request via LoRARequest, so the server does not need to
        # serialize calls through a global lock.
        return False

    def _build_sampling_params(self, config: GenerationConfig) -> Any:
        SamplingParams = self._vllm.SamplingParams

        top_k = config.top_k if config.top_k is not None else -1
        return SamplingParams(
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=top_k,
            stop=config.stop_sequences or None,
        )

    def _build_engine_args(self) -> Any:
        from vllm.engine.arg_utils import AsyncEngineArgs

        return AsyncEngineArgs(
            model=self.model_path,
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            swap_space=self.swap_space,
            trust_remote_code=self.trust_remote_code,
            enable_lora=self.enable_lora,
            max_loras=self.max_loras,
            max_lora_rank=self.max_lora_rank,
            enforce_eager=self.enforce_eager,
        )

    async def _ensure_async_engine(self) -> Any:
        if self._async_llm is not None:
            return self._async_llm
        try:
            from vllm.engine.async_llm_engine import AsyncLLMEngine
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("vLLM async engine not available") from exc

        args = self._build_engine_args()
        self._async_llm = AsyncLLMEngine.from_engine_args(args)
        return self._async_llm

    def _ensure_sync_engine(self) -> Any:
        if self._sync_llm is not None:
            return self._sync_llm
        LLM = self._vllm.LLM
        self._sync_llm = LLM(
            model=self.model_path,
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            swap_space=self.swap_space,
            trust_remote_code=self.trust_remote_code,
            enable_lora=self.enable_lora,
            max_loras=self.max_loras,
            max_lora_rank=self.max_lora_rank,
            enforce_eager=self.enforce_eager,
        )
        return self._sync_llm

    def _import_lora_request(self) -> Any:
        try:
            from vllm.lora.request import LoRARequest
        except Exception:
            try:
                from vllm.lora import LoRARequest
            except Exception as exc:
                raise RuntimeError("vLLM LoRARequest not available") from exc
        return LoRARequest

    def _get_lora_request_for_path(self, lora_path: str) -> Any:
        key = str(Path(lora_path).expanduser().resolve())
        if key in self._lora_requests_by_path:
            return self._lora_requests_by_path[key]

        LoRARequest = self._import_lora_request()
        self._lora_counter += 1
        request = LoRARequest(
            lora_name=f"lora-{self._lora_counter}",
            lora_int_id=self._lora_counter,
            lora_path=key,
        )
        self._lora_requests_by_path[key] = request
        return request

    def _format_messages(self, messages: list[dict[str, str]]) -> str:
        return format_messages(self._tokenizer, messages)

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        config = config or GenerationConfig()
        prompt = self._format_messages(messages)
        effective_lora: str | None = None
        lora_request: Any | None = None
        if config.lora_path is not None:
            if config.lora_path:
                lora_request = self._get_lora_request_for_path(config.lora_path)
                effective_lora = config.lora_path
        else:
            lora_request = self._lora_request
            effective_lora = self._current_lora

        start_time = time.perf_counter()
        sampling = self._build_sampling_params(config)
        finish_reason = "stop"
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        # Prefer AsyncLLMEngine for both streaming and non-streaming so we don't
        # accidentally instantiate two separate vLLM model runners in one
        # process (which can double GPU memory usage).
        try:
            async_llm = await self._ensure_async_engine()
        except Exception:  # pragma: no cover - optional dependency
            # Fall back to sync LLM if AsyncLLMEngine isn't available in this
            # environment/version.
            llm = self._ensure_sync_engine()
            outputs = llm.generate([prompt], sampling_params=sampling, lora_request=lora_request)
            latency_ms = (time.perf_counter() - start_time) * 1000
            try:
                first = outputs[0]
                text = first.outputs[0].text
            except Exception as exc:
                raise RuntimeError("Unexpected vLLM output format") from exc

            text = apply_stop_sequences(text, config.stop_sequences)

            try:
                prompt_token_ids = getattr(first, "prompt_token_ids", None)
                if prompt_token_ids is not None:
                    prompt_tokens = len(prompt_token_ids)
            except Exception:
                prompt_tokens = None
            try:
                output0 = first.outputs[0]
                completion_token_ids = getattr(output0, "token_ids", None)
                if completion_token_ids is not None:
                    completion_tokens = len(completion_token_ids)
            except Exception:
                completion_tokens = None
            try:
                output0 = first.outputs[0]
                finish_reason = getattr(output0, "finish_reason", None) or finish_reason
            except Exception:
                finish_reason = finish_reason

            if prompt_tokens is not None and completion_tokens is not None:
                tokens_used = prompt_tokens + completion_tokens
            else:
                tokens_used = len(text.split())
        else:
            request_id = f"req-{uuid4()}"
            last_output: Any | None = None
            async for output in async_llm.generate(  # pragma: no cover
                prompt,
                sampling_params=sampling,
                request_id=request_id,
                lora_request=lora_request,
            ):
                last_output = output

            latency_ms = (time.perf_counter() - start_time) * 1000
            if last_output is None:
                raise RuntimeError("vLLM returned no outputs")

            try:
                text = last_output.outputs[0].text
            except Exception as exc:
                raise RuntimeError("Unexpected vLLM output format") from exc

            text = apply_stop_sequences(text, config.stop_sequences)

            try:
                prompt_token_ids = getattr(last_output, "prompt_token_ids", None)
                if prompt_token_ids is not None:
                    prompt_tokens = len(prompt_token_ids)
            except Exception:
                prompt_tokens = None
            try:
                output0 = last_output.outputs[0]
                completion_token_ids = getattr(output0, "token_ids", None)
                if completion_token_ids is not None:
                    completion_tokens = len(completion_token_ids)
            except Exception:
                completion_tokens = None
            try:
                output0 = last_output.outputs[0]
                finish_reason = getattr(output0, "finish_reason", None) or finish_reason
            except Exception:
                finish_reason = finish_reason

            if prompt_tokens is not None and completion_tokens is not None:
                tokens_used = prompt_tokens + completion_tokens
            else:
                tokens_used = len(text.split())

        return GenerationResult(
            content=text,
            finish_reason=str(finish_reason),
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            metadata={
                "engine": "vllm",
                "model": self.model_path,
                "lora": effective_lora,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[str]:
        config = config or GenerationConfig(stream=True)
        prompt = self._format_messages(messages)

        lora_request: Any | None = None
        if config.lora_path is not None:
            if config.lora_path:
                lora_request = self._get_lora_request_for_path(config.lora_path)
        else:
            lora_request = self._lora_request

        # Prefer true streaming via AsyncLLMEngine when available; fall back to
        # simulated streaming otherwise.
        try:
            async_llm = await self._ensure_async_engine()
            sampling = self._build_sampling_params(config)
        except Exception:  # pragma: no cover - optional dependency
            result = await self.generate(messages, config)
            async for chunk in stream_by_words(result.content):
                yield chunk
            return

        request_id = f"req-{uuid4()}"
        previous = ""
        pending = ""
        stops = [s for s in (config.stop_sequences or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)

        async for output in async_llm.generate(  # pragma: no cover
            prompt,
            sampling_params=sampling,
            request_id=request_id,
            lora_request=lora_request,
        ):
            outputs = getattr(output, "outputs", None)
            if not outputs:
                continue
            text = outputs[0].text

            delta = text[len(previous) :]
            previous = text
            if not delta:
                continue

            if not stops:
                yield delta
                continue

            pending += delta
            truncated = apply_stop_sequences(pending, stops)
            if truncated != pending:
                if truncated:
                    yield truncated
                pending = ""
                break

            safe_len = len(pending) - max(0, max_stop_len - 1)
            if safe_len > 0:
                yield pending[:safe_len]
                pending = pending[safe_len:]

        if pending:
            yield pending

    async def load_lora(self, lora_path: str) -> None:
        if not self.enable_lora:
            raise RuntimeError("vLLM LoRA support is disabled")

        self._lora_request = self._get_lora_request_for_path(lora_path)
        self._current_lora = str(await (await anyio.Path(lora_path).expanduser()).resolve())

    async def unload_lora(self) -> None:
        self._lora_request = None
        self._current_lora = None

    @property
    def current_lora(self) -> str | None:
        return self._current_lora

    async def close(self) -> None:
        if self._async_llm is not None:
            shutdown = getattr(self._async_llm, "shutdown", None) or getattr(
                self._async_llm, "stop", None
            )
            if callable(shutdown):
                try:
                    result = shutdown()
                    if hasattr(result, "__await__"):
                        await result
                except Exception:
                    log.debug("vLLM shutdown raised", exc_info=True)
        self._async_llm = None
        self._sync_llm = None
