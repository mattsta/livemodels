"""
[Experimental] Inference wrapper that consults a policy before generating.

Modes:

* ``compat``: the policy's decision is recorded in response metadata
  (``metadata["policy"]``) but generation is unchanged. Useful for collecting
  decision traces.
* ``full``: the decision is acted on. ``clarify`` returns a canned clarification
  request (tagged ``synthetic`` so it is never used as training data);
  ``think`` runs up to ``max_think_steps`` internal generations whose output is
  added to a leading system message before the real answer is generated.

Metadata is delivered per request (``GenerationResult.metadata`` and
``GenerationConfig.metadata_sink``); nothing is stored on the engine.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator
from typing import Any

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.policy.base import PolicyDecision, PolicyEngine


class PolicyInferenceEngine(InferenceEngine):
    """Wraps an inference engine with a policy layer."""

    def __init__(
        self,
        base_engine: InferenceEngine,
        policy: PolicyEngine,
        mode: str,
        clarify_response: str,
        max_think_steps: int,
        internal_max_tokens: int,
        internal_prompt: str,
    ) -> None:
        self.base_engine = base_engine
        self.policy = policy
        self.mode = mode
        self.clarify_response = clarify_response
        self.max_think_steps = max_think_steps
        self.internal_max_tokens = internal_max_tokens
        self.internal_prompt = internal_prompt

    async def _decide(
        self, messages: list[dict[str, str]]
    ) -> tuple[PolicyDecision | None, dict[str, Any]]:
        try:
            decision = await self.policy.decide(messages)
        except Exception as error:
            return None, {
                "policy_fallback": True,
                "policy_error": str(error),
                "policy_error_type": type(error).__name__,
            }
        return decision, dict(decision.metadata)

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        config = config or GenerationConfig()
        decision, meta = await self._decide(messages)

        if decision is not None and self.mode == "full" and decision.action == "clarify":
            meta["synthetic"] = True
            config.record("policy", meta)
            return GenerationResult(
                content=self.clarify_response,
                finish_reason="stop",
                tokens_used=0,
                latency_ms=0.0,
                metadata={"policy": meta, "synthetic": True},
            )

        if decision is not None and self.mode == "full":
            messages = await self._apply_internal_thinking(messages, decision, config)
        result = await self.base_engine.generate(messages, config)
        result.metadata["policy"] = meta
        config.record("policy", meta)
        return result

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[str]:
        config = config or GenerationConfig()
        decision, meta = await self._decide(messages)

        if decision is not None and self.mode == "full" and decision.action == "clarify":
            meta["synthetic"] = True
            config.record("policy", meta)
            config.record("synthetic", True)
            yield self.clarify_response
            return

        if decision is not None and self.mode == "full":
            messages = await self._apply_internal_thinking(messages, decision, config)
        config.record("policy", meta)
        async for chunk in self.base_engine.generate_stream(messages, config):
            yield chunk

    async def _apply_internal_thinking(
        self,
        messages: list[dict[str, str]],
        decision: PolicyDecision,
        config: GenerationConfig,
    ) -> list[dict[str, str]]:
        if decision.action != "think" or self.max_think_steps <= 0:
            return messages

        thoughts: list[str] = []
        for _ in range(self.max_think_steps):
            notes = "\n".join(thoughts)
            prompt = _with_system_note(
                messages, self.internal_prompt + (f"\n\nNotes so far:\n{notes}" if notes else "")
            )
            thought = await self.base_engine.generate(
                prompt,
                dataclasses.replace(
                    config,
                    max_tokens=self.internal_max_tokens,
                    stream=False,
                    metadata_sink=None,
                ),
            )
            thoughts.append(thought.content.strip())
        return _with_system_note(
            messages, "Internal notes (do not repeat verbatim):\n" + "\n".join(thoughts)
        )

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
        return {**self.base_engine.describe(), "policy_mode": self.mode}

    async def close(self) -> None:
        await self.base_engine.close()


def _with_system_note(messages: list[dict[str, str]], note: str) -> list[dict[str, str]]:
    """Add ``note`` to the leading system message (creating one if needed)."""
    if messages and messages[0].get("role") == "system":
        first = {**messages[0], "content": f"{messages[0]['content']}\n\n{note}"}
        return [first, *messages[1:]]
    return [{"role": "system", "content": note}, *messages]
