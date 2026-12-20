"""
Multi-stream orchestration logic.
"""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass

from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.multistream.diversity import DiversityScorer
from livemodels.multistream.registry import StreamRegistry
from livemodels.multistream.stream import StreamProfile
from livemodels.multistream.workspace import CandidateResponse, WorkspaceAggregator


@dataclass
class MultiStreamTrace:
    """Trace record for multi-stream selection."""

    selected_stream: str
    candidates: list[dict[str, object]]


class MultiStreamOrchestrator:
    """Orchestrates multiple response streams and selects a winner."""

    def __init__(
        self,
        engine: InferenceEngine,
        registry: StreamRegistry,
        diversity_scorer: DiversityScorer,
        aggregator: WorkspaceAggregator,
        max_streams: int,
    ) -> None:
        self.engine = engine
        self.registry = registry
        self.diversity_scorer = diversity_scorer
        self.aggregator = aggregator
        self.max_streams = max_streams

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> tuple[GenerationResult, MultiStreamTrace]:
        config = config or GenerationConfig()
        profiles = self.registry.list(enabled_only=True)[: self.max_streams]
        candidates: list[CandidateResponse] = []

        if not profiles:
            result = await self.engine.generate(messages, config)
            trace = MultiStreamTrace(selected_stream="default", candidates=[])
            return result, trace

        # Run candidates concurrently (vLLM batches them; the Transformers engine
        # serializes internally). A failing stream is skipped, not fatal.
        results = await asyncio.gather(
            *(
                self.engine.generate(
                    self._apply_profile(messages, profile),
                    dataclasses.replace(self._apply_overrides(config, profile), metadata_sink=None),
                )
                for profile in profiles
            ),
            return_exceptions=True,
        )
        errors: list[BaseException] = []
        for profile, outcome in zip(profiles, results, strict=True):
            if isinstance(outcome, BaseException):
                errors.append(outcome)
                continue
            candidates.append(CandidateResponse(stream=profile, result=outcome))
        if not candidates:
            raise RuntimeError(f"all {len(profiles)} streams failed") from errors[0]

        texts = [candidate.result.content for candidate in candidates]
        diversity_scores = self.diversity_scorer.diversity_scores(texts)
        for candidate, score in zip(candidates, diversity_scores, strict=False):
            candidate.diversity_score = score

        selected = self.aggregator.select(candidates)
        trace = MultiStreamTrace(
            selected_stream=selected.stream.name,
            candidates=[
                {
                    "stream": c.stream.name,
                    "diversity": c.diversity_score,
                    "score": c.score,
                    "lora": c.stream.lora_path,
                }
                for c in candidates
            ],
        )
        return selected.result, trace

    def _apply_profile(
        self,
        messages: list[dict[str, str]],
        profile: StreamProfile,
    ) -> list[dict[str, str]]:
        stream_messages = [dict(msg) for msg in messages]
        if profile.prompt_prefix:
            stream_messages.insert(0, {"role": "system", "content": profile.prompt_prefix})
        if profile.prompt_suffix:
            for msg in reversed(stream_messages):
                if msg["role"] == "user":
                    msg["content"] = f"{msg['content']}{profile.prompt_suffix}"
                    break
        return stream_messages

    def _apply_overrides(
        self,
        base: GenerationConfig,
        profile: StreamProfile,
    ) -> GenerationConfig:
        return GenerationConfig(
            max_tokens=base.max_tokens,
            temperature=profile.temperature
            if profile.temperature is not None
            else base.temperature,
            top_p=profile.top_p if profile.top_p is not None else base.top_p,
            top_k=profile.top_k if profile.top_k is not None else base.top_k,
            stop_sequences=list(base.stop_sequences),
            stream=base.stream,
            lora_path=profile.lora_path if profile.lora_path is not None else base.lora_path,
        )
