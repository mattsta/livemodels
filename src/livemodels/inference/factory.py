"""
Inference engine factory.

Creates inference engines based on configuration and availability.
"""

from __future__ import annotations

import logging
import platform
from typing import cast

from livemodels.config import Config
from livemodels.extensions.runtime import load_validated_extension_instance
from livemodels.inference.engine import InferenceEngine
from livemodels.policy.base import PolicyEngine

log = logging.getLogger(__name__)


def create_engine(
    config: Config,
    engine_override: str | None = None,
    model_path_override: str | None = None,
) -> InferenceEngine:
    """Create an inference engine from config."""
    engine_name = engine_override or config.model.engine
    model_path = model_path_override or config.model.model_path

    base_engine: InferenceEngine

    if config.extensions.inference_engine:
        plugin_instance, _, _ = load_validated_extension_instance(
            contract_name="inference_engine",
            spec=config.extensions.inference_engine,
            default_version=config.extensions.inference_engine_version,
            auto_discover_entry_points=config.extensions.auto_discover_entry_points,
            constructor_kwargs={
                "config": config,
                "model_path": model_path,
                "engine_name": engine_name,
                "engine_override": engine_override,
            },
        )
        base_engine = plugin_instance  # type: ignore[assignment]
    else:
        if engine_name == "transformers":
            from livemodels.inference.transformers_engine import TransformersEngine

            base_engine = TransformersEngine(
                model_path=model_path,
                device=config.model.device,
                dtype=config.model.dtype,
                trust_remote_code=config.model.trust_remote_code,
            )
        elif engine_name == "vllm":
            if platform.system().lower() == "darwin":
                raise RuntimeError("vLLM is not supported on macOS")
            from livemodels.inference.vllm_engine import VLLMEngine

            base_engine = VLLMEngine(
                model_path=model_path,
                dtype=config.model.dtype,
                tensor_parallel_size=config.vllm.tensor_parallel_size,
                gpu_memory_utilization=config.vllm.gpu_memory_utilization,
                max_model_len=config.vllm.max_model_len,
                swap_space=config.vllm.swap_space,
                enable_lora=config.vllm.enable_lora,
                max_loras=config.vllm.max_loras,
                max_lora_rank=config.vllm.max_lora_rank,
                enforce_eager=config.vllm.enforce_eager,
                trust_remote_code=config.model.trust_remote_code,
            )
        else:
            raise ValueError(f"Unsupported inference engine: {engine_name}")

    if config.multistream.enabled:
        from livemodels.inference.multistream_engine import MultiStreamInferenceEngine
        from livemodels.multistream.diversity import DiversityConfig, build_diversity_scorer
        from livemodels.multistream.orchestrator import MultiStreamOrchestrator
        from livemodels.multistream.registry import StreamRegistry
        from livemodels.multistream.stream import StreamProfile
        from livemodels.multistream.workspace import DefaultWorkspaceAggregator

        profiles = [StreamProfile(**profile) for profile in config.multistream.stream_profiles]
        registry = StreamRegistry.from_profiles(profiles)
        diversity = build_diversity_scorer(
            DiversityConfig(
                backend=config.multistream.embedding_backend,
                embedding_dim=config.multistream.embedding_dim,
                embedding_model=config.multistream.embedding_model,
                device=config.multistream.embedding_device,
            )
        )
        aggregator = DefaultWorkspaceAggregator(
            diversity_weight=config.multistream.diversity_weight
        )
        orchestrator = MultiStreamOrchestrator(
            engine=base_engine,
            registry=registry,
            diversity_scorer=diversity,
            aggregator=aggregator,
            max_streams=config.multistream.max_streams,
        )
        base_engine = MultiStreamInferenceEngine(orchestrator, base_engine)

    if config.policy.enabled and config.policy.mode != "off":
        from livemodels.inference.policy_engine import PolicyInferenceEngine

        policy: PolicyEngine
        if config.extensions.policy_engine:
            plugin_instance, _, _ = load_validated_extension_instance(
                contract_name="policy_engine",
                spec=config.extensions.policy_engine,
                default_version=config.extensions.policy_engine_version,
                auto_discover_entry_points=config.extensions.auto_discover_entry_points,
                constructor_kwargs={
                    "config": config,
                    "base_engine": base_engine,
                },
            )
            policy = cast(PolicyEngine, plugin_instance)
        else:
            from livemodels.policy.embedding import EmbeddingConfig, build_embedding_provider
            from livemodels.policy.sambear.model import SambearModelConfig
            from livemodels.policy.sambear.runtime import SambearPolicy, SambearPolicyConfig

            embedding_provider = build_embedding_provider(
                EmbeddingConfig(
                    backend=config.sambear.embedding_backend,
                    model_path=config.sambear.embedding_model,
                    embedding_dim=config.sambear.embedding_dim,
                    device=config.sambear.embedding_device,
                )
            )
            model_config = SambearModelConfig(
                embed_dim=config.sambear.embedding_dim,
                hidden_dim=config.sambear.hidden_dim,
                attention_heads=config.sambear.attention_heads,
                decision_hidden_dim=config.sambear.decision_hidden_dim,
                temperature_range=config.sambear.temperature_range,
                top_p_range=config.sambear.top_p_range,
            )
            policy_config = SambearPolicyConfig(
                num_streams=config.sambear.num_streams,
                stream_configs=config.sambear.stream_configs,
                clarify_threshold=config.sambear.clarify_threshold,
                think_threshold=config.sambear.think_threshold,
                temperature_range=config.sambear.temperature_range,
                top_p_range=config.sambear.top_p_range,
            )
            policy = SambearPolicy(
                embedding_provider=embedding_provider,
                model_config=model_config,
                policy_config=policy_config,
                device=config.sambear.embedding_device,
                checkpoint_path=config.sambear.checkpoint_path,
            )
            if not policy.trained:
                log.warning(
                    "policy.mode=%s with an untrained Sambear policy: decisions are not "
                    "meaningful (set sambear.checkpoint_path)",
                    config.policy.mode,
                )

        return PolicyInferenceEngine(
            base_engine=base_engine,
            policy=policy,
            mode=config.policy.mode,
            clarify_response=config.sambear.clarify_response,
            max_think_steps=config.sambear.max_think_steps,
            internal_max_tokens=config.sambear.internal_max_tokens,
            internal_prompt=config.sambear.internal_prompt,
        )

    return base_engine
