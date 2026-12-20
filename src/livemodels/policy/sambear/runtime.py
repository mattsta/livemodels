"""
Sambear-inspired policy runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from livemodels.policy.base import PolicyDecision, PolicyEngine
from livemodels.policy.embedding import EmbeddingProvider
from livemodels.policy.sambear.model import ConsciousSampler, SambearModelConfig

Action = Literal["speak", "think", "wait", "clarify"]


@dataclass
class SambearPolicyConfig:
    num_streams: int = 3
    stream_configs: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"purpose": "public", "suffix": ""},
            {"purpose": "reasoning", "suffix": " Let me think this through."},
            {"purpose": "clarify", "suffix": " Ask for any missing details."},
        ]
    )
    clarify_threshold: float = 0.35
    think_threshold: float = 0.55
    temperature_range: tuple[float, float] = (0.5, 1.5)
    top_p_range: tuple[float, float] = (0.8, 0.95)


class SambearPolicy(PolicyEngine):
    """Policy engine based on a simplified Sambear model."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        model_config: SambearModelConfig,
        policy_config: SambearPolicyConfig,
        device: str = "cpu",
        checkpoint_path: str | None = None,
        seed: int = 0,
    ) -> None:
        from livemodels.torch_device import resolve_torch_device

        self.embedding_provider = embedding_provider
        self.policy_config = policy_config
        self.device = resolve_torch_device(device)
        # Seed (without touching the global RNG) so an *untrained* policy is at
        # least reproducible across processes.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = ConsciousSampler(model_config)
        self.trained = False
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state.get("state_dict", state))
            self.trained = True
        self.model.to(self.device).eval()

    async def decide(self, messages: list[dict[str, str]]) -> PolicyDecision:
        stream_texts = self._build_stream_texts(messages)
        embeddings = self.embedding_provider.embed(stream_texts).to(self.device)
        if embeddings.ndim == 2:
            embeddings = embeddings.unsqueeze(0)

        with torch.no_grad():
            outputs = self.model(embeddings)

        decision_logits = outputs["decision_logits"][0]
        stream_confidence = outputs["stream_confidence"][0].tolist()
        temperatures = outputs["stream_temperature"][0].tolist()
        top_ps = outputs["stream_top_p"][0].tolist()

        action_idx = int(torch.argmax(decision_logits).item())
        action = self._action_from_index(action_idx)
        confidence = float(sum(stream_confidence) / max(1, len(stream_confidence)))

        if confidence < self.policy_config.clarify_threshold:
            action = "clarify"
        elif confidence < self.policy_config.think_threshold:
            action = "think"

        metadata = {
            "policy_action": action,
            "policy_confidence": confidence,
            "policy_stream_confidence": stream_confidence,
            "policy_temperature": temperatures,
            "policy_top_p": top_ps,
            "policy_raw_action": self._action_from_index(action_idx),
            "policy_trained": self.trained,
        }

        return PolicyDecision(action=action, confidence=confidence, metadata=metadata)

    def _build_stream_texts(self, messages: list[dict[str, str]]) -> list[str]:
        base = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        stream_texts: list[str] = []
        for idx in range(self.policy_config.num_streams):
            stream_cfg = (
                self.policy_config.stream_configs[idx]
                if idx < len(self.policy_config.stream_configs)
                else {}
            )
            prefix = stream_cfg.get("prefix", "")
            suffix = stream_cfg.get("suffix", "")
            stream_texts.append(f"{prefix}{base}{suffix}")
        return stream_texts

    def _action_from_index(self, idx: int) -> Action:
        mapping: dict[int, Action] = {0: "speak", 1: "think", 2: "wait", 3: "clarify"}
        return mapping.get(idx, "speak")
