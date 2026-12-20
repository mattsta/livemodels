"""HTTP request/response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from livemodels.server.personas import PersonaApplyMode


class ChatMessage(BaseModel):
    """OpenAI-compatible message."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request plus LiveModels extensions."""

    model: str = "livemodels"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, ge=1, le=32768)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    top_k: int | None = Field(None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False
    # LiveModels extensions
    conversation_id: str | None = Field(
        None, description="Continue a stored conversation; only the newest user turn is appended."
    )
    persona: str | None = None
    persona_experiment: str | None = None
    persona_variants: list[str] | None = None
    persona_experiment_strategy: Literal["bandit", "split"] = "bandit"
    persona_experiment_key: str | None = None
    persona_apply_mode: PersonaApplyMode = "if_missing_system"
    lora: str | None = Field(None, description="Named LoRA variant from the server's --lora-file.")
    lora_experiment: str | None = None
    lora_variants: list[str] | None = None
    lora_experiment_strategy: Literal["bandit", "split"] = "bandit"
    lora_experiment_key: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, int]
    livemodels: dict[str, Any] = Field(default_factory=dict)


class SystemStatus(BaseModel):
    version: str
    status: str
    conversations_total: int
    queue_size: int
    current_lora: str | None
    engine: dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    feedback: Literal["positive", "negative"] | None = None
    correction: str | None = None


class WorkerTriggerRequest(BaseModel):
    force: bool = False


class PromoteRequest(BaseModel):
    path: str
    force: bool = Field(False, description="Promote even if the adapter's evaluation failed.")
