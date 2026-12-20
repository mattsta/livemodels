"""
Training data formatter.

Converts conversations into :class:`TrainingExample` objects, one per assistant
turn, with up to ``max_context_turns`` preceding messages as context.

Every example carries two views of the same data:

* **Structured** (``messages`` + ``response``): the chat context as role/content
  dicts and the raw target text. This is the source of truth for training in
  ``auto`` format, where the *model's own tokenizer chat template* renders the
  text. Using the same template for training and inference avoids train/serve
  skew (an adapter trained on ChatML but served with a Llama template learns a
  format it never sees at inference time).
* **Text** (``prompt`` + ``completion``): a flat string rendering used by
  filters, deduplication, similarity scoring, human review, and the legacy
  explicit templates (``chatml``, ``llama``, ``alpaca``, ``zephyr``).

Transformations that change content (e.g. PII redaction) must go through
:meth:`TrainingExample.map_text` so both views stay consistent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from livemodels.core.conversation import Conversation, Message


class ChatFormat(Enum):
    """Supported prompt formats for training data."""

    AUTO = "auto"  # Use the base model's tokenizer chat template (recommended)
    CHATML = "chatml"  # <|im_start|>role\ncontent<|im_end|>
    LLAMA = "llama"  # [INST] content [/INST]
    ALPACA = "alpaca"  # ### Instruction:\n### Response:
    ZEPHYR = "zephyr"  # <|user|>\n<|assistant|>\n


@dataclass
class TrainingExample:
    """
    One prompt/completion training example with provenance.

    Attributes:
        prompt: Flat text rendering of the context (see module docstring)
        completion: Flat text rendering of the target response
        conversation_id: Source conversation ID
        message_id: Source assistant message ID
        metadata: Provenance and quality signals (feedback, outcome, format, ...)
        messages: Structured chat context (role/content dicts), if known
        response: Raw target response text, if known
    """

    prompt: str
    completion: str
    conversation_id: str
    message_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, str]] | None = None
    response: str | None = None

    def __len__(self) -> int:
        """Return total character length of example."""
        return len(self.prompt) + len(self.completion)

    @property
    def format(self) -> ChatFormat | None:
        """The format this example was rendered with, if recorded."""
        value = self.metadata.get("format")
        if not value:
            return None
        try:
            return ChatFormat(value)
        except ValueError:
            return None

    @property
    def target_text(self) -> str:
        """Raw response text (falls back to the rendered completion)."""
        return self.response if self.response is not None else self.completion

    def map_text(self, fn: Callable[[str], str]) -> TrainingExample:
        """Return a copy with ``fn`` applied to every piece of user-visible text."""
        messages = None
        if self.messages is not None:
            messages = [{**m, "content": fn(m.get("content", ""))} for m in self.messages]
        return replace(
            self,
            prompt=fn(self.prompt),
            completion=fn(self.completion),
            messages=messages,
            response=fn(self.response) if self.response is not None else None,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        data: dict[str, Any] = {
            "prompt": self.prompt,
            "completion": self.completion,
            "conversation_id": self.conversation_id,
            "message_id": self.message_id,
            "metadata": self.metadata,
        }
        if self.messages is not None:
            data["messages"] = self.messages
        if self.response is not None:
            data["response"] = self.response
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingExample:
        """Create from dictionary (tolerates older payloads without structured fields)."""
        return cls(
            prompt=data["prompt"],
            completion=data["completion"],
            conversation_id=data["conversation_id"],
            message_id=data["message_id"],
            metadata=dict(data.get("metadata") or {}),
            messages=data.get("messages"),
            response=data.get("response"),
        )


# Metadata keys copied from conversation metadata onto each example (target <- sources).
_CONVERSATION_METADATA_KEYS: dict[str, tuple[str, ...]] = {
    "persona": ("persona", "personality"),
    "persona_experiment": ("persona_experiment",),
    "lora": ("lora", "lora_variant"),
    "lora_experiment": ("lora_experiment",),
}

# Message metadata keys promoted to top-level example metadata.
_MESSAGE_METADATA_KEYS = ("policy", "multistream")


def _is_synthetic(message: Message) -> bool:
    """Messages generated by LiveModels itself (e.g. policy clarifications) are never trained on."""
    meta = message.metadata or {}
    policy = meta.get("policy")
    return bool(meta.get("synthetic") or (isinstance(policy, dict) and policy.get("synthetic")))


def render_plain_transcript(messages: list[dict[str, str]]) -> str:
    """Render messages as a neutral ``role: content`` transcript ending in ``assistant:``."""
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    lines.append("assistant:")
    return "\n".join(lines)


class TrainingFormatter:
    """
    Formats conversations into training examples.

    Example:
        >>> formatter = TrainingFormatter()  # auto: use the model's chat template
        >>> examples = formatter.format_conversation(conversation)
        >>> examples[0].messages
        [{'role': 'user', 'content': 'Hello'}]
    """

    def __init__(
        self,
        format: ChatFormat = ChatFormat.AUTO,
        max_context_turns: int = 10,
        include_system_prompt: bool = True,
        apply_corrections: bool = True,
    ):
        """
        Args:
            format: Prompt format (``AUTO`` uses the tokenizer's chat template at train time)
            max_context_turns: Maximum previous messages to include as context
            include_system_prompt: Whether to include system messages in context
            apply_corrections: Train on the user's correction instead of the original reply
        """
        self.format = format
        self.max_context_turns = max_context_turns
        self.include_system_prompt = include_system_prompt
        self.apply_corrections = apply_corrections

    def format_conversation(self, conversation: Conversation) -> list[TrainingExample]:
        """Create one training example per assistant message."""
        return [
            self._build_example(conversation, index)
            for index, message in enumerate(conversation.messages)
            if message.role == "assistant" and not _is_synthetic(message)
        ]

    def format_single_turn(
        self,
        conversation: Conversation,
        message: Message,
    ) -> TrainingExample | None:
        """Format one assistant message; returns None for non-assistant/unknown messages."""
        if message.role != "assistant" or _is_synthetic(message):
            return None
        for index, candidate in enumerate(conversation.messages):
            if candidate is message or candidate.id == message.id:
                return self._build_example(conversation, index)
        return None

    def context_messages(self, conversation: Conversation, index: int) -> list[Message]:
        """The context window preceding message ``index`` after system-prompt filtering."""
        start = max(0, index - self.max_context_turns)
        context = conversation.messages[start:index]
        if not self.include_system_prompt:
            context = [m for m in context if m.role != "system"]
        return context

    # ------------------------------------------------------------------ internals

    def _build_example(self, conversation: Conversation, index: int) -> TrainingExample:
        message = conversation.messages[index]
        context = self.context_messages(conversation, index)

        response = message.content
        completion_source = "assistant"
        if self.apply_corrections and message.correction:
            response = message.correction
            completion_source = "correction"

        structured = [{"role": m.role, "content": m.content} for m in context]
        metadata = self._build_metadata(
            conversation, message, index, len(context), completion_source
        )

        return TrainingExample(
            prompt=self._format_context(context),
            completion=self._format_completion(response),
            conversation_id=conversation.id,
            message_id=message.id,
            metadata=metadata,
            messages=structured,
            response=response,
        )

    def _build_metadata(
        self,
        conversation: Conversation,
        message: Message,
        index: int,
        context_length: int,
        completion_source: str,
    ) -> dict[str, Any]:
        conv_meta = conversation.metadata or {}
        metadata: dict[str, Any] = {
            "turn_index": index,
            "context_length": context_length,
            "feedback": message.feedback,
            "has_correction": message.correction is not None,
            "completion_source": completion_source,
            "conversation_outcome": conversation.outcome,
            "format": self.format.value,
        }
        if message.metadata:
            metadata["message_metadata"] = message.metadata
            for key in _MESSAGE_METADATA_KEYS:
                if key in message.metadata:
                    metadata[key] = message.metadata[key]
        for target, sources in _CONVERSATION_METADATA_KEYS.items():
            value = next((conv_meta.get(s) for s in sources if conv_meta.get(s)), None)
            if value:
                metadata[target] = value
        return metadata

    def _format_context(self, messages: list[Message]) -> str:
        if self.format == ChatFormat.AUTO:
            return render_plain_transcript(
                [{"role": m.role, "content": m.content} for m in messages]
            )
        if self.format == ChatFormat.CHATML:
            return (
                "".join(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages)
                + "<|im_start|>assistant\n"
            )
        if self.format == ChatFormat.LLAMA:
            result = ""
            for i, m in enumerate(messages):
                if m.role == "user":
                    result += f"[INST] {m.content} [/INST] "
                elif m.role == "assistant":
                    result += f"{m.content}</s>"
                elif m.role == "system" and i == 0:
                    result += f"<<SYS>>\n{m.content}\n<</SYS>>\n\n"
            return result
        if self.format == ChatFormat.ALPACA:
            users = [m for m in messages if m.role == "user"]
            if users:
                return f"### Instruction:\n{users[-1].content}\n\n### Response:\n"
            return "### Response:\n"
        if self.format == ChatFormat.ZEPHYR:
            return "".join(f"<|{m.role}|>\n{m.content}</s>\n" for m in messages) + "<|assistant|>\n"
        raise ValueError(f"Unsupported format: {self.format}")

    def _format_completion(self, content: str) -> str:
        if self.format == ChatFormat.AUTO:
            return content
        if self.format == ChatFormat.CHATML:
            return f"{content}<|im_end|>\n"
        if self.format in (ChatFormat.LLAMA, ChatFormat.ZEPHYR):
            return f"{content}</s>\n"
        if self.format == ChatFormat.ALPACA:
            return f"{content}\n"
        raise ValueError(f"Unsupported format: {self.format}")


def response_template_for(fmt: ChatFormat | None) -> str | None:
    """Marker preceding the assistant response for explicit (non-auto) formats."""
    return (
        {
            ChatFormat.CHATML: "<|im_start|>assistant\n",
            ChatFormat.LLAMA: "[/INST] ",
            ChatFormat.ALPACA: "### Response:\n",
            ChatFormat.ZEPHYR: "<|assistant|>\n",
        }.get(fmt)
        if fmt
        else None
    )
