"""
Rendering training data into trainer-ready records and token/label tensors.

This is the single place that decides how a :class:`TrainingExample` or
:class:`PreferencePair` becomes model input. Training (SFT/DPO/consolidation
replay) and evaluation (held-out loss) both use it, so the loss we measure is
computed on exactly the token sequence the trainer optimized.

Two record shapes are produced, matching TRL's dataset formats:

* **conversational** (``auto`` format and the tokenizer has a chat template):
  ``{"prompt": [messages...], "completion": [{"role": "assistant", ...}]}``.
  TRL applies the model's own chat template, so training matches inference.
* **text** (explicit legacy formats, or models without a chat template):
  ``{"prompt": str, "completion": str}``.

In both cases only completion tokens contribute to the loss unless
``train_on_inputs`` is set.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from livemodels.modeling import has_chat_template
from livemodels.training.formatter import ChatFormat, TrainingExample, render_plain_transcript


def _uses_chat_template(fmt: ChatFormat | None, tokenizer: Any) -> bool:
    return fmt in (None, ChatFormat.AUTO) and has_chat_template(tokenizer)


def _example_messages(example: TrainingExample) -> list[dict[str, str]]:
    if example.messages:
        return [{"role": m["role"], "content": m["content"]} for m in example.messages]
    # Legacy payloads without structured context: treat the rendered prompt as one user turn.
    return [{"role": "user", "content": example.prompt}]


def sft_record(example: TrainingExample, fmt: ChatFormat | None, tokenizer: Any) -> dict[str, Any]:
    """Convert one example into a TRL prompt-completion record."""
    fmt = fmt or example.format
    if _uses_chat_template(fmt, tokenizer):
        return {
            "prompt": _example_messages(example),
            "completion": [{"role": "assistant", "content": example.target_text}],
        }
    if fmt in (None, ChatFormat.AUTO):
        # No chat template available: fall back to a neutral transcript.
        prompt = render_plain_transcript(_example_messages(example))
        return {"prompt": prompt, "completion": " " + example.target_text}
    return {"prompt": example.prompt, "completion": example.completion}


def sft_records(
    examples: Sequence[TrainingExample], fmt: ChatFormat | None, tokenizer: Any
) -> list[dict[str, Any]]:
    """Convert examples, guaranteeing a single record shape (TRL cannot mix them)."""
    records = [sft_record(ex, fmt, tokenizer) for ex in examples]
    shapes = {isinstance(r["prompt"], list) for r in records}
    if len(shapes) > 1:
        raise ValueError(
            "Mixed conversational/text training examples in one batch; "
            "use a single training.chat_format for all data"
        )
    return records


def dpo_record(
    prompt: str,
    chosen: str,
    rejected: str,
    metadata: dict[str, Any] | None,
    tokenizer: Any,
) -> dict[str, Any]:
    """Convert a preference pair into a TRL DPO record."""
    meta = metadata or {}
    prompt_messages = meta.get("prompt_messages")
    fmt_value = meta.get("format")
    fmt = ChatFormat(fmt_value) if fmt_value in {f.value for f in ChatFormat} else None
    if prompt_messages and _uses_chat_template(fmt, tokenizer):
        return {
            "prompt": [{"role": m["role"], "content": m["content"]} for m in prompt_messages],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        }
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def _as_ids(value: Any) -> list[int]:
    if isinstance(value, dict) or hasattr(value, "keys"):
        value = value["input_ids"]
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(v) for v in value]


def tokenize_for_loss(
    record: dict[str, Any], tokenizer: Any, *, max_length: int | None = None
) -> tuple[list[int], list[int]]:
    """
    Tokenize a prompt-completion record exactly as TRL's SFTTrainer does.

    Returns ``(input_ids, completion_mask)`` where ``completion_mask[i] == 1``
    marks tokens that contribute to the loss.
    """
    prompt = record["prompt"]
    completion = record["completion"]
    if isinstance(prompt, list):
        prompt_ids = _as_ids(
            tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        )
        full_ids = _as_ids(
            tokenizer.apply_chat_template(prompt + completion, tokenize=True, return_dict=True)
        )
    else:
        eos = tokenizer.eos_token or ""
        if eos and not completion.endswith(eos):
            completion = completion + eos
        prompt_ids = _as_ids(tokenizer(text=prompt)["input_ids"])
        full_ids = _as_ids(tokenizer(text=prompt + completion)["input_ids"])

    # Same as TRL >= 1.x: the completion starts where the prompt-alone and prompt+completion
    # tokenizations diverge (some chat templates render the generation prompt differently).
    n_prompt = _common_prefix(prompt_ids, full_ids)
    mask = [0] * n_prompt + [1] * (len(full_ids) - n_prompt)
    if max_length is not None and len(full_ids) > max_length:
        # Keep the *end* so completion tokens survive long contexts (evaluation only;
        # what's dropped is distant prompt context, which carries no loss).
        full_ids, mask = full_ids[-max_length:], mask[-max_length:]
    return full_ids, mask


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def generation_prompt(example: TrainingExample, fmt: ChatFormat | None, tokenizer: Any) -> str:
    """The text to feed ``generate()`` for this example's context (used by smoke checks)."""
    fmt = fmt or example.format
    if _uses_chat_template(fmt, tokenizer):
        rendered = tokenizer.apply_chat_template(
            _example_messages(example), tokenize=False, add_generation_prompt=True
        )
        return str(rendered)
    if fmt in (None, ChatFormat.AUTO):
        return render_plain_transcript(_example_messages(example))
    return example.prompt
