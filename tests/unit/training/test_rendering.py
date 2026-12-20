"""Rendering examples into TRL records and loss masks."""

from livemodels.training.formatter import ChatFormat, TrainingExample
from livemodels.training.rendering import dpo_record, sft_record, sft_records, tokenize_for_loss


class _CharTokenizer:
    """Toy tokenizer: one token per character; optional chat template."""

    eos_token = "|"

    def __init__(self, template: bool) -> None:
        self.chat_template = "{{x}}" if template else None

    def _render(self, messages: list[dict[str, str]], gen: bool) -> str:
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if gen else "")

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, return_dict=False
    ):
        if messages and messages[-1]["role"] == "assistant" and not add_generation_prompt:
            text = self._render(messages[:-1], True) + messages[-1]["content"] + "|"
        else:
            text = self._render(messages, add_generation_prompt)
        if not tokenize:
            return text
        ids = [ord(c) for c in text]
        return {"input_ids": ids} if return_dict else ids

    def __call__(self, text: str):
        return {"input_ids": [ord(c) for c in text]}


def _example(fmt: str = "auto") -> TrainingExample:
    return TrainingExample(
        prompt="PROMPT",
        completion="ANSWER<end>",
        conversation_id="c",
        message_id="m",
        metadata={"format": fmt},
        messages=[{"role": "user", "content": "hi"}],
        response="yo",
    )


def test_auto_format_uses_conversational_records() -> None:
    record = sft_record(_example(), ChatFormat.AUTO, _CharTokenizer(template=True))
    assert record == {
        "prompt": [{"role": "user", "content": "hi"}],
        "completion": [{"role": "assistant", "content": "yo"}],
    }


def test_explicit_format_uses_rendered_text() -> None:
    record = sft_record(_example("chatml"), ChatFormat.CHATML, _CharTokenizer(template=True))
    assert record == {"prompt": "PROMPT", "completion": "ANSWER<end>"}


def test_auto_without_template_falls_back_to_transcript() -> None:
    record = sft_record(_example(), ChatFormat.AUTO, _CharTokenizer(template=False))
    assert isinstance(record["prompt"], str) and record["prompt"].endswith("assistant:")
    assert record["completion"] == " yo"


def test_mixed_shapes_rejected() -> None:
    import pytest

    tok = _CharTokenizer(template=True)
    with pytest.raises(ValueError, match="Mixed"):
        sft_records([_example(), _example("chatml")], None, tok)


def test_loss_mask_covers_only_completion() -> None:
    tok = _CharTokenizer(template=True)
    ids, mask = tokenize_for_loss(sft_record(_example(), ChatFormat.AUTO, tok), tok)
    prompt_len = len("<user>hi<assistant>")
    assert mask[:prompt_len] == [0] * prompt_len
    assert "".join(chr(i) for i, m in zip(ids, mask, strict=True) if m) == "yo|"


def test_text_record_appends_eos_once() -> None:
    tok = _CharTokenizer(template=False)
    ids, mask = tokenize_for_loss({"prompt": "P:", "completion": "done|"}, tok)
    assert "".join(chr(i) for i, m in zip(ids, mask, strict=True) if m) == "done|"


def test_dpo_record_uses_prompt_messages_when_available() -> None:
    tok = _CharTokenizer(template=True)
    meta = {"prompt_messages": [{"role": "user", "content": "q"}], "format": "auto"}
    record = dpo_record("q-text", "good", "bad", meta, tok)
    assert record["prompt"] == [{"role": "user", "content": "q"}]
    assert record["chosen"] == [{"role": "assistant", "content": "good"}]
    legacy = dpo_record("q-text", "good", "bad", {"format": "chatml"}, tok)
    assert legacy == {"prompt": "q-text", "chosen": "good", "rejected": "bad"}
