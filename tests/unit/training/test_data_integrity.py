"""Formatter structured fields, synthetic exclusion, PII redaction coverage, batch dedupe."""

from livemodels.core.conversation import Conversation
from livemodels.training.filters import DeduplicationFilter
from livemodels.training.formatter import ChatFormat, TrainingExample, TrainingFormatter
from livemodels.training.safety import SafetyAction, SafetyProcessor


def _conversation() -> Conversation:
    conv = Conversation()
    conv.add_message("system", "Be brief.")
    conv.add_message("user", "My email is jane@example.com. Help?")
    reply = conv.add_message("assistant", "Sure, I'll email jane@example.com")
    reply.correction = "I can't email you, but here's how to fix it."
    return conv


def test_auto_format_carries_structured_messages_and_correction() -> None:
    (example,) = TrainingFormatter().format_conversation(_conversation())
    assert example.metadata["format"] == "auto"
    assert [m["role"] for m in example.messages or []] == ["system", "user"]
    assert example.response == "I can't email you, but here's how to fix it."
    assert example.completion == example.response  # no template tokens in auto mode
    assert example.metadata["completion_source"] == "correction"


def test_explicit_format_still_renders_template() -> None:
    (example,) = TrainingFormatter(format=ChatFormat.CHATML).format_conversation(_conversation())
    assert example.prompt.endswith("<|im_start|>assistant\n")
    assert example.completion.endswith("<|im_end|>\n")


def test_synthetic_messages_are_never_training_data() -> None:
    conv = Conversation()
    conv.add_message("user", "do the thing")
    reply = conv.add_message("assistant", "Could you clarify?")
    reply.metadata["policy"] = {"synthetic": True}
    formatter = TrainingFormatter()
    assert formatter.format_conversation(conv) == []
    assert formatter.format_single_turn(conv, reply) is None


def test_from_dict_accepts_legacy_payloads() -> None:
    legacy = {"prompt": "p", "completion": "c", "conversation_id": "x", "message_id": "y"}
    example = TrainingExample.from_dict(legacy)
    assert example.messages is None and example.target_text == "c"
    assert TrainingExample.from_dict(example.to_dict()) == example


def test_pii_redaction_covers_structured_fields() -> None:
    (example,) = TrainingFormatter().format_conversation(_conversation())
    result = SafetyProcessor(pii_action=SafetyAction.REDACT).process_examples([example])
    redacted = result.outcomes[0].example
    assert redacted is not None
    everything = " ".join(
        [redacted.prompt, redacted.completion, redacted.response or ""]
        + [m["content"] for m in redacted.messages or []]
    )
    assert "jane@example.com" not in everything
    assert redacted.metadata["safety_redacted"] is True
    assert "jane@example.com" in example.messages[1]["content"]  # original untouched


def test_pair_redaction_covers_prompt_messages() -> None:
    processor = SafetyProcessor(pii_action=SafetyAction.REDACT)
    meta = {"prompt_messages": [{"role": "user", "content": "call 202-555-0143"}]}
    action, _, _, _, new_meta, _ = processor.process_preference_pair("q", "a", "b", meta)
    assert action == SafetyAction.REDACT
    assert "202-555-0143" not in new_meta["prompt_messages"][0]["content"]


def _ex(text: str, i: int) -> TrainingExample:
    return TrainingExample(prompt=text, completion="ok", conversation_id="c", message_id=str(i))


def test_dedupe_is_batch_scoped() -> None:
    dedupe = DeduplicationFilter()
    batch = [_ex("same", 1), _ex("same", 2)]
    assert len(dedupe.filter(batch)) == 1
    # A later batch containing the same text (e.g. a released item) is not rejected.
    assert len(dedupe.filter([_ex("same", 3)])) == 1


def test_dedupe_near_duplicates_with_threshold() -> None:
    dedupe = DeduplicationFilter(similarity_threshold=0.8)
    batch = [
        _ex("How do I reset my password on the website?", 1),
        _ex("How do I reset my password on the website!", 2),
        _ex("What's the capital of France?", 3),
    ]
    kept = dedupe.filter(batch)
    assert [e.message_id for e in kept] == ["1", "3"]
