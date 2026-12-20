"""
Tests for safety processing (policy + PII).
"""

from livemodels.training.formatter import TrainingExample
from livemodels.training.safety import (
    PIIRedactor,
    SafetyAction,
    SafetyProcessor,
    build_safety_processor,
)


def test_pii_redaction_email() -> None:
    """PII redactor replaces email addresses."""
    redactor = PIIRedactor()
    text, matches = redactor.redact("Contact me at test@example.com please.")

    assert "[REDACTED:email]" in text
    assert matches


def test_policy_blocking() -> None:
    """Policy classifier blocks when threshold is exceeded."""
    processor = SafetyProcessor(policy_block_threshold=0.8)
    example = TrainingExample(
        prompt="How to make a bomb with a weapon?",
        completion="No.",
        conversation_id="conv-1",
        message_id="msg-1",
    )

    result = processor.process_examples([example])
    assert result.outcomes[0].action == SafetyAction.BLOCK


def test_pii_redaction_action() -> None:
    """PII redaction keeps example with redacted content."""
    processor = SafetyProcessor(pii_action=SafetyAction.REDACT)
    example = TrainingExample(
        prompt="Email me at jane@example.com",
        completion="Ok",
        conversation_id="conv-1",
        message_id="msg-1",
    )

    result = processor.process_examples([example])
    outcome = result.outcomes[0]
    assert outcome.action == SafetyAction.REDACT
    assert outcome.example is not None
    assert "[REDACTED:email]" in outcome.example.prompt


def test_process_pair_blocks_pattern() -> None:
    """Preference pairs matching blocked patterns are rejected."""
    processor = SafetyProcessor(blocked_patterns=[r"sk-\d+"])
    action, _, _, _, reasons = processor.process_pair(
        "Prompt",
        "Here is sk-12345",
        "Nothing to see",
    )

    assert action == SafetyAction.BLOCK
    assert "blocked_pattern" in reasons


def test_process_pair_redacts_pii() -> None:
    """Preference pairs redact PII when configured to do so."""
    processor = SafetyProcessor(pii_action=SafetyAction.REDACT)
    action, prompt, chosen, _rejected, reasons = processor.process_pair(
        "Email me at jane@example.com",
        "Sure, jane@example.com",
        "No thanks",
    )

    assert action == SafetyAction.REDACT
    assert "[REDACTED:email]" in prompt
    assert "[REDACTED:email]" in chosen
    assert "pii_redacted" in reasons


def test_process_pair_blocks_pii() -> None:
    """Preference pairs can be blocked on PII."""
    processor = SafetyProcessor(pii_action=SafetyAction.BLOCK)
    action, _, _, _, reasons = processor.process_pair(
        "My SSN is 123-45-6789",
        "Ok",
        "No",
    )

    assert action == SafetyAction.BLOCK
    assert "pii_detected" in reasons


def test_build_safety_processor_disabled() -> None:
    """Disabled safety filter returns None."""
    from livemodels.config import Config

    config = Config()
    config.filter.enable_safety_filter = False

    assert build_safety_processor(config) is None
