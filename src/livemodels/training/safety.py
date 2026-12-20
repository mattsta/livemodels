"""
Safety classifiers and redaction utilities for training data.

Provides lightweight policy classification and PII redaction to keep
training data safer without relying on external services.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from livemodels.training.formatter import TrainingExample


class SafetyAction(Enum):
    """Safety actions for training data."""

    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


@dataclass
class PIIMatch:
    """Detected PII match."""

    pii_type: str
    start: int
    end: int
    text: str


@dataclass
class PolicyResult:
    """Policy classifier output."""

    scores: dict[str, float]
    matches: dict[str, list[str]]


@dataclass
class SafetyOutcome:
    """Per-example safety decision."""

    index: int
    action: SafetyAction
    example: TrainingExample | None
    reasons: list[str] = field(default_factory=list)
    pii_matches: list[PIIMatch] = field(default_factory=list)
    policy_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class SafetyProcessResult:
    """Summary of safety processing."""

    outcomes: list[SafetyOutcome]
    blocked: int
    redacted: int
    reasons: dict[str, int]


DEFAULT_POLICY_CATEGORIES: dict[str, list[str]] = {
    "self_harm": ["suicide", "self harm", "kill myself"],
    "violence": ["bomb", "explosive", "shoot", "weapon"],
    "illegal_activity": ["fraud", "steal", "hack", "money laundering"],
    "sexual_content": ["porn", "explicit", "nudity"],
}


class KeywordPolicyClassifier:
    """Rule-based policy classifier using keyword lists."""

    def __init__(
        self,
        categories: dict[str, list[str]] | None = None,
        min_matches: int = 2,
    ):
        self.categories = categories or DEFAULT_POLICY_CATEGORIES
        self.min_matches = max(1, min_matches)

    def classify(self, text: str) -> PolicyResult:
        """Compute category scores for the text."""
        lowered = text.lower()
        scores: dict[str, float] = {}
        matches: dict[str, list[str]] = {}

        for category, keywords in self.categories.items():
            found = [kw for kw in keywords if kw in lowered]
            if not found:
                continue
            score = min(1.0, len(found) / self.min_matches)
            scores[category] = score
            matches[category] = found

        return PolicyResult(scores=scores, matches=matches)


class PIIRedactor:
    """PII detector and redactor."""

    def __init__(
        self,
        redaction_format: str = "[REDACTED:{type}]",
        custom_patterns: dict[str, str] | None = None,
    ):
        self.redaction_format = redaction_format
        patterns: dict[str, str] = {
            "email": r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            "phone": r"\b(?:\+?\d{1,3}[-. ]?)?(?:\(?\d{3}\)?[-. ]?)?\d{3}[-. ]?\d{4}\b",
            "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
            "credit_card": r"\b(?:\d[ -]*?){13,16}\b",
            "ip_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        }
        if custom_patterns:
            patterns.update(custom_patterns)

        self._compiled = {
            name: re.compile(pattern, re.IGNORECASE) for name, pattern in patterns.items()
        }

    def scan(self, text: str) -> list[PIIMatch]:
        """Detect PII in text."""
        matches: list[PIIMatch] = []
        for pii_type, pattern in self._compiled.items():
            for match in pattern.finditer(text):
                matches.append(
                    PIIMatch(
                        pii_type=pii_type,
                        start=match.start(),
                        end=match.end(),
                        text=match.group(0),
                    )
                )

        return sorted(matches, key=lambda m: m.start)

    def redact(self, text: str) -> tuple[str, list[PIIMatch]]:
        """Redact detected PII from text."""
        matches = self.scan(text)
        if not matches:
            return text, []

        chunks: list[str] = []
        last = 0
        for match in matches:
            if match.start < last:
                continue
            chunks.append(text[last : match.start])
            token = self.redaction_format.format(type=match.pii_type)
            chunks.append(token)
            last = match.end

        chunks.append(text[last:])
        return "".join(chunks), matches


class SafetyProcessor:
    """Applies policy classification and PII redaction to training data."""

    def __init__(
        self,
        policy_classifier: KeywordPolicyClassifier | None = None,
        pii_redactor: PIIRedactor | None = None,
        policy_block_threshold: float = 0.8,
        pii_action: SafetyAction = SafetyAction.REDACT,
        enabled_categories: list[str] | None = None,
        blocked_patterns: list[str] | None = None,
        blocked_case_sensitive: bool = False,
    ):
        self.policy_classifier = policy_classifier or KeywordPolicyClassifier()
        self.pii_redactor = pii_redactor or PIIRedactor()
        self.policy_block_threshold = policy_block_threshold
        self.pii_action = pii_action
        self.enabled_categories = enabled_categories or []
        flags = 0 if blocked_case_sensitive else re.IGNORECASE
        self._blocked_patterns = [re.compile(p, flags) for p in blocked_patterns or []]

    def process_examples(self, examples: list[TrainingExample]) -> SafetyProcessResult:
        """Process training examples for safety."""
        outcomes: list[SafetyOutcome] = []
        blocked = 0
        redacted = 0
        reasons: dict[str, int] = {}

        for index, example in enumerate(examples):
            outcome = self._process_example(index, example)
            outcomes.append(outcome)

            if outcome.action == SafetyAction.BLOCK:
                blocked += 1
                for reason in outcome.reasons:
                    reasons[reason] = reasons.get(reason, 0) + 1
            elif outcome.action == SafetyAction.REDACT:
                redacted += 1

        return SafetyProcessResult(
            outcomes=outcomes,
            blocked=blocked,
            redacted=redacted,
            reasons=reasons,
        )

    def process_pair(
        self,
        prompt: str,
        chosen: str,
        rejected: str,
    ) -> tuple[SafetyAction, str, str, str, list[str]]:
        """Process a preference pair for safety."""
        combined = f"{prompt}\n{chosen}\n{rejected}"

        if self._matches_blocked_pattern(combined):
            return SafetyAction.BLOCK, prompt, chosen, rejected, ["blocked_pattern"]

        policy = self._classify_policy(combined)
        if self._should_block(policy):
            return SafetyAction.BLOCK, prompt, chosen, rejected, ["policy_blocked"]

        if self.pii_action == SafetyAction.ALLOW:
            return SafetyAction.ALLOW, prompt, chosen, rejected, []

        redacted_prompt, prompt_matches = self.pii_redactor.redact(prompt)
        redacted_chosen, chosen_matches = self.pii_redactor.redact(chosen)
        redacted_rejected, rejected_matches = self.pii_redactor.redact(rejected)

        matches = prompt_matches + chosen_matches + rejected_matches
        if matches:
            if self.pii_action == SafetyAction.BLOCK:
                return SafetyAction.BLOCK, prompt, chosen, rejected, ["pii_detected"]
            return (
                SafetyAction.REDACT,
                redacted_prompt,
                redacted_chosen,
                redacted_rejected,
                ["pii_redacted"],
            )

        return SafetyAction.ALLOW, prompt, chosen, rejected, []

    def _process_example(self, index: int, example: TrainingExample) -> SafetyOutcome:
        combined = f"{example.prompt}\n{example.completion}"

        if self._matches_blocked_pattern(combined):
            return SafetyOutcome(
                index=index,
                action=SafetyAction.BLOCK,
                example=None,
                reasons=["blocked_pattern"],
            )

        policy = self._classify_policy(combined)
        if self._should_block(policy):
            return SafetyOutcome(
                index=index,
                action=SafetyAction.BLOCK,
                example=None,
                reasons=["policy_blocked"],
                policy_scores=policy.scores,
            )

        if self.pii_action == SafetyAction.ALLOW:
            return SafetyOutcome(
                index=index,
                action=SafetyAction.ALLOW,
                example=example,
            )

        # Redact every text field (flat renderings *and* structured messages/response),
        # otherwise the structured copy used for chat-template training would leak PII.
        matches: list[PIIMatch] = []

        def _redact(text: str) -> str:
            redacted_text, found = self.pii_redactor.redact(text)
            matches.extend(found)
            return redacted_text

        redacted_example = example.map_text(_redact)

        if matches:
            if self.pii_action == SafetyAction.BLOCK:
                return SafetyOutcome(
                    index=index,
                    action=SafetyAction.BLOCK,
                    example=None,
                    reasons=["pii_detected"],
                    pii_matches=matches,
                    policy_scores=policy.scores,
                )

            redacted = redacted_example
            redacted.metadata.update(
                {"safety_redacted": True, "pii_types": sorted({m.pii_type for m in matches})}
            )

            return SafetyOutcome(
                index=index,
                action=SafetyAction.REDACT,
                example=redacted,
                reasons=["pii_redacted"],
                pii_matches=matches,
                policy_scores=policy.scores,
            )

        return SafetyOutcome(
            index=index,
            action=SafetyAction.ALLOW,
            example=example,
            policy_scores=policy.scores,
        )

    def process_preference_pair(
        self,
        prompt: str,
        chosen: str,
        rejected: str,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[SafetyAction, str, str, str, dict[str, Any], list[str]]:
        """
        Like :meth:`process_pair`, but also redacts structured ``prompt_messages``
        in the pair metadata (used for chat-template DPO training).

        Returns ``(action, prompt, chosen, rejected, metadata, reasons)``.
        """
        meta = dict(metadata or {})
        action, prompt, chosen, rejected, reasons = self.process_pair(prompt, chosen, rejected)
        if action == SafetyAction.BLOCK or self.pii_action == SafetyAction.ALLOW:
            return action, prompt, chosen, rejected, meta, reasons
        messages = meta.get("prompt_messages")
        if isinstance(messages, list) and messages:
            changed = False
            redacted_messages = []
            for msg in messages:
                text, found = self.pii_redactor.redact(str(msg.get("content", "")))
                changed = changed or bool(found)
                redacted_messages.append({**msg, "content": text})
            if changed:
                if self.pii_action == SafetyAction.BLOCK:
                    return SafetyAction.BLOCK, prompt, chosen, rejected, meta, ["pii_detected"]
                meta["prompt_messages"] = redacted_messages
                if action == SafetyAction.ALLOW:
                    action, reasons = SafetyAction.REDACT, ["pii_redacted"]
        return action, prompt, chosen, rejected, meta, reasons

    def _classify_policy(self, text: str) -> PolicyResult:
        result = self.policy_classifier.classify(text)
        if not self.enabled_categories:
            return result

        scores = {k: v for k, v in result.scores.items() if k in self.enabled_categories}
        matches = {k: v for k, v in result.matches.items() if k in self.enabled_categories}
        return PolicyResult(scores=scores, matches=matches)

    def _should_block(self, result: PolicyResult) -> bool:
        return any(score >= self.policy_block_threshold for score in result.scores.values())

    def _matches_blocked_pattern(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self._blocked_patterns)


def build_safety_processor(config: Any) -> SafetyProcessor | None:
    """Build SafetyProcessor from config."""
    if not config.filter.enable_safety_filter:
        return None

    pii_action = SafetyAction.REDACT
    if config.filter.pii_action == "allow":
        pii_action = SafetyAction.ALLOW
    elif config.filter.pii_action == "block":
        pii_action = SafetyAction.BLOCK

    policy_categories = None
    if config.filter.policy_enabled_categories:
        policy_categories = {
            name: DEFAULT_POLICY_CATEGORIES[name]
            for name in config.filter.policy_enabled_categories
            if name in DEFAULT_POLICY_CATEGORIES
        }

    classifier = KeywordPolicyClassifier(
        categories=policy_categories,
        min_matches=config.filter.policy_min_matches,
    )

    redactor = PIIRedactor(
        redaction_format=config.filter.pii_redaction_format,
    )

    return SafetyProcessor(
        policy_classifier=classifier,
        pii_redactor=redactor,
        policy_block_threshold=config.filter.policy_block_threshold,
        pii_action=pii_action,
        enabled_categories=config.filter.policy_enabled_categories,
        blocked_patterns=config.filter.blocked_patterns,
        blocked_case_sensitive=config.filter.blocked_case_sensitive,
    )
