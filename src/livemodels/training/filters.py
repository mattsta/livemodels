"""
Quality filtering for training data.

Implements a multi-stage filtering pipeline to ensure only high-quality
examples are used for training. Follows the Chain of Responsibility pattern
for composable filtering logic.

Design Principles:
- Single Responsibility: Each filter has one specific quality check
- Open/Closed: Easy to add new filters without modifying existing
- Composability: Filters can be chained in any order
- Observable: Filters report why examples were rejected
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from livemodels.training.formatter import TrainingExample


@dataclass
class FilterResult:
    """
    Result of a filter operation.

    Attributes:
        passed: Whether the example passed the filter
        score: Quality score (0.0 to 1.0)
        reason: Explanation if rejected
    """

    passed: bool
    score: float
    reason: str | None = None


class QualityFilter(ABC):
    """
    Abstract base class for quality filters.

    Filters examine training examples and determine if they should be
    included in the training set. Each filter focuses on one quality aspect.

    Example:
        >>> filter = LengthFilter(min_length=10)
        >>> result = filter.evaluate(example)
        >>> if result.passed:
        >>>     # Include in training
    """

    @abstractmethod
    def evaluate(self, example: TrainingExample) -> FilterResult:
        """
        Evaluate an example's quality.

        Args:
            example: Training example to evaluate

        Returns:
            FilterResult with pass/fail and score
        """
        pass

    def filter(self, examples: list[TrainingExample]) -> list[TrainingExample]:
        """
        Filter a list of examples.

        Args:
            examples: Examples to filter

        Returns:
            Examples that passed the filter
        """
        return [ex for ex in examples if self.evaluate(ex).passed]

    def filter_with_scores(
        self,
        examples: list[TrainingExample],
    ) -> list[tuple[TrainingExample, FilterResult]]:
        """
        Filter examples and return scores.

        Args:
            examples: Examples to filter

        Returns:
            List of (example, result) tuples for passed examples
        """
        results = []
        for ex in examples:
            result = self.evaluate(ex)
            if result.passed:
                results.append((ex, result))
        return results


class LengthFilter(QualityFilter):
    """
    Filter based on message length.

    Rejects examples that are too short (low information) or too long
    (may truncate during training).
    """

    def __init__(
        self,
        min_length: int = 10,
        max_length: int = 4000,
        min_completion_length: int = 5,
    ):
        """
        Initialize length filter.

        Args:
            min_length: Minimum total length in characters
            max_length: Maximum total length in characters
            min_completion_length: Minimum completion length
        """
        self.min_length = min_length
        self.max_length = max_length
        self.min_completion_length = min_completion_length

    def evaluate(self, example: TrainingExample) -> FilterResult:
        """Evaluate based on length."""
        total_length = len(example)
        completion_length = len(example.completion)

        if completion_length < self.min_completion_length:
            return FilterResult(
                passed=False,
                score=0.0,
                reason=f"Completion too short ({completion_length} chars)",
            )

        if total_length < self.min_length:
            return FilterResult(
                passed=False,
                score=0.3,
                reason=f"Example too short ({total_length} chars)",
            )

        if total_length > self.max_length:
            return FilterResult(
                passed=False,
                score=0.2,
                reason=f"Example too long ({total_length} chars)",
            )

        # Score based on how close to ideal length
        ideal_length = (self.min_length + self.max_length) / 2
        score = 1.0 - abs(total_length - ideal_length) / ideal_length
        score = max(0.5, min(1.0, score))  # Clamp to [0.5, 1.0]

        return FilterResult(passed=True, score=score)


class FeedbackFilter(QualityFilter):
    """
    Filter based on user feedback.

    Only includes examples with positive feedback, or optionally allows
    examples with corrections (which are valuable for learning).
    """

    def __init__(
        self,
        require_positive: bool = True,
        allow_corrections: bool = True,
    ):
        """
        Initialize feedback filter.

        Args:
            require_positive: Only include positively-rated examples
            allow_corrections: Include examples with corrections even if negative
        """
        self.require_positive = require_positive
        self.allow_corrections = allow_corrections

    def evaluate(self, example: TrainingExample) -> FilterResult:
        """Evaluate based on feedback."""
        feedback = example.metadata.get("feedback")
        has_correction = example.metadata.get("has_correction", False)

        # Corrections are very valuable
        if has_correction and self.allow_corrections:
            return FilterResult(
                passed=True,
                score=0.95,
                reason="Has user correction (high value)",
            )

        # Check feedback requirement
        if self.require_positive:
            if feedback == "positive":
                return FilterResult(passed=True, score=0.9)
            elif feedback == "negative":
                return FilterResult(
                    passed=False,
                    score=0.1,
                    reason="Negative feedback",
                )
            else:
                # No feedback = neutral (reject if require_positive)
                return FilterResult(
                    passed=False,
                    score=0.5,
                    reason="No positive feedback",
                )
        else:
            # Lenient mode - only reject explicit negative
            if feedback == "negative":
                return FilterResult(
                    passed=False,
                    score=0.1,
                    reason="Negative feedback",
                )
            else:
                return FilterResult(passed=True, score=0.7)


class OutcomeFilter(QualityFilter):
    """
    Filter based on conversation outcome.

    Prefers examples from successfully resolved conversations.
    """

    def __init__(self, require_resolved: bool = False):
        """
        Initialize outcome filter.

        Args:
            require_resolved: Only include examples from resolved conversations
        """
        self.require_resolved = require_resolved

    def evaluate(self, example: TrainingExample) -> FilterResult:
        """Evaluate based on conversation outcome."""
        outcome = example.metadata.get("conversation_outcome")

        if self.require_resolved:
            if outcome == "resolved":
                return FilterResult(passed=True, score=0.9)
            else:
                return FilterResult(
                    passed=False,
                    score=0.3,
                    reason=f"Conversation not resolved (outcome: {outcome})",
                )
        else:
            # Lenient mode - score based on outcome
            scores = {
                "resolved": 0.9,
                "ongoing": 0.6,
                "abandoned": 0.3,
                None: 0.5,
            }
            score = scores.get(outcome, 0.5)
            return FilterResult(passed=True, score=score)


class PolicySignalFilter(QualityFilter):
    """
    Filter based on policy metadata signals.

    Allows filtering by minimum confidence or blocking certain policy actions.
    """

    def __init__(
        self,
        min_confidence: float | None = None,
        blocked_actions: list[str] | None = None,
    ):
        self.min_confidence = min_confidence
        self.blocked_actions = set(blocked_actions or [])

    def evaluate(self, example: TrainingExample) -> FilterResult:
        policy = example.metadata.get("policy", {})
        if not isinstance(policy, dict):
            return FilterResult(passed=True, score=0.7)

        action = policy.get("policy_action")
        if action in self.blocked_actions:
            return FilterResult(
                passed=False,
                score=0.2,
                reason=f"Blocked policy action: {action}",
            )

        if self.min_confidence is None:
            return FilterResult(passed=True, score=0.7)

        confidence = policy.get("policy_confidence")
        if confidence is None:
            return FilterResult(passed=True, score=0.6)

        if confidence < self.min_confidence:
            return FilterResult(
                passed=False,
                score=0.3,
                reason=f"Low policy confidence ({confidence:.2f})",
            )

        return FilterResult(passed=True, score=0.8)


class DeduplicationFilter(QualityFilter):
    """
    Drop duplicate and near-duplicate examples *within one batch*.

    * Exact duplicates are detected on whitespace/case-normalized text.
    * With ``similarity_threshold < 1``, examples whose character 4-gram Jaccard
      similarity to an already-kept example is >= the threshold are dropped
      (pairwise, so only applied to batches up to ``max_pairwise`` examples).

    State is reset on every :meth:`filter` call so an example released back to
    the queue is not rejected as a "duplicate of itself" in a later cycle.
    """

    def __init__(self, similarity_threshold: float = 1.0, max_pairwise: int = 2000):
        self.similarity_threshold = similarity_threshold
        self.max_pairwise = max_pairwise
        self._seen: set[str] = set()
        self._shingles: list[frozenset[str]] = []
        self._pairwise = similarity_threshold < 1.0

    @staticmethod
    def _normalize(example: TrainingExample) -> str:
        return " ".join(f"{example.prompt}\n{example.completion}".lower().split())

    @staticmethod
    def _shingle(text: str, k: int = 4) -> frozenset[str]:
        return frozenset(text[i : i + k] for i in range(max(1, len(text) - k + 1)))

    def evaluate(self, example: TrainingExample) -> FilterResult:
        import hashlib

        text = self._normalize(example)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if content_hash in self._seen:
            return FilterResult(passed=False, score=0.0, reason="Duplicate content")
        if self._pairwise:
            shingles = self._shingle(text)
            for other in self._shingles:
                union = len(shingles | other)
                if union and len(shingles & other) / union >= self.similarity_threshold:
                    return FilterResult(passed=False, score=0.1, reason="Near-duplicate content")
            self._shingles.append(shingles)
        self._seen.add(content_hash)
        return FilterResult(passed=True, score=1.0)

    def filter(self, examples: list[TrainingExample]) -> list[TrainingExample]:
        self.reset()
        self._pairwise = self.similarity_threshold < 1.0 and len(examples) <= self.max_pairwise
        return super().filter(examples)

    def reset(self) -> None:
        """Clear seen examples."""
        self._seen.clear()
        self._shingles.clear()


class SafetyFilter(QualityFilter):
    """
    Filter examples that match unsafe or unwanted patterns.

    Uses a configurable list of regex patterns. If any pattern matches
    the prompt or completion, the example is rejected.
    """

    def __init__(self, blocked_patterns: list[str], case_sensitive: bool = False):
        self.blocked_patterns = blocked_patterns
        flags = 0 if case_sensitive else re.IGNORECASE
        self._compiled = [re.compile(pat, flags) for pat in blocked_patterns]

    def evaluate(self, example: TrainingExample) -> FilterResult:
        """Evaluate based on configured pattern blocks."""
        if not self._compiled:
            return FilterResult(passed=True, score=1.0)

        text = f"{example.prompt}\n{example.completion}"
        for pattern in self._compiled:
            if pattern.search(text):
                return FilterResult(
                    passed=False,
                    score=0.0,
                    reason="Matches blocked pattern",
                )

        return FilterResult(passed=True, score=1.0)


class FilterPipeline:
    """
    Chain multiple filters together.

    Implements the Chain of Responsibility pattern. Examples must pass
    all filters to be included. The final score is the minimum score
    from all filters.

    Example:
        >>> pipeline = FilterPipeline([
        >>>     LengthFilter(),
        >>>     FeedbackFilter(),
        >>>     OutcomeFilter(),
        >>> ])
        >>> filtered = pipeline.apply(examples)
    """

    def __init__(self, filters: list[QualityFilter]):
        """
        Initialize pipeline.

        Args:
            filters: List of filters to apply in order
        """
        self.filters = filters

    def apply(self, examples: list[TrainingExample]) -> list[TrainingExample]:
        """
        Apply all filters to examples.

        Args:
            examples: Examples to filter

        Returns:
            Examples that passed all filters
        """
        result = examples

        for filter_instance in self.filters:
            result = filter_instance.filter(result)

        return result

    def apply_with_scores(
        self,
        examples: list[TrainingExample],
    ) -> list[tuple[TrainingExample, float, dict[str, FilterResult]]]:
        """
        Apply filters and return detailed scores.

        Args:
            examples: Examples to filter

        Returns:
            List of (example, min_score, filter_results) tuples
        """
        results = []

        for example in examples:
            filter_results = {}
            min_score = 1.0
            passed_all = True

            for filter_instance in self.filters:
                result = filter_instance.evaluate(example)
                filter_results[filter_instance.__class__.__name__] = result

                if not result.passed:
                    passed_all = False
                    break

                min_score = min(min_score, result.score)

            if passed_all:
                results.append((example, min_score, filter_results))

        return results

    def get_filter_stats(
        self,
        examples: list[TrainingExample],
    ) -> dict[str, dict[str, Any]]:
        """
        Get statistics on filtering.

        Args:
            examples: Examples to analyze

        Returns:
            Dict mapping filter name to stats (passed, failed, reasons)
        """
        stats: dict[str, dict[str, Any]] = {}

        for filter_instance in self.filters:
            filter_name = filter_instance.__class__.__name__
            passed = 0
            failed = 0
            rejection_reasons: dict[str, int] = {}

            for example in examples:
                result = filter_instance.evaluate(example)
                if result.passed:
                    passed += 1
                else:
                    failed += 1
                    reason = result.reason or "Unknown"
                    rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

            stats[filter_name] = {
                "passed": passed,
                "failed": failed,
                "pass_rate": passed / len(examples) if examples else 0,
                "rejection_reasons": rejection_reasons,
            }

        return stats
