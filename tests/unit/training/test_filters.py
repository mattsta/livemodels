"""
Tests for quality filters.

Tests cover:
- Individual filter logic
- Filter pipeline composition
- Edge cases and rejection reasons
"""

import pytest

from livemodels.training.filters import (
    DeduplicationFilter,
    FeedbackFilter,
    FilterPipeline,
    FilterResult,
    LengthFilter,
    OutcomeFilter,
    PolicySignalFilter,
    QualityFilter,
    SafetyFilter,
)
from livemodels.training.formatter import TrainingExample


@pytest.fixture
def sample_example() -> TrainingExample:
    """Create a sample training example."""
    return TrainingExample(
        prompt="Hello, how are you?",
        completion="I'm doing well, thanks!",
        conversation_id="conv-1",
        message_id="msg-1",
        metadata={"feedback": "positive"},
    )


class TestLengthFilter:
    """Tests for LengthFilter."""

    def test_accepts_normal_length(self, sample_example: TrainingExample) -> None:
        """Test that normal-length examples pass."""
        filter = LengthFilter(min_length=10, max_length=1000)
        result = filter.evaluate(sample_example)

        assert result.passed is True
        assert result.score >= 0.5

    def test_rejects_too_short(self) -> None:
        """Test rejection of too-short examples."""
        example = TrainingExample(
            prompt="Hi",
            completion="Hi!",
            conversation_id="conv-1",
            message_id="msg-1",
        )

        filter = LengthFilter(min_length=50)
        result = filter.evaluate(example)

        assert result.passed is False
        assert "too short" in result.reason.lower()

    def test_rejects_too_long(self) -> None:
        """Test rejection of too-long examples."""
        example = TrainingExample(
            prompt="A" * 10000,
            completion="B" * 1000,
            conversation_id="conv-1",
            message_id="msg-1",
        )

        filter = LengthFilter(max_length=1000)
        result = filter.evaluate(example)

        assert result.passed is False
        assert "too long" in result.reason.lower()

    def test_rejects_short_completion(self) -> None:
        """Test rejection of short completions."""
        example = TrainingExample(
            prompt="A" * 100,
            completion="Ok",
            conversation_id="conv-1",
            message_id="msg-1",
        )

        filter = LengthFilter(min_completion_length=10)
        result = filter.evaluate(example)

        assert result.passed is False
        assert "completion too short" in result.reason.lower()


class TestFeedbackFilter:
    """Tests for FeedbackFilter."""

    def test_accepts_positive_feedback(self) -> None:
        """Test that positive feedback passes."""
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"feedback": "positive"},
        )

        filter = FeedbackFilter(require_positive=True)
        result = filter.evaluate(example)

        assert result.passed is True
        assert result.score == 0.9

    def test_rejects_negative_feedback(self) -> None:
        """Test that negative feedback is rejected."""
        example = TrainingExample(
            prompt="Test",
            completion="Bad response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"feedback": "negative"},
        )

        filter = FeedbackFilter(require_positive=True)
        result = filter.evaluate(example)

        assert result.passed is False
        assert "negative" in result.reason.lower()

    def test_accepts_corrections(self) -> None:
        """Test that corrections are high-value regardless of feedback."""
        example = TrainingExample(
            prompt="Test",
            completion="Wrong",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={
                "feedback": "negative",
                "has_correction": True,
            },
        )

        filter = FeedbackFilter(require_positive=True, allow_corrections=True)
        result = filter.evaluate(example)

        assert result.passed is True
        assert result.score == 0.95  # High score for corrections

    def test_lenient_mode(self) -> None:
        """Test lenient mode (no positive requirement)."""
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={},  # No feedback
        )

        filter = FeedbackFilter(require_positive=False)
        result = filter.evaluate(example)

        assert result.passed is True


class TestOutcomeFilter:
    """Tests for OutcomeFilter."""

    def test_accepts_resolved(self) -> None:
        """Test that resolved conversations pass."""
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"conversation_outcome": "resolved"},
        )

        filter = OutcomeFilter(require_resolved=True)
        result = filter.evaluate(example)

        assert result.passed is True
        assert result.score == 0.9

    def test_rejects_abandoned(self) -> None:
        """Test that abandoned conversations are rejected."""
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"conversation_outcome": "abandoned"},
        )

        filter = OutcomeFilter(require_resolved=True)
        result = filter.evaluate(example)

        assert result.passed is False
        assert "not resolved" in result.reason.lower()

    def test_lenient_mode_scores(self) -> None:
        """Test lenient mode gives different scores."""
        filter = OutcomeFilter(require_resolved=False)

        resolved = TrainingExample(
            "p", "c", "conv-1", "msg-1", {"conversation_outcome": "resolved"}
        )
        abandoned = TrainingExample(
            "p", "c", "conv-1", "msg-2", {"conversation_outcome": "abandoned"}
        )

        assert filter.evaluate(resolved).score > filter.evaluate(abandoned).score


class TestDeduplicationFilter:
    """Tests for DeduplicationFilter."""

    def test_accepts_unique(self) -> None:
        """Test that unique examples pass."""
        ex1 = TrainingExample("p1", "c1", "conv-1", "msg-1")
        ex2 = TrainingExample("p2", "c2", "conv-1", "msg-2")

        filter = DeduplicationFilter()

        assert filter.evaluate(ex1).passed is True
        assert filter.evaluate(ex2).passed is True

    def test_rejects_duplicate(self) -> None:
        """Test that duplicate examples are rejected."""
        ex1 = TrainingExample("prompt", "completion", "conv-1", "msg-1")
        ex2 = TrainingExample("prompt", "completion", "conv-1", "msg-2")

        filter = DeduplicationFilter()

        assert filter.evaluate(ex1).passed is True
        assert filter.evaluate(ex2).passed is False
        assert "duplicate" in filter.evaluate(ex2).reason.lower()

    def test_reset(self) -> None:
        """Test resetting the deduplication filter."""
        ex = TrainingExample("prompt", "completion", "conv-1", "msg-1")

        filter = DeduplicationFilter()
        assert filter.evaluate(ex).passed is True
        assert filter.evaluate(ex).passed is False  # Duplicate

        filter.reset()
        assert filter.evaluate(ex).passed is True  # Passes after reset


class TestSafetyFilter:
    """Tests for SafetyFilter."""

    def test_blocks_pattern(self) -> None:
        """Reject examples that match blocked patterns."""
        example = TrainingExample(
            prompt="Here is my secret key",
            completion="sk-12345",
            conversation_id="conv-1",
            message_id="msg-1",
        )

        filter = SafetyFilter(blocked_patterns=[r"sk-\d+"])
        result = filter.evaluate(example)

        assert result.passed is False

    def test_allows_when_no_patterns(self, sample_example: TrainingExample) -> None:
        """Allow examples when no patterns configured."""
        filter = SafetyFilter(blocked_patterns=[])
        result = filter.evaluate(sample_example)

        assert result.passed is True


class TestFilterPipeline:
    """Tests for FilterPipeline."""

    def test_applies_all_filters(self) -> None:
        """Test that pipeline applies all filters."""
        examples = [
            TrainingExample(
                "This is a good prompt",
                "This is a good completion",
                "conv-1",
                "msg-1",
                {"feedback": "positive"},
            ),
            TrainingExample(
                "This is another prompt",
                "This completion is negative",
                "conv-1",
                "msg-2",
                {"feedback": "negative"},
            ),
            TrainingExample(
                "Prompt is okay",
                "Bad",
                "conv-1",
                "msg-3",
                {"feedback": "positive"},
            ),
        ]

        pipeline = FilterPipeline(
            [
                LengthFilter(min_length=10, min_completion_length=5),
                FeedbackFilter(require_positive=True),
            ]
        )

        filtered = pipeline.apply(examples)

        # Only first example should pass (positive + good length)
        assert len(filtered) == 1
        assert filtered[0].message_id == "msg-1"

    def test_empty_pipeline(self) -> None:
        """Test pipeline with no filters passes everything."""
        examples = [TrainingExample("p", "c", "conv-1", f"msg-{i}") for i in range(5)]

        pipeline = FilterPipeline([])
        filtered = pipeline.apply(examples)

        assert len(filtered) == 5

    def test_apply_with_scores(self) -> None:
        """Test getting detailed scores."""
        example = TrainingExample(
            "Hello there, how are you?",
            "I'm doing great, thanks for asking!",
            "conv-1",
            "msg-1",
            {"feedback": "positive"},
        )

        pipeline = FilterPipeline(
            [
                LengthFilter(),
                FeedbackFilter(),
            ]
        )

        results = pipeline.apply_with_scores([example])

        assert len(results) == 1
        ex, score, filter_results = results[0]
        assert ex == example
        assert score > 0.0
        assert "LengthFilter" in filter_results
        assert "FeedbackFilter" in filter_results

    def test_get_filter_stats(self) -> None:
        """Test filter statistics."""
        examples = [
            TrainingExample("p1", "c1", "conv-1", "msg-1", {"feedback": "positive"}),
            TrainingExample("p2", "c2", "conv-1", "msg-2", {"feedback": "negative"}),
            TrainingExample("p3", "c3", "conv-1", "msg-3", {"feedback": "positive"}),
        ]

        pipeline = FilterPipeline([FeedbackFilter(require_positive=True)])
        stats = pipeline.get_filter_stats(examples)

        assert "FeedbackFilter" in stats
        assert stats["FeedbackFilter"]["passed"] == 2
        assert stats["FeedbackFilter"]["failed"] == 1
        assert stats["FeedbackFilter"]["pass_rate"] == 2 / 3

    def test_filters_executed_in_order(self) -> None:
        """Test that filters are executed in the specified order."""
        execution_order = []

        class TrackerFilter1(QualityFilter):
            def evaluate(self, example):
                execution_order.append("filter1")
                return FilterResult(passed=True, score=1.0)

        class TrackerFilter2(QualityFilter):
            def evaluate(self, example):
                execution_order.append("filter2")
                return FilterResult(passed=True, score=1.0)

        pipeline = FilterPipeline([TrackerFilter1(), TrackerFilter2()])
        examples = [TrainingExample("p", "completion", "conv-1", "msg-1")]
        pipeline.apply(examples)

        # Should execute in order
        assert execution_order == ["filter1", "filter2"]


class TestPolicySignalFilter:
    """Tests for PolicySignalFilter."""

    def test_blocks_action(self) -> None:
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"policy": {"policy_action": "clarify"}},
        )
        filter = PolicySignalFilter(blocked_actions=["clarify"])
        result = filter.evaluate(example)
        assert result.passed is False

    def test_min_confidence(self) -> None:
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"policy": {"policy_confidence": 0.2}},
        )
        filter = PolicySignalFilter(min_confidence=0.5)
        result = filter.evaluate(example)
        assert result.passed is False

    def test_accepts_missing_policy(self) -> None:
        example = TrainingExample(
            prompt="Test",
            completion="Response",
            conversation_id="conv-1",
            message_id="msg-1",
        )
        filter = PolicySignalFilter(min_confidence=0.5)
        result = filter.evaluate(example)
        assert result.passed is True
