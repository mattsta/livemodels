"""
Tests for active-learning selection.
"""

from livemodels.config import SelectionConfig
from livemodels.training.formatter import TrainingExample
from livemodels.training.selection import TrainingExampleSelector, build_example_selector


def test_selection_prefers_high_signal() -> None:
    """High-signal examples should be preferred when capped."""
    config = SelectionConfig(
        enabled=True,
        max_examples=1,
        backend="sequence",
        dedupe_similarity=1.0,
        diversity_ratio=0.0,
    )
    selector = build_example_selector(config)
    assert selector is not None

    low = TrainingExample(
        prompt="Prompt A",
        completion="Completion A",
        conversation_id="c1",
        message_id="m1",
        metadata={"feedback": "negative"},
    )
    high = TrainingExample(
        prompt="Prompt B",
        completion="Completion B",
        conversation_id="c2",
        message_id="m2",
        metadata={"has_correction": True},
    )

    result = selector.select([low, high])
    assert len(result.selected) == 1
    assert result.selected[0].message_id == "m2"


def test_selection_dedupes_similar_examples() -> None:
    """Near-duplicate prompts should be deduped."""
    config = SelectionConfig(
        enabled=True,
        max_examples=0,
        backend="sequence",
        dedupe_similarity=0.9,
        diversity_ratio=0.0,
    )
    selector = build_example_selector(config)
    assert selector is not None

    ex1 = TrainingExample(
        prompt="Same prompt",
        completion="Completion A",
        conversation_id="c1",
        message_id="m1",
    )
    ex2 = TrainingExample(
        prompt="Same prompt",
        completion="Completion B",
        conversation_id="c2",
        message_id="m2",
    )

    result = selector.select([ex1, ex2])
    assert result.stats.dedupe_removed == 1
    assert len(result.selected) == 1


def test_selection_preloads_texts_when_supported() -> None:
    """Selector should call preload_texts() when the scorer supports it."""

    class DummyScorer:
        def __init__(self) -> None:
            self.preloaded: list[str] = []

        def preload_texts(self, texts: list[str]) -> None:
            self.preloaded.extend(texts)

        def score(self, left: str, right: str) -> float:
            return 0.0

    config = SelectionConfig(
        enabled=True,
        max_examples=0,
        backend="sequence",
        dedupe_similarity=1.0,
        diversity_ratio=0.0,
    )
    selector = TrainingExampleSelector(similarity_scorer=DummyScorer(), config=config)

    ex1 = TrainingExample(
        prompt="Prompt A",
        completion="Completion A",
        conversation_id="c1",
        message_id="m1",
    )
    ex2 = TrainingExample(
        prompt="Prompt B",
        completion="Completion B",
        conversation_id="c2",
        message_id="m2",
    )

    _ = selector.select([ex1, ex2])
    assert selector.similarity_scorer.preloaded == ["Prompt A", "Prompt B"]
