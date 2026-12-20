"""
Integration tests for full workflow.

Tests the complete LiveModels workflow end-to-end:
- Create conversations with feedback
- Format training data
- Apply filters
- Generate preference pairs
- Queue management
- Model registry operations
"""

import pytest

from livemodels.core.conversation import Conversation
from livemodels.storage.conversations import ConversationRepository
from livemodels.training.filters import FeedbackFilter, FilterPipeline, LengthFilter
from livemodels.training.formatter import TrainingFormatter
from livemodels.training.preference import PreferencePairGenerator
from livemodels.training.queue import SQLiteTrainingQueue


@pytest.fixture
async def storage() -> ConversationRepository:
    """Create in-memory storage."""
    repo = ConversationRepository("sqlite+aiosqlite:///:memory:")
    await repo.initialize()
    return repo


@pytest.fixture
async def queue() -> SQLiteTrainingQueue:
    """Create in-memory queue."""
    q = SQLiteTrainingQueue("sqlite+aiosqlite:///:memory:")
    await q.initialize()
    return q


class TestFullWorkflow:
    """Integration tests for complete workflow."""

    async def test_conversation_to_training_pipeline(
        self,
        storage: ConversationRepository,
    ) -> None:
        """Test conversation → training examples pipeline."""
        # 1. Create conversation with feedback
        conv = Conversation()
        conv.add_message("user", "What is Python?")
        msg1 = conv.add_message("assistant", "Python is a programming language...")
        msg1.feedback = "positive"

        conv.add_message("user", "Show me an example")
        msg2 = conv.add_message("assistant", "Here's an example...")
        msg2.feedback = "positive"

        conv.outcome = "resolved"

        # 2. Save to storage
        await storage.save(conv)

        # 3. Retrieve for training
        conversations = await storage.list_for_training(outcome="resolved")
        assert len(conversations) == 1

        # 4. Format training data
        formatter = TrainingFormatter()
        examples = formatter.format_conversation(conversations[0])
        assert len(examples) == 2  # Two assistant messages

        # 5. Apply filters
        pipeline = FilterPipeline(
            [
                LengthFilter(min_length=10),
                FeedbackFilter(require_positive=True),
            ]
        )

        filtered = pipeline.apply(examples)
        assert len(filtered) == 2  # Both should pass

        # Success - full pipeline works!

    async def test_correction_to_preference_pairs(
        self,
        storage: ConversationRepository,
    ) -> None:
        """Test correction → preference pairs pipeline."""
        # 1. Create conversation with correction
        conv = Conversation()
        conv.add_message("user", "What is 2+2?")
        msg = conv.add_message("assistant", "5")
        msg.correction = "4"  # User corrects
        msg.feedback = "negative"

        # 2. Save
        await storage.save(conv)

        # 3. Retrieve
        conversations = await storage.list_recent(limit=10)
        assert len(conversations) == 1

        # 4. Generate preference pairs
        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_all(conversations)

        assert len(pairs) == 1
        assert pairs[0].chosen.startswith("4")
        assert pairs[0].rejected.startswith("5")
        assert pairs[0].pair_type == "correction"

        # Success - correction pipeline works!

    async def test_training_queue_workflow(self, queue: SQLiteTrainingQueue) -> None:
        """Test training queue operations."""
        from livemodels.training.formatter import TrainingExample

        # 1. Create examples
        examples = [
            TrainingExample("p1", "c1", "conv-1", "msg-1", {"feedback": "positive"}),
            TrainingExample("p2", "c2", "conv-1", "msg-2", {"has_correction": True}),
            TrainingExample("p3", "c3", "conv-1", "msg-3"),
        ]

        # 2. Enqueue with priorities
        await queue.enqueue(examples[0], priority="normal")
        await queue.enqueue(examples[1], priority="high")  # Correction = high priority
        await queue.enqueue(examples[2], priority="low")

        # 3. Check size
        size = await queue.size()
        assert size == 3

        # 4. Peek - high priority should be first
        peeked = await queue.peek(3)
        assert peeked[0].message_id == "msg-2"  # High priority first

        # 5. Dequeue batch
        batch = await queue.dequeue_batch(2)
        assert len(batch) == 2
        assert batch[0].message_id == "msg-2"  # High priority

        # 6. Size should decrease
        assert await queue.size() == 1

        # Success - queue workflow works!

    async def test_multi_conversation_training_data(
        self,
        storage: ConversationRepository,
    ) -> None:
        """Test generating training data from multiple conversations."""
        # Create multiple conversations
        for i in range(5):
            conv = Conversation()
            conv.add_message("user", f"Question {i}")
            msg = conv.add_message("assistant", f"Answer {i}")
            msg.feedback = "positive" if i % 2 == 0 else "negative"
            conv.outcome = "resolved"
            await storage.save(conv)

        # Retrieve all
        conversations = await storage.list_for_training()
        assert len(conversations) == 5

        # Format all
        formatter = TrainingFormatter()
        all_examples = []
        for conv in conversations:
            examples = formatter.format_conversation(conv)
            all_examples.extend(examples)

        assert len(all_examples) == 5

        # Filter for positive only
        pipeline = FilterPipeline([FeedbackFilter(require_positive=True)])
        filtered = pipeline.apply(all_examples)

        assert len(filtered) == 3  # Only positive ones

    async def test_conversation_with_mixed_feedback(
        self,
        storage: ConversationRepository,
    ) -> None:
        """Test conversation with mixed feedback signals."""
        conv = Conversation()

        # Good response
        conv.add_message("user", "Q1")
        msg1 = conv.add_message("assistant", "Good answer")
        msg1.feedback = "positive"

        # Bad response
        conv.add_message("user", "Q2")
        msg2 = conv.add_message("assistant", "Bad answer")
        msg2.feedback = "negative"

        # Corrected response
        conv.add_message("user", "Q3")
        msg3 = conv.add_message("assistant", "Wrong answer")
        msg3.correction = "Right answer"
        msg3.feedback = "negative"

        await storage.save(conv)

        # For SFT: Should get 1 example (the positive one)
        formatter = TrainingFormatter()
        examples = formatter.format_conversation(conv)

        pipeline = FilterPipeline([FeedbackFilter(require_positive=True, allow_corrections=True)])
        filtered = pipeline.apply(examples)

        assert len(filtered) == 2  # Positive + correction

        # For DPO: Should get 1 preference pair (the correction)
        generator = PreferencePairGenerator(formatter)
        pairs = generator.generate_all([conv])

        assert len(pairs) == 1
        assert pairs[0].pair_type == "correction"
