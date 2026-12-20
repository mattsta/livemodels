"""
Tests for training data formatter.

Tests cover:
- Conversation to training examples conversion
- Multiple chat format templates
- Context windowing
- Metadata preservation
"""

from livemodels.core.conversation import Conversation
from livemodels.training.formatter import ChatFormat, TrainingExample, TrainingFormatter


class TestTrainingExample:
    """Tests for TrainingExample dataclass."""

    def test_creation(self) -> None:
        """Test basic creation."""
        ex = TrainingExample(
            prompt="Hello",
            completion="Hi!",
            conversation_id="conv-1",
            message_id="msg-1",
        )

        assert ex.prompt == "Hello"
        assert ex.completion == "Hi!"
        assert ex.metadata == {}

    def test_length(self) -> None:
        """Test length calculation."""
        ex = TrainingExample(
            prompt="Hello" * 10,
            completion="Hi" * 5,
            conversation_id="conv-1",
            message_id="msg-1",
        )

        assert len(ex) == len("Hello" * 10) + len("Hi" * 5)

    def test_serialization(self) -> None:
        """Test to_dict and from_dict."""
        ex = TrainingExample(
            prompt="Test prompt",
            completion="Test completion",
            conversation_id="conv-1",
            message_id="msg-1",
            metadata={"score": 0.9},
        )

        data = ex.to_dict()
        restored = TrainingExample.from_dict(data)

        assert restored.prompt == ex.prompt
        assert restored.completion == ex.completion
        assert restored.metadata == ex.metadata


class TestTrainingFormatter:
    """Tests for TrainingFormatter."""

    def test_format_conversation_basic(self) -> None:
        """Test formatting a simple conversation."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi there!")
        conv.add_message("user", "How are you?")
        conv.add_message("assistant", "I'm doing well!")

        formatter = TrainingFormatter()
        examples = formatter.format_conversation(conv)

        # Should create 2 examples (one per assistant message)
        assert len(examples) == 2

        # First example
        assert examples[0].completion.startswith("Hi there!")
        assert examples[0].metadata["turn_index"] == 1

        # Second example should have more context
        assert examples[1].completion.startswith("I'm doing well!")
        assert examples[1].metadata["turn_index"] == 3
        assert examples[1].metadata["context_length"] == 3  # user, asst, user

    def test_chatml_format(self) -> None:
        """Test ChatML format output."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi!")

        formatter = TrainingFormatter(format=ChatFormat.CHATML)
        examples = formatter.format_conversation(conv)

        # Check ChatML syntax
        assert "<|im_start|>user" in examples[0].prompt
        assert "<|im_end|>" in examples[0].prompt
        assert "<|im_start|>assistant" in examples[0].prompt
        assert examples[0].completion == "Hi!<|im_end|>\n"

    def test_llama_format(self) -> None:
        """Test Llama format output."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi!")

        formatter = TrainingFormatter(format=ChatFormat.LLAMA)
        examples = formatter.format_conversation(conv)

        # Check Llama syntax
        assert "[INST]" in examples[0].prompt
        assert "[/INST]" in examples[0].prompt
        assert examples[0].completion == "Hi!</s>\n"

    def test_alpaca_format(self) -> None:
        """Test Alpaca format output."""
        conv = Conversation()
        conv.add_message("user", "Write a poem")
        conv.add_message("assistant", "Roses are red...")

        formatter = TrainingFormatter(format=ChatFormat.ALPACA)
        examples = formatter.format_conversation(conv)

        # Check Alpaca syntax
        assert "### Instruction:" in examples[0].prompt
        assert "### Response:" in examples[0].prompt
        assert "Write a poem" in examples[0].prompt

    def test_context_windowing(self) -> None:
        """Test that context is limited to max_context_turns."""
        conv = Conversation()

        # Add many turns
        for i in range(20):
            conv.add_message("user", f"Question {i}")
            conv.add_message("assistant", f"Answer {i}")

        # Format with limited context
        formatter = TrainingFormatter(max_context_turns=4)
        examples = formatter.format_conversation(conv)

        # Each example should have at most 4 context turns
        for ex in examples:
            # Count turns in prompt
            turns_in_prompt = ex.metadata["context_length"]
            assert turns_in_prompt <= 4

    def test_metadata_preservation(self) -> None:
        """Test that message metadata is preserved."""
        conv = Conversation()
        conv.add_message("user", "Test")
        msg = conv.add_message("assistant", "Response")
        msg.feedback = "positive"
        msg.correction = "Better response"
        conv.outcome = "resolved"

        formatter = TrainingFormatter()
        examples = formatter.format_conversation(conv)

        assert len(examples) == 1
        assert examples[0].metadata["feedback"] == "positive"
        assert examples[0].metadata["has_correction"] is True
        assert examples[0].metadata["conversation_outcome"] == "resolved"

    def test_correction_used_as_completion(self) -> None:
        """When a correction exists, formatter should train on the correction."""
        conv = Conversation()
        conv.add_message("user", "What is 2+2?")
        msg = conv.add_message("assistant", "5")
        msg.feedback = "negative"
        msg.correction = "4"

        formatter = TrainingFormatter(format=ChatFormat.CHATML)
        examples = formatter.format_conversation(conv)

        assert len(examples) == 1
        assert examples[0].completion.startswith("4")
        assert examples[0].metadata["completion_source"] == "correction"

    def test_format_single_turn(self) -> None:
        """Test formatting a single turn."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        msg = conv.add_message("assistant", "Hi!")

        formatter = TrainingFormatter()
        example = formatter.format_single_turn(conv, msg)

        assert example is not None
        assert "Hi!" in example.completion

    def test_format_single_turn_user_message(self) -> None:
        """Test that user messages return None."""
        conv = Conversation()
        msg = conv.add_message("user", "Hello")

        formatter = TrainingFormatter()
        example = formatter.format_single_turn(conv, msg)

        assert example is None

    def test_system_message_filtering(self) -> None:
        """Test that system messages can be excluded."""
        conv = Conversation()
        conv.add_message("system", "You are a helpful assistant")
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi!")

        # With system messages
        formatter_with = TrainingFormatter(include_system_prompt=True)
        examples_with = formatter_with.format_conversation(conv)
        assert "system" in examples_with[0].prompt.lower()

        # Without system messages
        formatter_without = TrainingFormatter(include_system_prompt=False)
        examples_without = formatter_without.format_conversation(conv)
        assert "system" not in examples_without[0].prompt.lower()

    def test_empty_conversation(self) -> None:
        """Test formatting empty conversation."""
        conv = Conversation()

        formatter = TrainingFormatter()
        examples = formatter.format_conversation(conv)

        assert examples == []

    def test_user_only_conversation(self) -> None:
        """Test conversation with only user messages."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("user", "Anyone there?")

        formatter = TrainingFormatter()
        examples = formatter.format_conversation(conv)

        # No assistant messages = no training examples
        assert examples == []
