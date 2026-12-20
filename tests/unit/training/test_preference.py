"""
Tests for preference pair generation.

Tests cover:
- Correction-based pair generation
- Metadata preservation
- Confidence scoring
"""

from livemodels.core.conversation import Conversation
from livemodels.training.formatter import ChatFormat, TrainingFormatter
from livemodels.training.preference import PreferencePair, PreferencePairGenerator


class TestPreferencePair:
    """Tests for PreferencePair dataclass."""

    def test_creation(self) -> None:
        """Test basic creation."""
        pair = PreferencePair(
            prompt="Hello",
            chosen="Good response",
            rejected="Bad response",
            pair_type="correction",
        )

        assert pair.prompt == "Hello"
        assert pair.chosen == "Good response"
        assert pair.rejected == "Bad response"
        assert pair.confidence == 1.0

    def test_to_dict(self) -> None:
        """Test serialization."""
        pair = PreferencePair(
            prompt="Test",
            chosen="A",
            rejected="B",
            pair_type="correction",
            confidence=0.95,
            metadata={"key": "value"},
        )

        data = pair.to_dict()

        assert data["prompt"] == "Test"
        assert data["chosen"] == "A"
        assert data["rejected"] == "B"
        assert data["confidence"] == 0.95
        assert data["metadata"]["key"] == "value"


class TestPreferencePairGenerator:
    """Tests for PreferencePairGenerator."""

    def test_generate_from_corrections(self) -> None:
        """Test generating pairs from corrections."""
        conv = Conversation()
        conv.add_message("user", "What is 2+2?")
        msg = conv.add_message("assistant", "5")  # Wrong
        msg.correction = "4"  # User corrects

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_corrections(conv)

        assert len(pairs) == 1
        pair = pairs[0]

        assert pair.chosen.startswith("4")  # Correction
        assert pair.rejected.startswith("5")  # Original
        assert pair.pair_type == "correction"
        assert pair.confidence == 0.95  # High confidence

    def test_multiple_corrections(self) -> None:
        """Test multiple corrections in one conversation."""
        conv = Conversation()
        conv.add_message("user", "Q1")
        msg1 = conv.add_message("assistant", "Wrong1")
        msg1.correction = "Right1"

        conv.add_message("user", "Q2")
        msg2 = conv.add_message("assistant", "Wrong2")
        msg2.correction = "Right2"

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_corrections(conv)

        assert len(pairs) == 2
        assert pairs[0].chosen.startswith("Right1")
        assert pairs[1].chosen.startswith("Right2")

    def test_no_corrections(self) -> None:
        """Test conversation without corrections."""
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi!")  # No correction

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_corrections(conv)

        assert len(pairs) == 0

    def test_metadata_preservation(self) -> None:
        """Test that metadata is preserved."""
        conv = Conversation()
        conv.add_message("user", "Test")
        msg = conv.add_message("assistant", "Wrong")
        msg.correction = "Right"

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_corrections(conv)

        assert len(pairs) == 1
        assert "conversation_id" in pairs[0].metadata
        assert "message_id" in pairs[0].metadata
        assert pairs[0].metadata["message_id"] == msg.id

    def test_generate_all(self) -> None:
        """Test generating all pairs from multiple conversations."""
        convs = []

        for i in range(3):
            conv = Conversation()
            conv.add_message("user", f"Q{i}")
            msg = conv.add_message("assistant", f"Wrong{i}")
            msg.correction = f"Right{i}"
            convs.append(conv)

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        all_pairs = generator.generate_all(convs)

        assert len(all_pairs) == 3

    def test_generate_from_feedback(self) -> None:
        """Test feedback-based pairing."""
        conv_pos = Conversation()
        conv_pos.add_message("user", "What is caching?")
        msg_pos = conv_pos.add_message("assistant", "Caching stores results.")
        msg_pos.feedback = "positive"

        conv_neg = Conversation()
        conv_neg.add_message("user", "What is caching?")
        msg_neg = conv_neg.add_message("assistant", "No idea.")
        msg_neg.feedback = "negative"

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_feedback([conv_pos, conv_neg])
        assert len(pairs) == 1
        assert pairs[0].pair_type == "feedback_comparison"
        assert "Caching stores results." in pairs[0].chosen
        assert "No idea." in pairs[0].rejected
        assert "similarity_score" in pairs[0].metadata

    def test_generate_from_outcomes(self) -> None:
        """Test outcome-based pairing."""
        conv_ok = Conversation()
        conv_ok.add_message("user", "Explain REST.")
        conv_ok.add_message("assistant", "REST is an architectural style.")
        conv_ok.outcome = "resolved"

        conv_bad = Conversation()
        conv_bad.add_message("user", "Explain REST.")
        conv_bad.add_message("assistant", "Not sure.")
        conv_bad.outcome = "abandoned"

        formatter = TrainingFormatter()
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_outcomes([conv_ok, conv_bad])
        assert len(pairs) == 1
        assert pairs[0].pair_type == "outcome_comparison"
        assert "similarity_score" in pairs[0].metadata

    def test_context_in_prompt(self) -> None:
        """Test that context is included in prompt."""
        conv = Conversation()
        conv.add_message("user", "First question")
        conv.add_message("assistant", "First answer")
        conv.add_message("user", "Second question")
        msg = conv.add_message("assistant", "Wrong answer")
        msg.correction = "Right answer"

        formatter = TrainingFormatter(format=ChatFormat.CHATML)
        generator = PreferencePairGenerator(formatter)

        pairs = generator.generate_from_corrections(conv)

        assert len(pairs) == 1
        # Prompt should include context
        assert "First question" in pairs[0].prompt
        assert "Second question" in pairs[0].prompt
        assert "<|im_start|>" in pairs[0].prompt  # ChatML format
