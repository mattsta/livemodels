"""
Preference pair generation for DPO/KTO training.

Generates preference pairs from conversations with corrections and feedback.
These pairs teach the model to prefer good responses over bad ones.

Design Principles:
- High Signal Quality: Corrections are highest confidence pairs
- Conservative: Only create pairs when confident
- Observable: Track pair generation reasons
- Testable: Pure logic, no external dependencies
"""

import re
from dataclasses import dataclass, field
from typing import Any

from livemodels.core.conversation import Conversation, Message
from livemodels.training.embedding import SequenceSimilarity, SimilarityScorer
from livemodels.training.formatter import TrainingFormatter


@dataclass
class PreferencePair:
    """
    A preference pair for DPO training.

    Represents (prompt, chosen_response, rejected_response) tuple.

    Attributes:
        prompt: The input context
        chosen: The preferred response
        rejected: The dispreferred response
        pair_type: How this pair was generated
        confidence: Confidence in this preference (0-1)
        metadata: Additional provenance data
    """

    prompt: str
    chosen: str
    rejected: str
    pair_type: str  # "correction", "feedback_comparison", "outcome_comparison"
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for training."""
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "pair_type": self.pair_type,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


class PreferencePairGenerator:
    """
    Generates preference pairs from conversations.

    Creates (chosen, rejected) pairs from:
    1. User corrections (original vs corrected)
    2. Feedback comparisons (positive vs negative responses)
    3. Outcome comparisons (resolved vs failed attempts)

    Example:
        >>> generator = PreferencePairGenerator(formatter)
        >>> pairs = generator.generate_from_corrections(conversation)
        >>> for pair in pairs:
        >>>     # Use for DPO training
    """

    def __init__(
        self,
        formatter: TrainingFormatter,
        min_similarity: float = 0.65,
        max_pairs_per_context: int = 3,
        similarity_scorer: SimilarityScorer | None = None,
    ):
        """
        Initialize generator.

        Args:
            formatter: Formatter for creating prompts
            min_similarity: Minimum prompt similarity for pairing
            max_pairs_per_context: Max pairs generated per context key
            similarity_scorer: Optional similarity scorer
        """
        self.formatter = formatter
        self.min_similarity = min_similarity
        self.max_pairs_per_context = max_pairs_per_context
        self.similarity_scorer = similarity_scorer or SequenceSimilarity()

    @dataclass
    class _Candidate:
        prompt: str
        completion: str
        conversation_id: str
        message_id: str
        turn_index: int
        context_key: str
        feedback: str | None = None
        outcome: str | None = None
        policy: dict[str, Any] | None = None
        multistream: dict[str, Any] | None = None
        messages: list[dict[str, str]] | None = None

    def generate_from_corrections(
        self,
        conversation: Conversation,
    ) -> list[PreferencePair]:
        """
        Generate pairs from user corrections.

        When user provides a correction with !correct, we know:
        - Original response was wrong (rejected)
        - Corrected response is right (chosen)

        This is the highest-quality signal!

        Args:
            conversation: Conversation to analyze

        Returns:
            List of preference pairs
        """
        pairs = []

        for i, message in enumerate(conversation.messages):
            if message.role != "assistant" or not message.correction:
                continue

            # Build context (messages before this assistant response)
            context = self.formatter.context_messages(conversation, i)
            prompt = self.formatter._format_context(context)

            # Create pair: correction is chosen, original is rejected
            pair = PreferencePair(
                prompt=prompt,
                chosen=self.formatter._format_completion(message.correction),
                rejected=self.formatter._format_completion(message.content),
                pair_type="correction",
                confidence=0.95,  # Very high - explicit user correction
                metadata={
                    "conversation_id": conversation.id,
                    "message_id": message.id,
                    "turn_index": i,
                    "format": self.formatter.format.value,
                    "prompt_messages": [{"role": m.role, "content": m.content} for m in context],
                },
            )
            if message.metadata.get("policy"):
                pair.metadata["policy"] = message.metadata["policy"]
            if message.metadata.get("multistream"):
                pair.metadata["multistream"] = message.metadata["multistream"]

            pairs.append(pair)

        return pairs

    def generate_from_feedback(
        self,
        conversations: list[Conversation],
    ) -> list[PreferencePair]:
        """
        Generate pairs from feedback comparisons.

        Finds similar contexts where one response was marked positive
        and another was marked negative, creating a preference pair.

        Args:
            conversations: Conversations to analyze

        Returns:
            List of preference pairs
        """
        pairs = []

        candidates = self._collect_feedback_candidates(conversations)
        self._maybe_preload_prompts([candidate.prompt for candidate in candidates])
        grouped: dict[str, dict[str, list[PreferencePairGenerator._Candidate]]] = {}

        for candidate in candidates:
            grouped.setdefault(candidate.context_key, {"positive": [], "negative": []})
            if candidate.feedback == "positive":
                grouped[candidate.context_key]["positive"].append(candidate)
            elif candidate.feedback == "negative":
                grouped[candidate.context_key]["negative"].append(candidate)

        for context_key, buckets in grouped.items():
            positives = buckets["positive"]
            negatives = buckets["negative"]
            if not positives or not negatives:
                continue

            context_pairs = 0
            for neg in negatives:
                best, similarity = self._best_match(neg.prompt, positives)
                if not best:
                    continue
                pair = PreferencePair(
                    prompt=neg.prompt,
                    chosen=best.completion,
                    rejected=neg.completion,
                    pair_type="feedback_comparison",
                    confidence=0.7,
                    metadata={
                        "conversation_id": neg.conversation_id,
                        "message_id": neg.message_id,
                        "turn_index": neg.turn_index,
                        "context_key": context_key,
                        "similarity_score": similarity,
                        "format": self.formatter.format.value,
                        "prompt_messages": neg.messages or [],
                    },
                )
                if neg.policy:
                    pair.metadata["policy"] = neg.policy
                if neg.multistream:
                    pair.metadata["multistream"] = neg.multistream
                pairs.append(pair)
                context_pairs += 1
                if context_pairs >= self.max_pairs_per_context:
                    break

        return pairs

    def generate_from_outcomes(
        self,
        conversations: list[Conversation],
    ) -> list[PreferencePair]:
        """
        Generate pairs from conversation outcomes.

        Pairs resolved (chosen) vs abandoned/failed (rejected) responses
        when contexts are sufficiently similar.
        """
        pairs: list[PreferencePair] = []
        candidates = self._collect_outcome_candidates(conversations)
        self._maybe_preload_prompts([candidate.prompt for candidate in candidates])

        grouped: dict[str, dict[str, list[PreferencePairGenerator._Candidate]]] = {}
        for candidate in candidates:
            grouped.setdefault(candidate.context_key, {"positive": [], "negative": []})
            if candidate.outcome == "resolved":
                grouped[candidate.context_key]["positive"].append(candidate)
            elif candidate.outcome in {"abandoned", "failed"}:
                grouped[candidate.context_key]["negative"].append(candidate)

        for context_key, buckets in grouped.items():
            positives = buckets["positive"]
            negatives = buckets["negative"]
            if not positives or not negatives:
                continue

            context_pairs = 0
            for neg in negatives:
                best, similarity = self._best_match(neg.prompt, positives)
                if not best:
                    continue
                pair = PreferencePair(
                    prompt=neg.prompt,
                    chosen=best.completion,
                    rejected=neg.completion,
                    pair_type="outcome_comparison",
                    confidence=0.6,
                    metadata={
                        "conversation_id": neg.conversation_id,
                        "message_id": neg.message_id,
                        "turn_index": neg.turn_index,
                        "context_key": context_key,
                        "similarity_score": similarity,
                        "format": self.formatter.format.value,
                        "prompt_messages": neg.messages or [],
                    },
                )
                if neg.policy:
                    pair.metadata["policy"] = neg.policy
                if neg.multistream:
                    pair.metadata["multistream"] = neg.multistream
                pairs.append(pair)
                context_pairs += 1
                if context_pairs >= self.max_pairs_per_context:
                    break

        return pairs

    def _maybe_preload_prompts(self, prompts: list[str]) -> None:
        preload = getattr(self.similarity_scorer, "preload_texts", None)
        if callable(preload):
            preload(prompts)

    def generate_all(self, conversations: list[Conversation]) -> list[PreferencePair]:
        """
        Generate all preference pairs from conversations.

        Args:
            conversations: Conversations to process

        Returns:
            All preference pairs found
        """
        all_pairs = []

        # Generate from corrections (highest quality)
        for conv in conversations:
            pairs = self.generate_from_corrections(conv)
            all_pairs.extend(pairs)

        # Feedback comparisons (positive vs negative)
        all_pairs.extend(self.generate_from_feedback(conversations))

        # Outcome comparisons (resolved vs failed/abandoned)
        all_pairs.extend(self.generate_from_outcomes(conversations))

        return self._dedupe_pairs(all_pairs)

    def _collect_feedback_candidates(self, conversations: list[Conversation]) -> list[_Candidate]:
        candidates = []
        for conv in conversations:
            for i, msg in enumerate(conv.messages):
                if msg.role != "assistant":
                    continue
                if msg.feedback not in {"positive", "negative"}:
                    continue

                example = self.formatter.format_single_turn(conv, msg)
                if not example:
                    continue

                context_start = max(0, i - self.formatter.max_context_turns)
                context = conv.messages[context_start:i]
                context_key = self._context_key(context)
                if not context_key:
                    continue

                candidates.append(
                    self._Candidate(
                        prompt=example.prompt,
                        completion=example.completion,
                        messages=example.messages,
                        conversation_id=conv.id,
                        message_id=msg.id,
                        turn_index=i,
                        context_key=context_key,
                        feedback=msg.feedback,
                        policy=msg.metadata.get("policy"),
                        multistream=msg.metadata.get("multistream"),
                    )
                )

        return candidates

    def _collect_outcome_candidates(self, conversations: list[Conversation]) -> list[_Candidate]:
        candidates = []
        for conv in conversations:
            outcome = conv.outcome
            if outcome not in {"resolved", "abandoned", "failed"}:
                continue

            # Use last assistant message as outcome representative
            last_assistant_index = None
            for i in range(len(conv.messages) - 1, -1, -1):
                if conv.messages[i].role == "assistant":
                    last_assistant_index = i
                    break

            if last_assistant_index is None:
                continue

            msg = conv.messages[last_assistant_index]
            example = self.formatter.format_single_turn(conv, msg)
            if not example:
                continue

            context_start = max(0, last_assistant_index - self.formatter.max_context_turns)
            context = conv.messages[context_start:last_assistant_index]
            context_key = self._context_key(context)
            if not context_key:
                continue
            candidates.append(
                self._Candidate(
                    prompt=example.prompt,
                    completion=example.completion,
                    messages=example.messages,
                    conversation_id=conv.id,
                    message_id=msg.id,
                    turn_index=last_assistant_index,
                    context_key=context_key,
                    outcome=outcome,
                    policy=msg.metadata.get("policy"),
                    multistream=msg.metadata.get("multistream"),
                )
            )

        return candidates

    def _context_key(self, context: list[Message]) -> str:
        """Create a normalized key for matching contexts."""
        last_user = ""
        for msg in reversed(context):
            if msg.role == "user":
                last_user = msg.content
                break
        if not last_user:
            return ""

        normalized = re.sub(r"\\s+", " ", last_user.strip().lower())
        normalized = re.sub(r"[^a-z0-9 ]+", "", normalized)
        return normalized[:200]

    def _best_match(
        self,
        prompt: str,
        candidates: list[_Candidate],
    ) -> tuple[_Candidate | None, float]:
        """Find best prompt match above similarity threshold."""
        best = None
        best_score = 0.0
        for candidate in candidates:
            score = self.similarity_scorer.score(prompt, candidate.prompt)
            if score > best_score:
                best = candidate
                best_score = score

        if best_score < self.min_similarity:
            return None, 0.0
        return best, best_score

    def _dedupe_pairs(self, pairs: list[PreferencePair]) -> list[PreferencePair]:
        """Remove duplicate preference pairs."""
        seen: set[tuple[str, str, str, str]] = set()
        unique: list[PreferencePair] = []
        for pair in pairs:
            key = (pair.prompt, pair.chosen, pair.rejected, pair.pair_type)
            if key in seen:
                continue
            seen.add(key)
            unique.append(pair)
        return unique
