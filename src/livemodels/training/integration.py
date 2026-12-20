"""
Integration components for auto-training.

Wires training pipeline into conversation flow, enabling automatic learning
from interactions.

Design Principles:
- Non-Blocking: Training queue operations don't slow down inference
- Decoupled: Conversation handling doesn't depend on training
- Observable: All queueing decisions are logged
- Self-Managing: Handles errors gracefully
"""

from livemodels.core.conversation import Conversation, Message
from livemodels.core.events import Event, EventBus
from livemodels.memory.manager import MemoryManager
from livemodels.storage.conversations import ConversationRepository
from livemodels.training.formatter import TrainingFormatter
from livemodels.training.queue import TrainingQueue


class ConversationHandler:
    """
    Handles conversation lifecycle with auto-training integration.

    Automatically enqueues high-quality assistant responses for training
    without blocking the conversation flow.

    Example:
        >>> handler = ConversationHandler(storage, queue, formatter, events)
        >>> await handler.on_message_added(conversation, message)
    """

    def __init__(
        self,
        storage: ConversationRepository,
        training_queue: TrainingQueue,
        formatter: TrainingFormatter,
        event_bus: EventBus,
        auto_enqueue: bool = True,
        save_conversation: bool = True,
        memory_manager: MemoryManager | None = None,
    ):
        """
        Initialize conversation handler.

        Args:
            storage: Repository for persisting conversations
            training_queue: Queue for training examples
            formatter: Formatter for creating training examples
            event_bus: Event bus for notifications
            auto_enqueue: Whether to auto-enqueue examples
        """
        self.storage = storage
        self.queue = training_queue
        self.formatter = formatter
        self.events = event_bus
        self.auto_enqueue = auto_enqueue
        self.save_conversation = save_conversation
        self.memory_manager = memory_manager

    async def on_message_added(
        self,
        conversation: Conversation,
        message: Message,
    ) -> None:
        """
        Handle a new message being added to conversation.

        For assistant messages, optionally enqueues for training.

        Args:
            conversation: The conversation
            message: The message that was added
        """
        # Save conversation unless disabled
        if self.save_conversation:
            await self.storage.save(conversation)

        if self.memory_manager is not None:
            await self.memory_manager.record_message(conversation.id, message)

        self.events.publish(
            Event(
                "message_added",
                {
                    "conversation_id": conversation.id,
                    "message_id": message.id,
                    "role": message.role,
                },
            )
        )

        # If assistant message and auto-enqueue enabled, consider for training
        if message.role == "assistant" and self.auto_enqueue:
            await self._maybe_enqueue(conversation, message)

    async def on_message_updated(
        self,
        conversation: Conversation,
        message: Message,
    ) -> None:
        """
        Handle an existing message being updated (feedback/correction).

        This is critical for correctness in always-on learning: feedback often
        arrives *after* the assistant message was originally enqueued.
        """
        if self.save_conversation:
            await self.storage.save(conversation)

        if self.memory_manager is not None:
            await self.memory_manager.record_message(conversation.id, message)

        self.events.publish(
            Event(
                "message_updated",
                {
                    "conversation_id": conversation.id,
                    "message_id": message.id,
                    "role": message.role,
                    "feedback": message.feedback,
                    "has_correction": message.correction is not None,
                },
            )
        )

        if message.role == "assistant" and self.auto_enqueue:
            await self._apply_feedback_update(conversation, message)

    async def _maybe_enqueue(
        self,
        conversation: Conversation,
        message: Message,
    ) -> None:
        """
        Decide whether to enqueue message for training.

        Args:
            conversation: Source conversation
            message: Assistant message to consider
        """
        # Create training example
        example = self.formatter.format_single_turn(conversation, message)

        if not example:
            return

        # Determine priority based on feedback
        priority = "normal"

        if message.correction:
            # Corrections are high priority (most valuable)
            priority = "high"
        elif message.feedback == "positive":
            # Positive feedback is normal priority
            priority = "normal"
        elif message.feedback == "negative":
            # Don't enqueue negative feedback (unless it has correction)
            self.events.publish(
                Event(
                    "training_example_skipped",
                    {
                        "message_id": message.id,
                        "reason": "negative_feedback",
                    },
                )
            )
            return

        # Enqueue
        try:
            await self.queue.enqueue(example, priority=priority)

            self.events.publish(
                Event(
                    "training_example_enqueued",
                    {
                        "message_id": message.id,
                        "conversation_id": conversation.id,
                        "priority": priority,
                        "queue_size": await self.queue.size(),
                    },
                )
            )

        except Exception as e:
            self.events.publish(
                Event(
                    "training_enqueue_failed",
                    {
                        "message_id": message.id,
                        "error": str(e),
                    },
                )
            )

    async def _apply_feedback_update(
        self,
        conversation: Conversation,
        message: Message,
    ) -> None:
        """
        Apply feedback/correction changes to the training queue.

        Rules:
        - Negative feedback with no correction: discard the queued example.
        - Positive feedback: (re)enqueue with updated metadata.
        - Correction: enqueue high priority with corrected completion.
        """
        record_id = f"{conversation.id}:{message.id}"

        # Negative-only signals mean "do not learn this output".
        if message.feedback == "negative" and not message.correction:
            try:
                discarded = await self.queue.discard([record_id])
                self.events.publish(
                    Event(
                        "training_example_discarded",
                        {
                            "message_id": message.id,
                            "conversation_id": conversation.id,
                            "discarded": discarded,
                            "reason": "negative_feedback",
                        },
                    )
                )
            except Exception as e:
                self.events.publish(
                    Event(
                        "training_discard_failed",
                        {
                            "message_id": message.id,
                            "error": str(e),
                        },
                    )
                )
            return

        example = self.formatter.format_single_turn(conversation, message)
        if not example:
            return

        priority = "high" if message.correction else "normal"
        try:
            await self.queue.enqueue(example, priority=priority)
            self.events.publish(
                Event(
                    "training_example_upserted",
                    {
                        "message_id": message.id,
                        "conversation_id": conversation.id,
                        "priority": priority,
                        "queue_size": await self.queue.size(),
                    },
                )
            )
        except Exception as e:
            self.events.publish(
                Event(
                    "training_upsert_failed",
                    {
                        "message_id": message.id,
                        "error": str(e),
                    },
                )
            )

    async def on_conversation_complete(self, conversation: Conversation) -> None:
        """
        Handle conversation completion.

        Args:
            conversation: The completed conversation
        """
        # Update outcome if not set
        if not conversation.outcome:
            conversation.outcome = "ongoing"

        if self.save_conversation:
            await self.storage.save(conversation)

        self.events.publish(
            Event(
                "conversation_complete",
                {
                    "conversation_id": conversation.id,
                    "message_count": len(conversation.messages),
                    "outcome": conversation.outcome,
                },
            )
        )
