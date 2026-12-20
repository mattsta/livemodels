"""
Adapters for converting memory blocks into training examples.
"""

from __future__ import annotations

from livemodels.core.conversation import Conversation, Message
from livemodels.memory.state import MemoryBlock, MemoryMessage
from livemodels.training.formatter import TrainingExample, TrainingFormatter


class MemoryTrainingAdapter:
    """Convert memory blocks into training examples."""

    def __init__(self, formatter: TrainingFormatter) -> None:
        self.formatter = formatter

    def blocks_to_examples(
        self,
        conversation_id: str,
        blocks: list[MemoryBlock],
    ) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        for block in blocks:
            conversation = self._block_to_conversation(conversation_id, block)
            # Skip replies whose prompt fell outside the block (no user turn in context):
            # training on an answer without its question teaches the wrong thing.
            block_examples = [
                ex
                for ex in self.formatter.format_conversation(conversation)
                if any(m.get("role") == "user" for m in (ex.messages or []))
            ]
            for example in block_examples:
                example.metadata["memory_block_id"] = block.block_id
                example.metadata["memory_is_consolidated"] = block.is_consolidated
                example.metadata["memory_tokens"] = block.tokens_processed
                example.metadata["memory_original_blocks"] = block.num_original_blocks
            examples.extend(block_examples)
        return examples

    def _block_to_conversation(
        self,
        conversation_id: str,
        block: MemoryBlock,
    ) -> Conversation:
        conversation = Conversation(id=conversation_id)
        for mem_message in block.messages:
            conversation.messages.append(self._message_from_memory(mem_message))
        return conversation

    def _message_from_memory(self, mem_message: MemoryMessage) -> Message:
        return Message(
            role=mem_message.role,
            content=mem_message.content,
            id=mem_message.message_id,
            timestamp=mem_message.timestamp,
            metadata=mem_message.metadata,
            feedback=mem_message.feedback,
            correction=mem_message.correction,
        )
