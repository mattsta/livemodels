"""
Memory policy implementation for LiveModels.

Provides tiered sealing, consolidation, and pruning rules inspired by
ContinuumContext but adapted for text-based memory blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from livemodels.memory.state import MemoryBlock


@dataclass
class MemoryPolicyEvent:
    """Represents a policy-driven memory event."""

    event_type: str
    data: dict[str, Any]


class MemoryPolicy(Protocol):
    """Interface for memory policy implementations."""

    def should_seal(self, tokens_processed: int, started_at: datetime, now: datetime) -> bool:
        """Return True if the active block should be sealed."""

    def consolidate(
        self, blocks: list[MemoryBlock], now: datetime
    ) -> tuple[list[MemoryBlock], list[MemoryPolicyEvent]]:
        """Consolidate eligible blocks and return updated list plus events."""

    def prune(
        self, blocks: list[MemoryBlock], now: datetime
    ) -> tuple[list[MemoryBlock], list[MemoryPolicyEvent]]:
        """Prune eligible blocks and return updated list plus events."""


class TieredMemoryPolicy:
    """Tiered memory policy with consolidation and pruning."""

    def __init__(
        self,
        max_tokens_per_block: int | None,
        max_seconds_per_block: float | None,
        high_resolution_blocks: int,
        consolidation_factor: int,
        consolidation_strategy: str,
        consolidation_max_messages: int | None,
        pruning_enabled: bool,
        pruning_max_tokens: int | None,
        pruning_max_blocks: int | None,
        pruning_max_age_seconds: float | None,
        pruning_keep_min_blocks: int,
    ) -> None:
        self.max_tokens_per_block = max_tokens_per_block
        self.max_seconds_per_block = max_seconds_per_block
        self.high_resolution_blocks = high_resolution_blocks
        self.consolidation_factor = consolidation_factor
        self.consolidation_strategy = consolidation_strategy
        self.consolidation_max_messages = consolidation_max_messages
        self.pruning_enabled = pruning_enabled
        self.pruning_max_tokens = pruning_max_tokens
        self.pruning_max_blocks = pruning_max_blocks
        self.pruning_max_age_seconds = pruning_max_age_seconds
        self.pruning_keep_min_blocks = pruning_keep_min_blocks

    def should_seal(self, tokens_processed: int, started_at: datetime, now: datetime) -> bool:
        """Return True if the active block should be sealed."""
        if self.max_tokens_per_block is not None and tokens_processed >= self.max_tokens_per_block:
            return True
        if self.max_seconds_per_block is not None:
            elapsed = (now - started_at).total_seconds()
            if elapsed >= self.max_seconds_per_block and tokens_processed > 0:
                return True
        return False

    def consolidate(
        self,
        blocks: list[MemoryBlock],
        now: datetime,
    ) -> tuple[list[MemoryBlock], list[MemoryPolicyEvent]]:
        """Consolidate older high-resolution blocks into consolidated blocks."""
        if not blocks:
            return blocks, []

        events: list[MemoryPolicyEvent] = []
        high_res = [b for b in blocks if not b.is_consolidated]
        consolidated = [b for b in blocks if b.is_consolidated]

        if len(high_res) <= self.high_resolution_blocks:
            return blocks, []

        keep_high_res = high_res[: self.high_resolution_blocks]
        eligible = high_res[self.high_resolution_blocks :]

        new_consolidated: list[MemoryBlock] = []
        remaining = list(eligible)

        while len(remaining) >= self.consolidation_factor:
            group = remaining[-self.consolidation_factor :]
            remaining = remaining[: -self.consolidation_factor]

            merged = self._merge_blocks(group, now)
            new_consolidated.insert(0, merged)
            events.append(
                MemoryPolicyEvent(
                    "memory_consolidated",
                    {
                        "block_id": merged.block_id,
                        "source_block_ids": [b.block_id for b in group],
                        "tokens": merged.tokens_processed,
                        "original_blocks": merged.num_original_blocks,
                    },
                )
            )

        updated = keep_high_res + remaining + new_consolidated + consolidated
        return updated, events

    def prune(
        self,
        blocks: list[MemoryBlock],
        now: datetime,
    ) -> tuple[list[MemoryBlock], list[MemoryPolicyEvent]]:
        """Prune old or oversized consolidated blocks."""
        if not self.pruning_enabled:
            return blocks, []

        events: list[MemoryPolicyEvent] = []
        consolidated = [b for b in blocks if b.is_consolidated]
        if len(consolidated) <= self.pruning_keep_min_blocks:
            return blocks, []

        max_prunable = len(consolidated) - self.pruning_keep_min_blocks
        pruned_count = 0
        kept_blocks: list[MemoryBlock] = []

        for block in blocks:
            if not block.is_consolidated:
                kept_blocks.append(block)
                continue

            if pruned_count >= max_prunable:
                kept_blocks.append(block)
                continue

            prune_reason = self._prune_reason(block, now)
            if prune_reason:
                pruned_count += 1
                events.append(
                    MemoryPolicyEvent(
                        "memory_pruned",
                        {"block_id": block.block_id, "reason": prune_reason},
                    )
                )
                continue

            kept_blocks.append(block)

        return kept_blocks, events

    def _prune_reason(self, block: MemoryBlock, now: datetime) -> str | None:
        if self.pruning_max_tokens is not None and block.tokens_processed > self.pruning_max_tokens:
            return "tokens_exceeded"
        if (
            self.pruning_max_blocks is not None
            and block.num_original_blocks > self.pruning_max_blocks
        ):
            return "blocks_exceeded"
        if self.pruning_max_age_seconds is not None:
            age_seconds = (now - block.sealed_at).total_seconds()
            if age_seconds > self.pruning_max_age_seconds:
                return "age_exceeded"
        return None

    def _merge_blocks(self, blocks: list[MemoryBlock], now: datetime) -> MemoryBlock:
        newest = blocks[0]
        oldest = blocks[-1]
        total_tokens = sum(b.tokens_processed for b in blocks)
        total_original = sum(b.num_original_blocks for b in blocks)

        if self.consolidation_strategy in {"average", "merge"}:
            messages = []
            for block in reversed(blocks):
                messages.extend(block.messages)
            if self.consolidation_max_messages is not None:
                messages = messages[-self.consolidation_max_messages :]
        else:
            messages = list(newest.messages)

        metadata: dict[str, Any] = {
            "consolidated_from_ids": [b.block_id for b in blocks],
            "consolidated_at": now.isoformat(),
            "representative_sealed_at": newest.sealed_at.isoformat(),
        }
        if newest.metadata:
            metadata["representative_metadata"] = newest.metadata

        return MemoryBlock(
            messages=messages,
            tokens_processed=total_tokens,
            is_consolidated=True,
            num_original_blocks=total_original,
            created_at=oldest.created_at,
            sealed_at=newest.sealed_at,
            metadata=metadata,
        )
