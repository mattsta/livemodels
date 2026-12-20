"""
Memory training source.

Selects memory blocks and converts them into training examples for replay.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from livemodels.memory.adapter import MemoryTrainingAdapter
from livemodels.memory.state import MemoryBlock, MemoryChain
from livemodels.memory.store import MemoryStore
from livemodels.training.formatter import TrainingExample


@dataclass
class MemoryTrainingOptions:
    """Configuration for memory-derived training examples."""

    max_blocks_per_run: int = 10
    max_chains_per_run: int = 50
    include_consolidated: bool = True
    include_high_res: bool = False
    min_block_age_seconds: float | None = None
    min_reuse_seconds: float | None = 7 * 24 * 60 * 60
    block_order: str = "oldest_first"
    max_examples_per_block: int | None = None


@dataclass
class MemoryTrainingBatch:
    """Result of a memory training selection."""

    examples: list[TrainingExample]
    blocks_selected: int
    chains_considered: int
    consumed: list[tuple[str, str]] = field(default_factory=list)  # (conversation_id, block_id)


class MemoryTrainingSource:
    """Select memory blocks and convert them into training examples."""

    def __init__(
        self,
        store: MemoryStore,
        adapter: MemoryTrainingAdapter,
        options: MemoryTrainingOptions,
        time_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.adapter = adapter
        self.options = options
        self.time_provider = time_provider or datetime.now

    async def load_examples(self) -> MemoryTrainingBatch:
        if self.options.max_blocks_per_run <= 0:
            return MemoryTrainingBatch(examples=[], blocks_selected=0, chains_considered=0)

        summaries = await self.store.list_chains(limit=self.options.max_chains_per_run)
        if not summaries:
            return MemoryTrainingBatch(examples=[], blocks_selected=0, chains_considered=0)

        now = self.time_provider()
        examples: list[TrainingExample] = []
        consumed: list[tuple[str, str]] = []
        blocks_selected = 0
        chains_considered = 0

        for summary in summaries:
            if blocks_selected >= self.options.max_blocks_per_run:
                break
            chain = await self.store.get_chain(summary.conversation_id)
            if chain is None:
                continue
            chains_considered += 1

            selected_blocks = self._select_blocks(chain, now)
            if not selected_blocks:
                continue

            for block in selected_blocks:
                consumed.append((chain.conversation_id, block.block_id))
                block_examples = self.adapter.blocks_to_examples(chain.conversation_id, [block])
                if self.options.max_examples_per_block is not None:
                    block_examples = block_examples[-self.options.max_examples_per_block :]
                examples.extend(block_examples)
                blocks_selected += 1

                if blocks_selected >= self.options.max_blocks_per_run:
                    break

        return MemoryTrainingBatch(
            examples=examples,
            blocks_selected=blocks_selected,
            chains_considered=chains_considered,
            consumed=consumed,
        )

    async def mark_used(self, batch: MemoryTrainingBatch, when: datetime | None = None) -> None:
        """Stamp consumed blocks as used. Call only after training succeeded."""
        stamp = (when or self.time_provider()).isoformat()
        by_chain: dict[str, set[str]] = {}
        for conversation_id, block_id in batch.consumed:
            by_chain.setdefault(conversation_id, set()).add(block_id)
        for conversation_id, block_ids in by_chain.items():
            chain = await self.store.get_chain(conversation_id)
            if chain is None:
                continue
            for block in chain.historical_blocks:
                if block.block_id in block_ids:
                    block.metadata["last_used_at"] = stamp
                    block.metadata["last_used_reason"] = "training"
            await self.store.save_chain(chain)

    def _select_blocks(self, chain: MemoryChain, now: datetime) -> list[MemoryBlock]:
        candidates = []
        for block in chain.historical_blocks:
            if block.is_consolidated:
                if not self.options.include_consolidated:
                    continue
            else:
                if not self.options.include_high_res:
                    continue

            if not self._passes_age(block, now):
                continue
            if not self._passes_reuse(block, now):
                continue

            candidates.append(block)

        if not candidates:
            return []

        ordered = list(candidates)
        if self.options.block_order == "random":
            random.shuffle(ordered)
        elif self.options.block_order == "oldest_first":
            ordered = list(reversed(ordered))

        remaining = self.options.max_blocks_per_run
        return ordered[:remaining]

    def _passes_age(self, block: MemoryBlock, now: datetime) -> bool:
        if self.options.min_block_age_seconds is None:
            return True
        age = (now - block.sealed_at).total_seconds()
        return age >= self.options.min_block_age_seconds

    def _passes_reuse(self, block: MemoryBlock, now: datetime) -> bool:
        if self.options.min_reuse_seconds is None:
            return True
        last_used = block.metadata.get("last_used_at")
        if not last_used:
            return True
        try:
            last_used_dt = datetime.fromisoformat(last_used)
        except ValueError:
            return True
        return (now - last_used_dt).total_seconds() >= self.options.min_reuse_seconds
