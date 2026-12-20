"""
[Experimental] Memory manager.

Owns all memory-chain state transitions (record, seal, consolidate, prune) and
persists them through the memory store.

Correctness rules:

* **Upsert by message id.** Recording a message that is already in the chain
  (e.g. after feedback or a correction) updates it in place; it is never
  duplicated and its tokens are not double-counted.
* **Seal on turn boundaries.** Blocks are only sealed after an assistant
  message, so a user prompt and its reply always land in the same block.
* **Serialized per conversation.** Load-modify-save for one conversation runs
  under a per-conversation lock (single process). Run one API server per
  database when memory is enabled.
"""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from livemodels.core.conversation import Message
from livemodels.core.events import Event, EventBus
from livemodels.memory.policy import MemoryPolicy, MemoryPolicyEvent
from livemodels.memory.state import ActiveMemory, MemoryBlock, MemoryChain, MemoryMessage
from livemodels.memory.store import MemoryStore

TokenCounter = Callable[[str], int]


def default_token_counter(text: str) -> int:
    """Approximate token count (~0.75 words per token for English)."""
    return max(1, round(len(text.split()) / 0.75))


@dataclass
class MemoryManagerResult:
    """Result metadata for memory manager operations."""

    chain: MemoryChain
    events: list[MemoryPolicyEvent]


class MemoryManager:
    """Single entry point for memory state changes."""

    def __init__(
        self,
        store: MemoryStore,
        policy: MemoryPolicy,
        token_counter: TokenCounter | None = None,
        event_bus: EventBus | None = None,
        time_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.policy = policy
        self.token_counter = token_counter or default_token_counter
        self.event_bus = event_bus
        self.time_provider = time_provider or datetime.now
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    def _lock_for(self, conversation_id: str) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    async def record_message(self, conversation_id: str, message: Message) -> MemoryManagerResult:
        """Record (or update) a message in the conversation's memory chain."""
        lock = self._lock_for(conversation_id)
        async with lock:
            return await self._record_locked(conversation_id, message)

    async def _record_locked(self, conversation_id: str, message: Message) -> MemoryManagerResult:
        now = self.time_provider()
        chain = await self._load_or_create_chain(conversation_id, now)
        token_count = self.token_counter(message.content)
        snapshot = MemoryMessage.from_message(message, token_count)

        events: list[MemoryPolicyEvent] = []
        if self._update_existing(chain, snapshot):
            chain.updated_at = now
            await self.store.save_chain(chain)
            return MemoryManagerResult(chain=chain, events=events)

        chain.active.messages.append(snapshot)
        chain.active.tokens_processed += token_count
        chain.updated_at = now

        if message.role == "assistant" and self.policy.should_seal(
            chain.active.tokens_processed, chain.active.started_at, now
        ):
            sealed = self._seal_active(chain, now)
            events.append(
                MemoryPolicyEvent(
                    "memory_sealed",
                    {
                        "block_id": sealed.block_id,
                        "conversation_id": conversation_id,
                        "tokens": sealed.tokens_processed,
                    },
                )
            )

        if chain.historical_blocks:
            chain.historical_blocks, consolidation_events = self.policy.consolidate(
                chain.historical_blocks, now
            )
            events.extend(consolidation_events)
            chain.historical_blocks, prune_events = self.policy.prune(chain.historical_blocks, now)
            events.extend(prune_events)

        await self.store.save_chain(chain)
        self._publish_events(events)
        return MemoryManagerResult(chain=chain, events=events)

    async def update_chain(
        self, conversation_id: str, mutate: Callable[[MemoryChain], None]
    ) -> MemoryChain | None:
        """Apply ``mutate`` to a stored chain under the conversation lock and save it."""
        async with self._lock_for(conversation_id):
            chain = await self.store.get_chain(conversation_id)
            if chain is None:
                return None
            mutate(chain)
            await self.store.save_chain(chain)
            return chain

    async def get_chain(self, conversation_id: str) -> MemoryChain | None:
        return await self.store.get_chain(conversation_id)

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _update_existing(chain: MemoryChain, snapshot: MemoryMessage) -> bool:
        """Replace a message with the same id anywhere in the chain. Returns True if found."""
        containers: list[ActiveMemory | MemoryBlock] = [chain.active, *chain.historical_blocks]
        for container in containers:
            for i, existing in enumerate(container.messages):
                if existing.message_id == snapshot.message_id:
                    delta = snapshot.token_count - existing.token_count
                    container.messages[i] = snapshot
                    container.tokens_processed += delta
                    return True
        return False

    async def _load_or_create_chain(self, conversation_id: str, now: datetime) -> MemoryChain:
        chain = await self.store.get_chain(conversation_id)
        if chain is None:
            chain = MemoryChain(
                conversation_id=conversation_id, active=ActiveMemory(started_at=now)
            )
        return chain

    def _seal_active(self, chain: MemoryChain, now: datetime) -> MemoryBlock:
        sealed = MemoryBlock(
            messages=list(chain.active.messages),
            tokens_processed=chain.active.tokens_processed,
            is_consolidated=False,
            num_original_blocks=1,
            created_at=chain.active.started_at,
            sealed_at=now,
            metadata={
                "message_ids": [m.message_id for m in chain.active.messages],
                "sealed_at": now.isoformat(),
            },
        )
        chain.historical_blocks.insert(0, sealed)
        chain.active = ActiveMemory(started_at=now)
        chain.updated_at = now
        return sealed

    def _publish_events(self, events: list[MemoryPolicyEvent]) -> None:
        if not self.event_bus:
            return
        for event in events:
            self.event_bus.publish(Event(event.event_type, event.data))
