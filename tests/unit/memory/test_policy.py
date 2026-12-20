"""
Tests for memory policy behavior.
"""

from datetime import datetime, timedelta

from livemodels.memory.policy import TieredMemoryPolicy
from livemodels.memory.state import MemoryBlock, MemoryMessage


def _block(tokens: int, consolidated: bool = False) -> MemoryBlock:
    return MemoryBlock(
        messages=[
            MemoryMessage(role="user", content="x", message_id="m", timestamp=datetime.now())
        ],
        tokens_processed=tokens,
        is_consolidated=consolidated,
        num_original_blocks=1,
        created_at=datetime.now(),
        sealed_at=datetime.now(),
    )


def test_should_seal_by_tokens() -> None:
    policy = TieredMemoryPolicy(
        max_tokens_per_block=5,
        max_seconds_per_block=None,
        high_resolution_blocks=2,
        consolidation_factor=2,
        consolidation_strategy="newest",
        consolidation_max_messages=None,
        pruning_enabled=False,
        pruning_max_tokens=None,
        pruning_max_blocks=None,
        pruning_max_age_seconds=None,
        pruning_keep_min_blocks=1,
    )

    assert policy.should_seal(5, datetime.now(), datetime.now()) is True
    assert policy.should_seal(3, datetime.now(), datetime.now()) is False


def test_consolidation_merges_blocks() -> None:
    policy = TieredMemoryPolicy(
        max_tokens_per_block=None,
        max_seconds_per_block=None,
        high_resolution_blocks=1,
        consolidation_factor=2,
        consolidation_strategy="merge",
        consolidation_max_messages=None,
        pruning_enabled=False,
        pruning_max_tokens=None,
        pruning_max_blocks=None,
        pruning_max_age_seconds=None,
        pruning_keep_min_blocks=1,
    )

    blocks = [_block(3), _block(4), _block(5)]
    updated, events = policy.consolidate(blocks, datetime.now())
    assert len(updated) == 2
    assert any(event.event_type == "memory_consolidated" for event in events)


def test_prune_by_age() -> None:
    policy = TieredMemoryPolicy(
        max_tokens_per_block=None,
        max_seconds_per_block=None,
        high_resolution_blocks=1,
        consolidation_factor=2,
        consolidation_strategy="newest",
        consolidation_max_messages=None,
        pruning_enabled=True,
        pruning_max_tokens=None,
        pruning_max_blocks=None,
        pruning_max_age_seconds=1,
        pruning_keep_min_blocks=1,
    )

    old_block = _block(5, consolidated=True)
    old_block.sealed_at = datetime.now() - timedelta(seconds=10)
    new_block = _block(2, consolidated=True)
    new_block.sealed_at = datetime.now()

    updated, events = policy.prune([old_block, new_block], datetime.now())
    assert len(updated) == 1
    assert updated[0].block_id == new_block.block_id
    assert any(event.event_type == "memory_pruned" for event in events)
