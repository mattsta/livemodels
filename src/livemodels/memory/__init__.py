"""
[Experimental] Memory subsystem.

Per-conversation memory chains: messages accumulate in an active block, are
sealed into historical blocks, and older blocks are consolidated/pruned by a
tiered policy. Blocks can optionally be replayed into training batches
(``memory_training``). See docs/EXPERIMENTAL.md for status and limitations.
"""

from livemodels.memory.manager import MemoryManager
from livemodels.memory.policy import TieredMemoryPolicy
from livemodels.memory.state import ActiveMemory, MemoryBlock, MemoryChain, MemoryMessage

__all__ = [
    "ActiveMemory",
    "MemoryBlock",
    "MemoryChain",
    "MemoryManager",
    "MemoryMessage",
    "TieredMemoryPolicy",
]
