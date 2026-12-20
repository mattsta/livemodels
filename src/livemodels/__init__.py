"""
LiveModels - Continuous learning for Large Language Models.

A system for creating "living models" that continuously learn from interactions
through LoRA adapters and periodic consolidation into the base model.
"""

__version__ = "0.1.0"

from livemodels.core.conversation import Conversation, Message
from livemodels.core.events import Event, EventBus

__all__ = [
    "Conversation",
    "Event",
    "EventBus",
    "Message",
    "__version__",
]
