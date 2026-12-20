"""
Backwards-compatible import location for the API server.

The implementation lives in :mod:`livemodels.server.app` (factory and
lifespan) and :mod:`livemodels.server.routes` (endpoints).
"""

from livemodels.server.app import create_app
from livemodels.server.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    FeedbackRequest,
    SystemStatus,
    WorkerTriggerRequest,
)

__all__ = [
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "FeedbackRequest",
    "SystemStatus",
    "WorkerTriggerRequest",
    "create_app",
]
