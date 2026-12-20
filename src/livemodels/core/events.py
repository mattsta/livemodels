"""
Event system for component communication.

This module provides a simple event bus for loosely-coupled communication
between system components. This enables observable, testable component
interactions without tight coupling.

Design Principles:
- Open/Closed: Easy to add new event types and handlers
- Dependency Inversion: Components depend on event abstractions, not each other
- Observable: All system events flow through the bus for monitoring
- Testable: Easy to inject mock handlers for testing
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    """
    An event that occurred in the system.

    Events are immutable records of things that happened. They carry
    information about what happened and when, allowing handlers to react
    appropriately.

    Attributes:
        type: Event type identifier (e.g., "message_added", "feedback_received")
        data: Event-specific data payload
        timestamp: When the event occurred
    """

    type: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def __str__(self) -> str:
        """Human-readable representation."""
        return f"Event({self.type} at {self.timestamp.isoformat()})"


EventHandler = Callable[[Event], None]


class EventBus:
    """
    Central event bus for pub/sub communication.

    Allows components to publish events and subscribe to event types without
    knowing about each other. Supports wildcard subscriptions for monitoring.

    Example:
        >>> bus = EventBus()
        >>> bus.subscribe("user_message", lambda e: print(e.data))
        >>> bus.publish(Event("user_message", {"content": "Hello"}))
    """

    def __init__(self) -> None:
        """Initialize an empty event bus."""
        self._handlers: dict[str, list[EventHandler]] = {}
        self._wildcard_handlers: list[EventHandler] = []

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """
        Subscribe a handler to events of a specific type.

        Args:
            event_type: Event type to listen for (or "*" for all events)
            handler: Function to call when event occurs
        """
        if event_type == "*":
            self._wildcard_handlers.append(handler)
        else:
            if event_type not in self._handlers:
                self._handlers[event_type] = []
            self._handlers[event_type].append(handler)

    def unsubscribe(self, event_type: str, handler: EventHandler) -> None:
        """
        Unsubscribe a handler from an event type.

        Args:
            event_type: Event type to stop listening to
            handler: The handler to remove
        """
        if event_type == "*":
            if handler in self._wildcard_handlers:
                self._wildcard_handlers.remove(handler)
        elif event_type in self._handlers and handler in self._handlers[event_type]:
            self._handlers[event_type].remove(handler)

    def publish(self, event: Event) -> None:
        """
        Publish an event to all subscribers.

        First calls wildcard handlers, then type-specific handlers.

        Args:
            event: The event to publish
        """
        # Call wildcard handlers first
        for handler in self._wildcard_handlers:
            try:
                handler(event)
            except Exception:
                # Log but don't let handler errors break the bus
                _log.exception("event handler failed for %s", event.type)

        # Call type-specific handlers
        if event.type in self._handlers:
            for handler in self._handlers[event.type]:
                try:
                    handler(event)
                except Exception:
                    _log.exception("event handler failed for %s", event.type)

    def clear(self) -> None:
        """Remove all handlers. Useful for testing."""
        self._handlers.clear()
        self._wildcard_handlers.clear()

    def handler_count(self, event_type: str | None = None) -> int:
        """
        Get number of handlers registered.

        Args:
            event_type: Specific type to count, or None for total

        Returns:
            Number of handlers
        """
        if event_type is None:
            total = len(self._wildcard_handlers)
            for handlers in self._handlers.values():
                total += len(handlers)
            return total
        elif event_type == "*":
            return len(self._wildcard_handlers)
        else:
            return len(self._handlers.get(event_type, []))
