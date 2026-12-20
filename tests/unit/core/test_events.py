"""
Tests for event system.

Tests cover:
- Event creation and immutability
- EventBus subscription and publishing
- Handler execution and error handling
- Wildcard handlers
"""

from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from livemodels.core.events import Event, EventBus


class TestEvent:
    """Tests for the Event dataclass."""

    def test_event_creation(self) -> None:
        """Test basic event creation."""
        event = Event(type="test_event", data={"key": "value"})

        assert event.type == "test_event"
        assert event.data == {"key": "value"}
        assert isinstance(event.timestamp, datetime)

    def test_event_immutability(self) -> None:
        """Test that events are immutable."""
        event = Event(type="test_event")

        with pytest.raises(FrozenInstanceError):
            event.type = "modified"  # type: ignore

    def test_event_with_empty_data(self) -> None:
        """Test event with no data."""
        event = Event(type="simple_event")

        assert event.data == {}

    def test_event_str_representation(self) -> None:
        """Test string representation of event."""
        event = Event(type="test_event")
        str_repr = str(event)

        assert "test_event" in str_repr
        assert "Event" in str_repr


class TestEventBus:
    """Tests for the EventBus."""

    def test_eventbus_creation(self) -> None:
        """Test creating an event bus."""
        bus = EventBus()

        assert bus.handler_count() == 0

    def test_subscribe_and_publish(self) -> None:
        """Test basic subscription and publishing."""
        bus = EventBus()
        received_events: list[Event] = []

        def handler(event: Event) -> None:
            received_events.append(event)

        bus.subscribe("test_event", handler)
        assert bus.handler_count("test_event") == 1

        # Publish event
        event = Event(type="test_event", data={"value": 42})
        bus.publish(event)

        assert len(received_events) == 1
        assert received_events[0].type == "test_event"
        assert received_events[0].data["value"] == 42

    def test_multiple_handlers(self) -> None:
        """Test multiple handlers for same event type."""
        bus = EventBus()
        calls: list[str] = []

        bus.subscribe("event", lambda e: calls.append("handler1"))
        bus.subscribe("event", lambda e: calls.append("handler2"))

        bus.publish(Event(type="event"))

        assert len(calls) == 2
        assert "handler1" in calls
        assert "handler2" in calls

    def test_wildcard_subscription(self) -> None:
        """Test wildcard handler receives all events."""
        bus = EventBus()
        all_events: list[Event] = []

        bus.subscribe("*", lambda e: all_events.append(e))

        bus.publish(Event(type="event1"))
        bus.publish(Event(type="event2"))
        bus.publish(Event(type="event3"))

        assert len(all_events) == 3
        assert all_events[0].type == "event1"
        assert all_events[1].type == "event2"

    def test_specific_and_wildcard_handlers(self) -> None:
        """Test both specific and wildcard handlers fire."""
        bus = EventBus()
        specific_calls: list[Event] = []
        wildcard_calls: list[Event] = []

        bus.subscribe("specific", lambda e: specific_calls.append(e))
        bus.subscribe("*", lambda e: wildcard_calls.append(e))

        bus.publish(Event(type="specific"))
        bus.publish(Event(type="other"))

        # Specific handler only called for matching type
        assert len(specific_calls) == 1

        # Wildcard called for both
        assert len(wildcard_calls) == 2

    def test_unsubscribe(self) -> None:
        """Test unsubscribing handlers."""
        bus = EventBus()
        calls: list[Event] = []

        def handler(event: Event) -> None:
            calls.append(event)

        bus.subscribe("event", handler)
        bus.publish(Event(type="event"))
        assert len(calls) == 1

        # Unsubscribe
        bus.unsubscribe("event", handler)
        bus.publish(Event(type="event"))

        # No new calls
        assert len(calls) == 1

    def test_handler_error_doesnt_break_bus(self) -> None:
        """Test that handler errors don't stop other handlers."""
        bus = EventBus()
        calls: list[int] = []

        def failing_handler(event: Event) -> None:
            raise ValueError("Handler error!")

        def working_handler(event: Event) -> None:
            calls.append(1)

        bus.subscribe("event", failing_handler)
        bus.subscribe("event", working_handler)

        # Should not raise, working handler should still run
        bus.publish(Event(type="event"))

        assert len(calls) == 1

    def test_clear(self) -> None:
        """Test clearing all handlers."""
        bus = EventBus()

        bus.subscribe("event1", lambda e: None)
        bus.subscribe("event2", lambda e: None)
        bus.subscribe("*", lambda e: None)

        assert bus.handler_count() > 0

        bus.clear()

        assert bus.handler_count() == 0
        assert bus.handler_count("event1") == 0
        assert bus.handler_count("*") == 0

    def test_handler_count(self) -> None:
        """Test handler counting."""
        bus = EventBus()

        assert bus.handler_count() == 0
        assert bus.handler_count("specific") == 0
        assert bus.handler_count("*") == 0

        bus.subscribe("event1", lambda e: None)
        bus.subscribe("event1", lambda e: None)
        bus.subscribe("event2", lambda e: None)
        bus.subscribe("*", lambda e: None)

        assert bus.handler_count() == 4
        assert bus.handler_count("event1") == 2
        assert bus.handler_count("event2") == 1
        assert bus.handler_count("*") == 1
