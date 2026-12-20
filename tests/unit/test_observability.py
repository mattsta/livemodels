import json
import logging

from livemodels.core.events import Event, EventBus
from livemodels.observability import EventMetrics, JsonFormatter


def test_json_formatter_includes_extras() -> None:
    record = logging.LogRecord("x", logging.INFO, "f", 1, "hello %s", ("world",), None)
    record.run_id = "r1"
    data = json.loads(JsonFormatter().format(record))
    assert data["msg"] == "hello world" and data["run_id"] == "r1" and data["level"] == "info"


def test_event_metrics_render() -> None:
    bus = EventBus()
    metrics = EventMetrics(bus)
    bus.publish(Event("training_cycle_complete"))
    bus.publish(Event("training_cycle_complete"))
    text = metrics.render([("queue_pending", 3.0, "pending")])
    assert 'livemodels_events_total{event="training_cycle_complete"} 2' in text
    assert "livemodels_queue_pending 3.0" in text
