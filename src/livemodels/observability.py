"""
Logging and metrics.

* :func:`configure_logging` sets up either human-friendly console logs (Rich) or
  one-JSON-object-per-line logs for log shippers (``logging.format: json``).
* :class:`EventLogger` forwards every :class:`~livemodels.core.events.Event`
  to the ``livemodels.events`` logger, so training/worker activity shows up in
  logs without extra wiring.
* :class:`EventMetrics` counts events and exposes them (plus gauges supplied at
  scrape time) in Prometheus text format at ``GET /metrics``.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from livemodels.core.events import Event, EventBus

_STANDARD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()) | {
    "message",
    "asctime",
}


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON, including ``extra=`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", fmt: str = "console") -> None:
    """Configure root logging for the ``livemodels`` process (idempotent)."""
    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_livemodels", False):
            root.removeHandler(existing)

    handler: logging.Handler
    if fmt == "json":
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
    else:
        from rich.console import Console
        from rich.logging import RichHandler

        handler = RichHandler(
            console=Console(stderr=True),
            show_path=False,
            rich_tracebacks=True,
            log_time_format="%H:%M:%S",
        )
    setattr(handler, "_livemodels", True)  # noqa: B010 - marker for idempotent reconfiguration
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Third-party libraries are chatty at INFO.
    for noisy in ("httpx", "urllib3", "filelock", "datasets", "transformers", "accelerate", "peft"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, root.level))
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


class EventLogger:
    """Forward bus events to the ``livemodels.events`` logger."""

    QUIET = frozenset({"message_added", "message_updated", "training_example_enqueued"})

    def __init__(self, bus: EventBus, logger: logging.Logger | None = None) -> None:
        self.log = logger or logging.getLogger("livemodels.events")
        bus.subscribe("*", self._on_event)

    def _on_event(self, event: Event) -> None:
        level = logging.DEBUG if event.type in self.QUIET else logging.INFO
        if "failed" in event.type or "error" in event.type:
            level = logging.WARNING
        self.log.log(level, event.type, extra={"event": event.type, "data": event.data})


class EventMetrics:
    """Thread-safe event counters rendered as Prometheus text."""

    def __init__(self, bus: EventBus | None = None) -> None:
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()
        self.started_at = time.time()
        if bus is not None:
            bus.subscribe("*", self._on_event)

    def _on_event(self, event: Event) -> None:
        self.inc(event.type)

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counts[name] += value

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def render(self, gauges: Iterable[tuple[str, float, str]] = ()) -> str:
        """Prometheus exposition: event counters + ``(name, value, help)`` gauges."""
        lines = [
            "# HELP livemodels_events_total Events published on the internal event bus.",
            "# TYPE livemodels_events_total counter",
        ]
        for name, count in sorted(self.snapshot().items()):
            lines.append(f'livemodels_events_total{{event="{name}"}} {count}')
        lines += [
            "# HELP livemodels_uptime_seconds Process uptime.",
            "# TYPE livemodels_uptime_seconds gauge",
            f"livemodels_uptime_seconds {time.time() - self.started_at:.0f}",
        ]
        for name, value, help_text in gauges:
            metric = f"livemodels_{name}"
            lines += [f"# HELP {metric} {help_text}", f"# TYPE {metric} gauge", f"{metric} {value}"]
        return "\n".join(lines) + "\n"
