"""Structured logging.

Design choice: log lines carry an event name plus key/value fields instead of
free-form sentences, e.g. ``auth_events_loaded rows=26819 path=...``. Fields
stay machine-readable, so the same call can render as readable text on a
terminal or as one JSON object per line for log tooling (``format="json"``).

Usage::

    logger.info("model_trained", extra=fields(users=300, features=10))
"""

import json
import logging
from typing import Any

_FIELDS_ATTR = "structured_fields"


def fields(**values: Any) -> dict[str, dict[str, Any]]:
    """Package key/value pairs for the ``extra=`` argument of a log call."""
    return {_FIELDS_ATTR: values}


def _get_fields(record: logging.LogRecord) -> dict[str, Any]:
    return dict(getattr(record, _FIELDS_ATTR, {}))


class TextFormatter(logging.Formatter):
    """``12:00:01 | INFO | module | event key=value ...``"""

    def __init__(self) -> None:
        super().__init__(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S"
        )

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        extra = " ".join(f"{key}={value}" for key, value in _get_fields(record).items())
        return f"{line} {extra}" if extra else line


class JsonFormatter(logging.Formatter):
    """One JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            **_get_fields(record),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Configure the root logger once for command-line use."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger."""
    return logging.getLogger(name)
