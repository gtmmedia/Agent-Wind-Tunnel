"""JSON logs of operational events, independent of raw evaluation evidence."""

import json
import logging
import os
import sys
from datetime import UTC, datetime

_NAMESPACE = "agent_wind_tunnel"


class _EventHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        line = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "event_fields", {}),
        }
        print(json.dumps(line), file=sys.stderr)


def configure_logging() -> None:
    level = os.environ.get("AWT_LOG_LEVEL", "INFO").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("AWT_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL")
    logger = logging.getLogger(_NAMESPACE)
    logger.setLevel(level)
    logger.propagate = False
    if not any(isinstance(handler, _EventHandler) for handler in logger.handlers):
        logger.addHandler(_EventHandler())


def event(name: str, *, level: int = logging.INFO, **fields: str | int | bool) -> None:
    """Emit a static event name and explicitly selected operational fields."""
    logging.getLogger(_NAMESPACE).log(level, name, extra={"event_fields": fields})
