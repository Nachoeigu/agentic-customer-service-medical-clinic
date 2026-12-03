"""Structured logging with PHI redaction.

Logs must never contain patient identifiers, dates of birth, or free-text
conversation content. Call sites log ids of operations and outcomes only.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_ID_PATTERN = re.compile(r"\b\d{7,8}\b")
_DOB_PATTERN = re.compile(r"\b(19|20)\d{2}-\d{2}-\d{2}\b")


def redact(text: str) -> str:
    """Mask patient-id-shaped and date-of-birth-shaped tokens."""
    text = _ID_PATTERN.sub("[patient-id]", text)
    return _DOB_PATTERN.sub("[dob]", text)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        for key in ("request_id", "thread_id", "tool", "outcome", "duration_ms"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = redact(str(value))
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class PlainFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure_logging(level: str = "INFO", *, json_output: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(PlainFormatter("%(asctime)s %(levelname)-8s %(name)s | %(message)s"))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Keep third-party HTTP clients from logging request bodies.
    logging.getLogger("httpx").setLevel(logging.WARNING)
