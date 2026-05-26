"""
src/utils/logging.py
--------------------
Structured-JSON logger used across the replication package.

Why JSON
========
The replication runs are batch jobs whose logs we want to grep later. A
JSON-lines format means each event is one self-describing record with
fields {timestamp, level, logger, message, ...extras}. That is much
easier to filter than free-form text.

Usage
-----
    from src.utils.logging import get_logger
    LOG = get_logger(__name__)
    LOG.info("acquire.done", extra={"suite": "ACE-RS", "n_rows": 1500})
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


class JsonFormatter(logging.Formatter):
    """Render LogRecord as a single JSON object on one line."""

    DEFAULT_KEYS = {
        "name", "msg", "args", "levelname", "levelno", "pathname",
        "filename", "module", "exc_info", "exc_text", "stack_info",
        "lineno", "funcName", "created", "msecs", "relativeCreated",
        "thread", "threadName", "processName", "process", "message",
    }

    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts":     datetime.now(timezone.utc).isoformat(),
            "level":  record.levelname,
            "logger": record.name,
            "msg":    record.getMessage(),
        }
        # Extras live as attributes on the record; pull anything that
        # is not in the LogRecord default set.
        for k, v in record.__dict__.items():
            if k in self.DEFAULT_KEYS:
                continue
            try:
                json.dumps(v)
                out[k] = v
            except TypeError:
                out[k] = repr(v)
        return json.dumps(out)


_CONFIGURED = False


def _configure_root(level: str = "INFO") -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    log_path = Path("logs/run.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    fh = logging.FileHandler(log_path)
    fh.setFormatter(JsonFormatter())
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(JsonFormatter())
    root.addHandler(sh)

    _CONFIGURED = True


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    _configure_root(level)
    return logging.getLogger(name)
