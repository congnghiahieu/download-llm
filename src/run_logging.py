from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

logger = logging.getLogger("download_llm")
logger.addHandler(logging.NullHandler())
LOG_PATH = Path("logs/download-llm.log")

_URL_CREDENTIALS = re.compile(r"(https?://)[^/\s@]+@", re.IGNORECASE)
_URL_QUERY = re.compile(r"(https?://[^\s'\"<>?]+)\?[^\s'\"<>]+", re.IGNORECASE)
_AUTHORIZATION = re.compile(r"(\b(?:Bearer|Basic)\s+)\S+", re.IGNORECASE)
_SERVICE_TOKEN = re.compile(r"\b(?:hf_|dckr_(?:pat|oat)_)[a-zA-Z0-9_-]{12,}\b")


def redact(value: str) -> str:
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        secret = os.environ.get(name, "").strip()
        if secret:
            value = value.replace(secret, "[redacted]")
    value = _SERVICE_TOKEN.sub("[redacted]", value)
    value = _AUTHORIZATION.sub(r"\1[redacted]", value)
    value = _URL_CREDENTIALS.sub(r"\1[redacted]@", value)
    return _URL_QUERY.sub(r"\1?[redacted]", value)


class LogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def log_file(level: int, message: str, *args: object, exc_info: bool = False) -> None:
    """Record debugging details already displayed by the terminal or subprocess."""
    logger.log(level, message, *args, exc_info=exc_info, extra={"file_only": True})


@contextmanager
def activity(message: str, *, heartbeat: Callable[[], None] | None = None) -> Iterator[None]:
    """Keep opaque subprocess or filesystem work visible without polling it."""
    logger.info("%s", message)
    done = Event()
    started = monotonic()

    def report() -> None:
        while not done.wait(30):
            if heartbeat is None:
                logger.info("%s (still running, %.0fs elapsed)", message, monotonic() - started)
            else:
                heartbeat()

    reporter = Thread(target=report, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        done.set()
        reporter.join()


@contextmanager
def run_logging() -> Iterator[None]:
    run_id = uuid4().hex[:12]
    formatter = LogFormatter(f"%(asctime)s %(levelname)s [run={run_id}] %(message)s")
    console = logging.StreamHandler()
    handlers: list[logging.Handler] = [console]
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    console.setFormatter(formatter)
    console.addFilter(lambda record: not getattr(record, "file_only", False))
    logger.addHandler(console)
    try:
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        except OSError as exc:
            logger.warning(
                "Cannot open %s; logging to console only (%s)", LOG_PATH, exc
            )
        else:
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            handlers.append(file_handler)
        yield
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
