from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from time import monotonic
from typing import Any

from src.run_logging import activity, logger
from src.sizes import human_size

try:
    from rich.progress import BarColumn as _RichBarColumn
    from rich.progress import Progress as _RichProgress
    from rich.progress import TextColumn as _RichTextColumn
    from rich.progress import TimeRemainingColumn as _RichTimeRemainingColumn

    BarColumn: Any = _RichBarColumn
    Progress: Any = _RichProgress
    TextColumn: Any = _RichTextColumn
    TimeRemainingColumn: Any = _RichTimeRemainingColumn
except ImportError:

    class _DummyColumn:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

    BarColumn = _DummyColumn
    TextColumn = _DummyColumn
    TimeRemainingColumn = _DummyColumn

    class Progress:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        def __enter__(self) -> Progress:  # noqa: PYI034 - fallback must match rich Progress API
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def add_task(self, *args: object, **kwargs: object) -> int:
            return 0

        def update(self, *args: object, **kwargs: object) -> None:
            return None

        def remove_task(self, *args: object, **kwargs: object) -> None:
            return None


def progress_enabled() -> bool:
    return not progress_disabled() and sys.stderr.isatty()


def progress_disabled() -> bool:
    return os.environ.get("NO_PROGRESS", "").lower() in ("1", "true", "yes")


def make_progress(description: str) -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
        transient=True,
        disable=not progress_enabled(),
    )


def format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{secs:.0f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(minutes)}m{secs:.0f}s"


# Reports the absolute position of the current attempt and the position it resumed at.
_byte_progress: ContextVar[Callable[[int, int], None] | None] = ContextVar("byte_progress", default=None)


def current_byte_progress() -> Callable[[int, int], None] | None:
    return _byte_progress.get()


class PhaseProgress:
    """Report verified checkpoints and distinguish them from bytes in flight."""

    def __init__(
        self, label: str, items: Iterable[str] | Mapping[str, int], *,
        unit: str = "files", pending: bool = False, awaiting_publication: bool = False,
    ) -> None:
        self.label = label
        self.unit = unit
        self.show_pending = pending
        self.awaiting_publication = awaiting_publication
        self.sizes = dict(items) if isinstance(items, Mapping) else None
        self.remaining = dict.fromkeys(items)
        self.total = len(self.remaining)
        self.total_bytes = sum(self.sizes.values()) if self.sizes is not None else 0
        self.done_bytes = 0
        self.reused = 0
        self.measured = 0
        self.live: dict[str, tuple[int, int]] = {}
        self.active: set[str] = set()
        self.enabled = not progress_disabled()
        self.started: float | None = None
        self.last_report: float | None = None
        self.lock = Lock()

    def reuse(self, items: Iterable[str]) -> None:
        self._record(items, reused=True)

    def checkpoint(self, item: str) -> None:
        self._record((item,), reused=False)

    def published(self) -> None:
        with self.lock:
            self.awaiting_publication = False
            if self.enabled and self.started is not None:
                logger.info("Published and verified %s; elapsed %s", self.label, format_elapsed(monotonic() - self.started))

    def _record(self, items: Iterable[str], *, reused: bool) -> None:
        with self.lock:
            changed = False
            for item in items:
                if item not in self.remaining:
                    continue
                changed = True
                del self.remaining[item]
                position, offset = self.live.pop(item, (0, 0))
                size = self.sizes[item] if self.sizes is not None else 0
                self.done_bytes += size
                if reused:
                    self.reused += 1
                else:
                    self.measured += position - offset if self.sizes is not None else 1
            if changed and (not reused or not self.remaining):
                self._report(force=not self.remaining)

    @contextmanager
    def work(self, item: str, message: str, *, stage: str | None = None) -> Iterator[None]:
        if not self.enabled:
            with activity(message):
                yield
            return
        label = f"{stage}: {item}" if stage else item
        with self.lock:
            if self.started is None:
                self.started = monotonic()
            self.active.add(label)
            if self.show_pending and self.remaining and self.last_report is None:
                logger.info("%s pending files: %s", self.label, ", ".join(map(repr, self.remaining)))
            self._report()

        def update(position: int, offset: int = 0) -> None:
            with self.lock:
                if self.sizes is not None and item in self.remaining:
                    position = min(self.sizes[item], max(0, position))
                    self.live[item] = position, min(position, max(0, offset))
                    self._report()

        def heartbeat() -> None:
            with self.lock:
                self._report()

        token = _byte_progress.set(update if stage is None and self.sizes is not None else None)
        try:
            with activity(message, heartbeat=heartbeat):
                yield
        except BaseException:
            if stage is None:
                with self.lock:
                    self.live.pop(item, None)
            raise
        finally:
            _byte_progress.reset(token)
            with self.lock:
                self.active.discard(label)

    def _report(self, *, force: bool = False) -> None:
        now = monotonic()
        if not self.enabled or (not force and self.last_report is not None and now - self.last_report < 15):
            return
        self.last_report = now
        remaining = len(self.remaining)
        done = self.total - remaining
        elapsed = now - self.started if self.started is not None else 0.0
        percent = f"{done / self.total:.1%}" if self.total else "100%"
        summary = f"{done}/{self.total} {self.unit} ({percent}), {remaining} left"
        if self.reused:
            summary += f", {self.reused} already satisfied"
        left, measured = remaining, self.measured
        if self.sizes is not None:
            in_flight = sum(position for position, _ in self.live.values())
            left = self.total_bytes - self.done_bytes - in_flight
            measured += sum(position - offset for position, offset in self.live.values())
            available = self.done_bytes + in_flight
            size_percent = f"{available / self.total_bytes:.1%}" if self.total_bytes else percent
            summary += f"; {human_size(available)}/{human_size(self.total_bytes)} ({size_percent}), {human_size(left)} left"
            if in_flight:
                summary += f" ({human_size(in_flight)} in flight)"
        eta = "unknown"
        if not remaining and self.awaiting_publication:
            summary += "; payload verified, awaiting publication confirmation"
        elif not remaining:
            eta = "0.0s"
        elif left and measured and elapsed:
            eta = f"~{format_elapsed(elapsed * left / measured)}"
        if self.active:
            summary += f"; active: {', '.join(map(repr, sorted(self.active)))}"
        if self.show_pending and self.remaining:
            names = list(self.remaining)[:5]
            more = f" (+{remaining - len(names)} more)" if remaining > len(names) else ""
            summary += f"; pending: {', '.join(map(repr, names))}{more}"
        logger.info(
            "Progress %s: %s; elapsed %s; ETA %s%s",
            self.label, summary, format_elapsed(elapsed), eta,
            f"; avg {human_size(round(measured / elapsed))}/s" if self.sizes is not None and measured and elapsed else "",
        )
