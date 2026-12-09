"""Bounded application-level retries and checkpoint-based recovery rounds."""

from __future__ import annotations

import errno
import http.client
import random
import re
import socket
import ssl
import subprocess
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import TypeVar

from src.run_logging import logger
from src.shutdown import shutdown

T = TypeVar("T")
Job = tuple[str, str]
in_attempt = ContextVar("network_attempt", default=False)
replaying = ContextVar("network_replay", default=False)


class RecoveryExhausted(RuntimeError):
    pass


def diagnostic(exc: Exception) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        # SSH command lines can include the entire embedded receiver program.
        stderr = exc.stderr or exc.output
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return (stderr or f"command exited {exc.returncode}").strip()
    return str(exc)


def causes(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        yield error
        cause = error.__cause__ or getattr(error, "reason", None) or error.__context__
        if not isinstance(cause, BaseException):
            break
        error = cause


def transient(error: Exception) -> bool:
    chain = list(causes(error))
    # Structured HTTP/TLS and local OS errors take precedence over wrapper text.
    for exc in chain:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None) or getattr(exc, "code", None)
        if isinstance(status, int) and status >= 400:
            return status in {408, 429, 500, 502, 503, 504}
        if isinstance(exc, ssl.SSLCertVerificationError):
            return False
        if isinstance(exc, OSError) and exc.errno in {
            errno.EACCES,
            errno.EPERM,
            errno.ENOSPC,
            errno.EROFS,
        }:
            return False
    for exc in chain:
        if isinstance(exc, (TimeoutError, ConnectionError, http.client.IncompleteRead)):
            return True
        if type(exc).__module__.split(".")[0] in {
            "httpx",
            "httpcore",
            "requests",
        } and type(exc).__name__ in {
            "ConnectTimeout",
            "ReadTimeout",
            "WriteTimeout",
            "RemoteProtocolError",
        }:
            return True
        if isinstance(exc, OSError) and exc.errno in {
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
            socket.EAI_AGAIN,
        }:
            return True
        detail = diagnostic(exc) if isinstance(exc, Exception) else str(exc)
        text = str(detail or "").lower()
        if any(
            term in text
            for term in (
                "permission denied",
                "certificate verify",
                "unauthorized",
                "host key verification",
                "remote host identification has changed",
                "delivery receiver:",
            )
        ):
            return False
        if re.search(
            r"\b(?:http(?:/\d(?:\.\d)?)?|status(?: code)?)[: =]+(?:408|429|500|502|503|504)\b",
            text,
        ) or any(
            term in text
            for term in (
                "bad gateway",
                "gateway timeout",
                "service unavailable",
                "connection reset",
                "connection refused",
                "connection timed out",
                "operation timed out",
                "i/o timeout",
                "tls handshake timeout",
                "broken pipe",
                "connection closed",
                "connection to remote host was lost",
                "no route to host",
                "temporary failure in name resolution",
                "unexpected eof",
                "server not responding",
            )
        ):
            return True
        if (
            isinstance(exc, subprocess.CalledProcessError)
            and exc.cmd == "rsync"
            and exc.returncode in {10, 30, 35}
        ):
            return True
    return False


def delay(error: Exception, seconds: int) -> float:
    backoff = seconds + random.uniform(0, seconds / 4)
    for exc in causes(error):
        response = getattr(exc, "response", None)
        headers = (
            getattr(response, "headers", None) or getattr(exc, "headers", None) or {}
        )
        value = headers.get("Retry-After")
        if value:
            try:
                after = (
                    int(value)
                    if value.isdigit()
                    else parsedate_to_datetime(value).timestamp() - time.time()
                )
                return max(backoff, after)
            except (TypeError, ValueError, OverflowError):
                pass
    return backoff


def pause(seconds: float) -> None:
    while seconds > 0 and not shutdown.signum:
        step = min(0.5, seconds)
        time.sleep(step)
        seconds -= step


def attempt(
    work: Callable[[], T],
    *,
    recovery: bool = False,
    retryable: Callable[[Exception], bool] = transient,
) -> T:
    if in_attempt.get():
        return work()
    token = in_attempt.set(True)
    try:
        for index in range(4):
            replay = replaying.set(recovery or index > 0)
            try:
                return work()
            except Exception as exc:
                if recovery or index == 3 or shutdown.signum or not retryable(exc):
                    raise
                logger.warning(
                    "Transient network failure; retry %d/3 (%s)",
                    index + 1,
                    type(exc).__name__,
                )
                pause(delay(exc, 2**index))
                if shutdown.signum:
                    raise
            finally:
                replaying.reset(replay)
    finally:
        in_attempt.reset(token)
    raise AssertionError("unreachable")


@dataclass
class Recovery:
    """One group; deferred jobs are admitted once per round, after ordinary work."""

    pending: dict[Job, Exception] = field(default_factory=dict)
    eligible: set[Job] = field(default_factory=set)
    rounds: int = 0
    stalled: int = 0
    progress: bool = False

    def blocked(self, job: Job) -> bool:
        return job in self.pending and job not in self.eligible

    def defer(self, job: Job, error: Exception) -> None:
        self.pending[job] = error
        self.eligible.discard(job)
        logger.warning("Deferred network job %r (%s)", job, type(error).__name__)

    def checkpoint(self, job: Job) -> None:
        if job in self.pending:
            logger.info("Recovered network job %r", job)
        self.pending.pop(job, None)
        self.eligible.discard(job)
        self.progress = True
        if not self.pending:
            self.rounds = self.stalled = 0

    def advance(self) -> None:
        if self.rounds:
            self.stalled = 0 if self.progress else self.stalled + 1
        if self.stalled >= 3:
            jobs = "; ".join(
                f"{kind} {name}: {diagnostic(exc)}"
                for (kind, name), exc in self.pending.items()
            )
            raise RecoveryExhausted(
                f"3 recovery rounds without progress: {jobs}; dependent work remains pending"
            ) from next(iter(self.pending.values()))
        self.rounds += 1
        self.progress = False
        self.eligible = set(self.pending)
        logger.info(
            "Recovery round %d: %d job(s), %d stalled round(s)",
            self.rounds,
            len(self.pending),
            self.stalled,
        )

    def wait_seconds(self) -> float:
        return max(delay(error, 2) for error in self.pending.values())


def run_groups(
    jobs: dict[Job, Callable[[], T]], *, verified: Callable[[Job], int] | None = None
) -> tuple[dict[Job, T], dict[Job, Exception]]:
    """Sequential workflows, one independent recovery budget per model/target."""
    results: dict[Job, T] = {}
    failures: dict[Job, Exception] = {}
    groups = {key: Recovery() for key in jobs}
    remaining = list(jobs)
    while remaining and not shutdown.signum:
        deferred = []
        for key in remaining:
            if shutdown.signum:
                break
            group = groups[key]
            before = verified(key) if verified else 0
            try:
                results[key] = attempt(jobs[key], recovery=bool(group.rounds))
                group.checkpoint(key)
            except Exception as exc:  # noqa: BLE001 - retain per-target failures for the caller
                if not transient(exc):
                    failures[key] = exc
                    continue
                group.defer(key, exc)
                group.progress = verified is not None and verified(key) > before
                try:
                    group.advance()
                except RuntimeError as exhausted:
                    failures[key] = exhausted
                else:
                    deferred.append(key)
        remaining = deferred
        if remaining:
            pause(max(groups[key].wait_seconds() for key in remaining))
    return results, failures
