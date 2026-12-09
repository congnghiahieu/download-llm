from __future__ import annotations

import fcntl
import json
import shlex
import sys
from collections.abc import Callable
from pathlib import Path

from src.execution import detect_command_prefix
from src.run_logging import redact
from src.shutdown import retry_hint
from src.state import atomic_write_json

HISTORY = Path(".run-history/configurations.json")
Batch = list[list[str]]


def _read_history() -> list[Batch]:
    try:
        data = json.loads(HISTORY.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    entries = data.get("configurations") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise TypeError("expected a configurations list")
    for batch in entries:
        if not isinstance(batch, list) or not batch or not all(
            isinstance(argv, list) and argv and all(isinstance(s, str) for s in argv)
            for argv in batch
        ):
            raise ValueError("invalid saved configuration")
    return entries


def history(batch: Batch | None = None) -> list[Batch]:
    """Store distinct interactive configurations in most-recently-used order."""
    try:
        if batch is None:
            return _read_history()
        if not batch:
            return []
        if contains_credentials(batch):
            print(
                "Configuration contains sensitive arguments; history skipped.",
                file=sys.stderr,
            )
            return []
        HISTORY.parent.mkdir(mode=0o700, exist_ok=True)
        # Lock a stable file: atomic replacement changes the JSON file's inode.
        with HISTORY.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = _read_history()
            entries = [entry for entry in previous if entry != batch]
            entries = [batch, *entries[:29]]
            atomic_write_json(HISTORY, {"configurations": entries})
            return entries
    except (OSError, TypeError, ValueError) as exc:
        print(f"Interactive history unavailable ({HISTORY}): {exc}", file=sys.stderr)
        return []


def contains_credentials(batch: Batch) -> bool:
    return any(redact(value) != value for argv in batch for value in argv)


def command(batch: Batch) -> str:
    if contains_credentials(batch):
        return (
            detect_command_prefix() + "  # re-enter sensitive arguments interactively"
        )
    return " && ".join(
        shlex.join([*detect_command_prefix().split(), *argv]) for argv in batch
    )


def retry_message(batch: Batch) -> str:
    if len(batch) > 1:
        # Independent --cleanup calls cannot validate shared targets across models.
        return f"Rerun: {detect_command_prefix()}  # select the saved cleanup batch or re-enter its selections"
    return "Rerun: " + command(batch)


def announce(batch: Batch) -> None:
    hint = retry_message(batch)
    retry_hint.set((hint + "\n").encode(errors="backslashreplace"))
    print(hint, file=sys.stderr, flush=True)


def recoverable(batch: Batch, run: Callable[[], int], *, remember: bool = False) -> int:
    if remember:
        history(batch)
    # os._exit on the second interrupt and SIGKILL both bypass finally blocks.
    token = retry_hint.set(b"")
    try:
        announce(batch)
        status = run()
        if status:
            sys.stderr.write(retry_hint.get().decode())
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        if not isinstance(exc, SystemExit) or exc.code:
            sys.stderr.write(retry_hint.get().decode())
        raise
    finally:
        retry_hint.reset(token)
    return status
