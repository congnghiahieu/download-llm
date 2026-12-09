from __future__ import annotations

import json
import shlex
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from src.execution import detect_command_prefix
from src.run_logging import redact
from src.shutdown import retry_hint

HISTORY = Path(".run-history/configurations.sqlite3")
Batch = list[list[str]]


def history(batch: Batch | None = None) -> list[Batch]:
    """Store distinct interactive configurations in most-recently-used order."""
    try:
        if batch and contains_credentials(batch):
            print(
                "Configuration contains sensitive arguments; history skipped.",
                file=sys.stderr,
            )
            return []
        if batch is None and not HISTORY.exists():
            return []
        HISTORY.parent.mkdir(mode=0o700, exist_ok=True)
        with closing(sqlite3.connect(HISTORY)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS runs (config TEXT UNIQUE NOT NULL)")
            if batch is not None:
                db.execute(
                    "INSERT OR REPLACE INTO runs(config) VALUES (?)",
                    (json.dumps(batch),),
                )
                db.execute(
                    "DELETE FROM runs WHERE rowid NOT IN (SELECT rowid FROM runs ORDER BY rowid DESC LIMIT 30)"
                )
            entries = []
            for (text,) in db.execute("SELECT config FROM runs ORDER BY rowid DESC"):
                entry = json.loads(text)
                if (
                    not isinstance(entry, list)
                    or not entry
                    or not all(
                        isinstance(argv, list)
                        and argv
                        and all(isinstance(s, str) for s in argv)
                        for argv in entry
                    )
                ):
                    raise ValueError("invalid saved configuration")
                entries.append(entry)
            return entries
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Interactive history unavailable: {exc}", file=sys.stderr)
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
