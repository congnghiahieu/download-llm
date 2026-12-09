from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from threading import current_thread, main_thread
from typing import Any

retry_hint = ContextVar('retry_hint', default=b'')


class Shutdown:
    def __init__(self) -> None:
        self.signum = 0
        self.children: set[int] = set()

    def request(self, signum: int, _frame: Any) -> None:
        if hint := retry_hint.get():
            os.write(2, hint)
        if self.signum:
            for pid in self.children.copy():
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)
            os._exit(128 + signum)
        self.signum = signum
        os.write(
            2,
            b"Stopping admissions; waiting for active checkpoints (Ctrl+C again to force exit).\n",
        )

    @contextmanager
    def listen(self) -> Iterator[None]:
        if current_thread() is not main_thread():
            yield
            return
        self.signum = 0
        previous = {
            sig: signal.signal(sig, self.request)
            for sig in (signal.SIGTERM, signal.SIGINT)
        }
        try:
            yield
            if self.signum:
                raise SystemExit(128 + self.signum)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            self.signum = 0


shutdown = Shutdown()


@contextmanager
def runtime_process(
    command: list[str], **options: Any
) -> Iterator[subprocess.Popen[str]]:
    # The terminal signals the coordinator, never the runtime performing a checkpoint.
    if command[0] == "sudo":
        # Keep the controlling tty for sudo's timestamp. Python 3.10 Popen
        # lacks process_group; exec in a new group without a threaded preexec_fn.
        command = [
            sys.executable,
            "-IS",
            "-c",
            "import os,sys; os.setpgrp(); os.execvp(sys.argv[1],sys.argv[1:])",
            *command,
        ]
        new_session = False
    else:
        new_session = True
    with subprocess.Popen(command, start_new_session=new_session, **options) as process:
        shutdown.children.add(process.pid)
        try:
            yield process
        finally:
            shutdown.children.discard(process.pid)
