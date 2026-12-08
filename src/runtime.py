"""Select a usable container CLI before starting worker threads."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event, Thread

from src.console import Prompt
from src.shutdown import runtime_process


@dataclass(frozen=True)
class Runtime:
    name: str = "docker"
    elevated: bool = False

    def command(self, *args: str) -> list[str]:
        return [*(["sudo", "-n"] if self.elevated else []), self.name, *args]


DEFAULT_RUNTIME = Runtime()
current = ContextVar("container_runtime", default=DEFAULT_RUNTIME)


@contextmanager
def maintain_sudo_ticket() -> Iterator[None]:
    if not current.get().elevated:
        yield
        return
    stop = Event()

    def renew() -> None:
        while not stop.wait(30):
            # Do not prompt from a worker. Command-specific NOPASSWD policies
            # do not necessarily grant sudo -v and need no cached ticket.
            result = subprocess.run(
                ["sudo", "-n", "-v"], capture_output=True, check=False
            )
            if result.returncode:
                return

    thread = Thread(target=renew, name="sudo-ticket", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _probe(runtime: Runtime) -> str:
    try:
        with runtime_process(
            runtime.command("info"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                _, error = process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
            return (
                ""
                if process.returncode == 0
                else error.strip() or f"exit {process.returncode}"
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def select_runtime(
    requested: str, publishing: bool, interactive: bool, *, prompt_sudo: bool = True
) -> Runtime:
    if publishing and requested == "crictl":
        raise ValueError(
            "push_docker requires Docker; crictl cannot build or push images"
        )
    names = (
        [requested]
        if requested != "auto"
        else (["docker"] if publishing else ["docker", "crictl"])
    )
    choices: dict[str, Runtime] = {}
    needs_password: set[str] = set()
    errors = []
    for name in names:
        runtime = Runtime(name)
        error = _probe(runtime)
        if (
            error
            and any(
                word in error.lower()
                for word in ("permission denied", "operation not permitted")
            )
            and shutil.which("sudo")
        ):
            runtime = Runtime(name, True)
            elevated_error = _probe(runtime)
            if (
                elevated_error
                and "password" in elevated_error.lower()
                and prompt_sudo
                and os.isatty(0)
            ):
                needs_password.add(name)
            else:
                if elevated_error:
                    error = f"{error}; sudo {name} info: {elevated_error}"
                else:
                    error = ""
        if not error or name in needs_password:
            choices[name] = runtime
            if not interactive:
                break
        else:
            errors.append(f"{name}: {error}")
    if not choices:
        raise RuntimeError(
            "No accessible container runtime. Check endpoint, daemon and socket permissions. "
            + "; ".join(errors)
        )
    name = next(iter(choices))
    if len(choices) > 1:
        name = Prompt.ask("Container runtime", choices=list(choices), default=name)
    if name in needs_password:
        try:
            subprocess.run(["sudo", "-v"], check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"sudo authentication failed for {name}; check sudo policy or request access to its socket"
            ) from exc
        if error := _probe(choices[name]):
            raise RuntimeError(f"sudo {name} info: {error}")
    print(
        f"Container runtime: {'sudo ' if choices[name].elevated else ''}{name}",
        file=sys.stderr,
    )
    return choices[name]
