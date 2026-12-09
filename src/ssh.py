"""Open and reuse a private OpenSSH connection for a single run."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


class SSHSetupError(RuntimeError):
    pass


class SSHConnectionLost(ConnectionError):
    pass


def ssh_options(host: str, options: list[str]) -> list[str]:
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("Invalid SSH host; use username@hostname or an SSH alias")
    result = []
    for option in options:
        key = re.split(r"[=\s]", option.strip(), maxsplit=1)[0].lower()
        if key in {
            "controlmaster",
            "controlpath",
            "controlpersist",
            "sessiontype",
            "remotecommand",
            "requesttty",
            "forkafterauthentication",
        }:
            raise ValueError(f"SSH option managed by the application: {key}")
        result.extend(["-o", option])
    return result


def _has_terminal() -> bool:
    try:
        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError:
        return False
    os.close(fd)
    return True


@dataclass(frozen=True)
class SSHConnection:
    host: str
    socket: str

    @property
    def transport(self) -> list[str]:
        # Only the master uses host config (including jump hosts and identities).
        # Do not let a session dial the host again if the private socket is lost.
        return [
            "ssh",
            "-F",
            "/dev/null",
            "-o",
            f"ControlPath={self.socket}",
            "-o",
            "RequestTTY=no",
            "-o",
            "BatchMode=yes",
            "-o",
            "ProxyCommand=false",
        ]

    def _control(self, action: str) -> bool:
        try:
            result = subprocess.run(
                [*self.transport, "-O", action, self.host],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def is_open(self) -> bool:
        return self._control("check")


def _batch_mode(master: list[str]) -> bool:
    if not _has_terminal():
        return True
    try:
        config = subprocess.run(
            [master[0], "-G", *master[1:]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise SSHSetupError("Timed out while resolving OpenSSH configuration") from exc
    if config.returncode:
        raise SSHSetupError(f"Invalid OpenSSH configuration: {config.stderr.strip()}")
    return "batchmode yes" in config.stdout.splitlines()


@contextmanager
def ssh_connection(host: str, options: list[str]) -> Iterator[SSHConnection]:
    with tempfile.TemporaryDirectory(prefix="download-llm-ssh-") as directory:
        connection = SSHConnection(host, f"{directory}/socket")
        master = [
            "ssh",
            "-S",
            connection.socket,
            "-o",
            "ControlPersist=no",
            "-o",
            "RequestTTY=no",
            "-o",
            "RemoteCommand=none",
            "-o",
            "SessionType=none",
            "-M",
            "-f",
            *options,
            host,
        ]
        batch = _batch_mode(master)
        if batch:
            master[1:1] = ["-o", "BatchMode=yes"]
        try:
            # Let OpenSSH own the prompt and report its native authentication and
            # host-key errors on stderr. Detach batch mode from the controlling
            # terminal too so a ProxyJump client cannot prompt independently.
            # A background master may retain stderr. A pipe would wait for its exit.
            with tempfile.TemporaryFile() as diagnostics:
                result = subprocess.run(
                    master,
                    check=False,
                    start_new_session=batch,
                    stdin=subprocess.DEVNULL if batch else None,
                    stderr=diagnostics,
                    env={**os.environ, "SSH_ASKPASS_REQUIRE": "never"},
                )
                diagnostics.seek(0)
                detail = diagnostics.read().decode(errors="replace").strip()
            if result.returncode != 0:
                hint = (
                    "Batch mode cannot prompt; configure key/agent authentication and verify the host key in known_hosts."
                    if batch
                    else "Check the OpenSSH diagnostic above, then rerun."
                )
                raise SSHSetupError(f"Could not open SSH connection to {host}: {detail}. {hint}")
            if not connection.is_open():
                raise SSHSetupError(
                    f"OpenSSH did not establish a reusable connection to {host}"
                )
            yield connection
        finally:
            connection._control("exit")
