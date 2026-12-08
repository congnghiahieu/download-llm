"""Opt-in loopback tests against a disposable OpenSSH server (see README)."""

from __future__ import annotations

import errno
import hashlib
import os
import pty
import secrets
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from src.state import expected_restored_path, make_initial_state, save_state

IMAGE = os.environ.get("DOWNLOAD_LLM_SSH_TEST_IMAGE", "")
LOGIN = "delivery-test"
HOME = f"/home/{LOGIN}"
HOST = "127.0.0.1"
PAYLOAD = b"test weights"
PASSWORD_PROMPT = b"password:"
HOST_KEY_PROMPT = b"Are you sure you want to continue connecting"


def run(
    *command: str, data: str | None = None, env: dict[str, str] | None = None
) -> str:
    return subprocess.run(
        command,
        input=data,
        env=env,
        check=True,
        timeout=15,
        capture_output=True,
        text=True,
    ).stdout.strip()


def in_terminal(
    command: list[str], env: dict[str, str], answers: list[tuple[bytes, bytes]]
) -> tuple[int, bytes]:
    pid, fd = pty.fork()
    if pid == 0:
        os.execvpe(command[0], command, env)
    output = bytearray()
    remaining = iter(answers)
    answer = next(remaining, None)
    offset = 0
    deadline = time.monotonic() + 15
    try:
        while select.select([fd], [], [], max(deadline - time.monotonic(), 0))[0]:
            try:
                chunk = os.read(fd, 4096)
            except OSError as exc:
                if exc.errno != errno.EIO:  # PTY slave closed
                    raise
                break
            if not chunk:
                break
            output.extend(chunk)
            if (
                answer is not None
                and (position := output.find(answer[0], offset)) != -1
            ):
                offset = position + len(answer[0])
                os.write(fd, answer[1] + b"\n")
                answer = next(remaining, None)
            if time.monotonic() >= deadline:
                raise TimeoutError("SSH command did not finish on its terminal")
        else:
            raise TimeoutError("SSH command did not finish on its terminal")
    except BaseException:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        raise
    finally:
        os.close(fd)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status), bytes(output)


@unittest.skipUnless(IMAGE, "set DOWNLOAD_LLM_SSH_TEST_IMAGE to enable real SSH tests")
class OpenSSHIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="download-llm-test-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.container = run(
            "docker", "run", "--detach", "--publish", f"{HOST}::22", IMAGE
        )
        cls.addClassCleanup(run, "docker", "rm", "--force", cls.container)
        cls.port = int(run("docker", "port", cls.container, "22/tcp").rsplit(":", 1)[1])
        cls.password = secrets.token_hex(20)
        run(
            "docker",
            "exec",
            "-i",
            cls.container,
            "chpasswd",
            data=f"{LOGIN}:{cls.password}\n",
        )
        cls.key = cls.root / "key"
        run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(cls.key))
        run(
            "docker",
            "exec",
            "-i",
            "--user",
            LOGIN,
            cls.container,
            "sh",
            "-c",
            "umask 077; mkdir -p ~/.ssh && cat > ~/.ssh/authorized_keys",
            data=cls.key.with_suffix(".pub").read_text(),
        )
        deadline = time.monotonic() + 10
        while True:
            try:
                with socket.create_connection((HOST, cls.port), timeout=0.2) as stream:
                    if stream.recv(32).startswith(b"SSH-"):
                        break
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError("Test sshd did not become ready")
            time.sleep(0.05)
        cls.host_key = run(
            "docker", "exec", cls.container, "cat", "/etc/ssh/ssh_host_ed25519_key.pub"
        )

    def setUp(self):
        self.case = self.root / self._testMethodName
        self.weights = self.case / "weights"
        model = self.weights / "m"
        self.destination = f"{HOME}/{self._testMethodName}'s models"
        self.known_hosts = self.case / "known_hosts"
        self.env = dict(os.environ, LC_ALL="C", SSH_AUTH_SOCK="")
        state = make_initial_state(
            "m", "o/m", "main", "https://huggingface.co/o/m", 50, 50
        )
        for name in ("first.bin", "second.bin"):
            path = model / expected_restored_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(PAYLOAD)
            digest = hashlib.sha256(PAYLOAD).hexdigest()
            part = f"{name}.part"
            state["raw"].append(
                {
                    "filename": name,
                    "size_bytes": len(PAYLOAD),
                    "sha256": digest,
                    "downloaded": True,
                    "split": True,
                }
            )
            state["parts"].append(
                {
                    "part_filename": part,
                    "raw_filename": name,
                    "size_bytes": len(PAYLOAD),
                    "sha256": digest,
                    "index": 1,
                }
            )
            state["dockerfiles"].append(
                {
                    "tag": f"o/m:{name}",
                    "built": True,
                    "pushed": True,
                    "included_parts": [part],
                }
            )
            state["restore"].append({"raw_filename": name, "restored": True})
        save_state(model, state)

    def trust_host_key(self):
        self.known_hosts.write_text(f"[{HOST}]:{self.port} {self.host_key}\n")

    def command(
        self, *options: str, transfer: bool = False, alias: bool = False
    ) -> list[str]:
        mode = (
            ["--transfer-models"]
            if transfer
            else ["--phases", "deliver_llm", "--keep-local"]
        )
        host = "test-alias" if alias else f"{LOGIN}@{HOST}"
        command = [
            sys.executable,
            "main.py",
            *mode,
            "--model-name",
            "m",
            "--model-weights-dir",
            str(self.weights),
            "--ssh-host",
            host,
            "--destination-path",
            self.destination,
        ]
        for option in (
            f"Port={self.port}",
            "HostKeyAlgorithms=ssh-ed25519",
            f"UserKnownHostsFile={self.known_hosts}",
            "GlobalKnownHostsFile=/dev/null",
            "StrictHostKeyChecking=ask",
            "NumberOfPasswordPrompts=1",
            *options,
        ):
            command.extend(["--ssh-option", option])
        return command

    def assert_delivered(self):
        for name in ("first.bin", "second.bin"):
            self.assertEqual(
                run(
                    "docker",
                    "exec",
                    self.container,
                    "cat",
                    f"{self.destination}/m/{name}",
                ),
                PAYLOAD.decode(),
            )

    def test_first_host_key_and_one_password_for_complete_delivery(self):
        command = self.command("PreferredAuthentications=password")
        code, output = in_terminal(
            command,
            self.env,
            [
                (HOST_KEY_PROMPT, b"yes"),
                (PASSWORD_PROMPT, self.password.encode()),
            ],
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(output.count(HOST_KEY_PROMPT), 1, output)
        self.assertEqual(output.count(PASSWORD_PROMPT), 1, output)
        self.assertTrue(self.known_hosts.read_text())
        self.assert_delivered()

    def test_distribute_then_relay_to_two_destinations(self):
        self.trust_host_key()
        config = self.case / "ssh_config"
        config.write_text(f"Host A C D\n HostName {HOST}\n Port {self.port}\n User {LOGIN}\n"
                          f" IdentityFile {self.key}\n UserKnownHostsFile {self.known_hosts}\n"
                          " StrictHostKeyChecking yes\n BatchMode yes\n")
        # Use an isolated SSH config for master connections only.
        wrapper = self.case / "ssh"
        wrapper.write_text('#!/bin/sh\nif [ "$1" != -F ]; then set -- -F "$TEST_SSH_CONFIG" "$@"; fi\nexec /usr/bin/ssh "$@"\n')
        wrapper.chmod(0o700)
        env = self.env | {"PATH": f"{self.case}:{os.environ['PATH']}", "TEST_SSH_CONFIG": str(config)}
        command = [sys.executable, "main.py", "--distribute", "--model-weights-dir", str(self.weights), "--model-name", "m"]
        run(*command, "--to", "A", self.destination, env=env)
        self.assert_delivered()
        run(*command, "--source-host", "A", "--source-root", self.destination, "--source-layout", "published",
            "--to", "C", self.destination + " C", "--to", "D", self.destination + " D", "--delete-source", env=env)
        run("docker", "exec", self.container, "test", "!", "-e", self.destination + "/m")
        for suffix in (" C", " D"):
            for filename in ("first.bin", "second.bin"):
                self.assertEqual(run("docker", "exec", self.container, "cat", self.destination + suffix + "/m/" + filename), PAYLOAD.decode())

    def test_explicit_batch_and_no_terminal_do_not_prompt(self):
        self.trust_host_key()
        command = self.command("PreferredAuthentications=password", "BatchMode=yes")
        code, output = in_terminal(command, self.env, [])
        self.assertEqual(code, 1, output)
        self.assertIn(b"Permission denied", output)
        self.assertNotIn(PASSWORD_PROMPT, output)
        self.assertIn(b"Batch mode cannot prompt", output)

        # Neither stdin nor a GUI askpass helper can supply a password in batch mode.
        askpass = self.case / "askpass"
        marker = self.case / "askpass-was-called"
        askpass.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
        askpass.chmod(0o700)
        result = subprocess.run(
            self.command("PreferredAuthentications=password", "BatchMode=no"),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=15,
            env=self.env
            | {
                "SSH_ASKPASS": str(askpass),
                "SSH_ASKPASS_REQUIRE": "force",
                "DISPLAY": ":0",
            },
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"Permission denied", result.stderr)
        self.assertFalse(marker.exists())

    def test_unknown_host_in_batch_reports_host_key_error(self):
        result = subprocess.run(
            self.command(),
            env=self.env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"Host key verification failed", result.stderr)
        self.assertFalse(self.known_hosts.exists())

    def test_agent_and_alias_options_work_without_a_prompt(self):
        self.trust_host_key()
        agent_socket = str(self.root / "agent")
        with subprocess.Popen(
            ["ssh-agent", "-D", "-a", agent_socket], stdout=subprocess.DEVNULL
        ) as agent:
            try:
                deadline = time.monotonic() + 5
                while not Path(agent_socket).is_socket():
                    if agent.poll() is not None or time.monotonic() >= deadline:
                        self.fail("Test ssh-agent did not start")
                    time.sleep(0.05)
                env = self.env | {"SSH_AUTH_SOCK": agent_socket}
                run("ssh-add", str(self.key), env=env)
                command = self.command(
                    "PreferredAuthentications=publickey",
                    "IdentityFile=none",
                    f"HostName={HOST}",
                    f"User={LOGIN}",
                    alias=True,
                )
                result = subprocess.run(
                    command,
                    env=env,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    check=False,
                    timeout=15,
                )
            finally:
                agent.terminate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(PASSWORD_PROMPT, result.stderr)
        self.assert_delivered()

    def test_transfer_scp_fallback_reuses_password_session(self):
        self.trust_host_key()
        # Remove remote rsync only for the lifetime of this test, forcing actual legacy SCP.
        run(
            "docker",
            "exec",
            self.container,
            "mv",
            "/usr/bin/rsync",
            "/usr/bin/test-rsync",
        )
        self.addCleanup(
            run,
            "docker",
            "exec",
            self.container,
            "mv",
            "/usr/bin/test-rsync",
            "/usr/bin/rsync",
        )
        command = self.command("PreferredAuthentications=password", transfer=True)
        code, output = in_terminal(
            command, self.env, [(PASSWORD_PROMPT, self.password.encode())]
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(output.count(PASSWORD_PROMPT), 1, output)
        self.assertIn(b"using SCP", output)
        self.assert_delivered()

    def test_lost_master_does_not_reauthenticate(self):
        self.trust_host_key()
        command = self.command("PreferredAuthentications=password")
        script = """
import subprocess
import sys
from src.cli import parse_args
from src.delivery import delivery_connection, run_with_retry
from src.ssh import SSHConnectionLost

with delivery_connection(parse_args(sys.argv[1:])) as connection:
    subprocess.run([*connection.transport, '-O', 'exit', connection.host], check=True)
    try:
        run_with_retry([*connection.transport, connection.host, 'true'], connection=connection)
    except SSHConnectionLost as exc:
        print(exc)
    else:
        sys.exit('SSH unexpectedly reconnected')
"""
        code, output = in_terminal(
            [command[0], "-c", script, *command[2:]],
            self.env,
            [(PASSWORD_PROMPT, self.password.encode())],
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(output.count(PASSWORD_PROMPT), 1, output)
        self.assertIn(b"was lost; rerun to resume delivery", output)

    def test_missing_remote_tools_fail_preflight(self):
        self.trust_host_key()
        for tool in ("rsync", "python3"):
            with self.subTest(tool=tool):
                original = f"/usr/bin/{tool}"
                disabled = f"/usr/bin/test-{tool}"
                run("docker", "exec", self.container, "mv", original, disabled)
                try:
                    command = self.command("PreferredAuthentications=password")
                    code, output = in_terminal(
                        command, self.env, [(PASSWORD_PROMPT, self.password.encode())]
                    )
                    self.assertEqual(code, 1, output)
                    self.assertIn(f"remote {tool} is required".encode(), output)
                finally:
                    run("docker", "exec", self.container, "mv", disabled, original)

    def test_unwritable_remote_destination_fails_preflight(self):
        self.trust_host_key()
        self.destination = "/root/model-weights"
        command = self.command("PreferredAuthentications=password")
        code, output = in_terminal(
            command, self.env, [(PASSWORD_PROMPT, self.password.encode())]
        )
        self.assertEqual(code, 1, output)
        self.assertIn(b"Delivery preflight failed", output)
        self.assertIn(b"Permission denied", output)
