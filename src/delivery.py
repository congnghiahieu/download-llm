"""Independent, single-worker delivery of verified restored files over SSH."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.delivery_remote import META, SUFFIX
from src.files import path_matches
from src.network_retry import Recovery, attempt, pause, replaying, transient
from src.progress import PhaseProgress, current_byte_progress
from src.run_logging import logger
from src.shutdown import shutdown
from src.ssh import SSHConnection, SSHConnectionLost, ssh_connection, ssh_options
from src.state import expected_restored_path
from src.transfer import normalize_destination

if TYPE_CHECKING:
    from src.pipeline import ModelPipeline, Record

FileStamp = tuple[int, int, int, int, int]


class DeliverySetupError(RuntimeError):
    pass


def file_stamp(path: Path) -> FileStamp:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Not a regular local file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def destination_id(args: argparse.Namespace) -> str:
    return hashlib.sha256(
        json.dumps(
            [
                args.ssh_host,
                normalize_destination(args.destination_path),
                args.ssh_option,
            ]
        ).encode()
    ).hexdigest()


def previously_delivered(model: ModelPipeline, raw: Record) -> bool:
    if not model.delivering or getattr(model.args, "keep_local", False):
        return False
    return (
        model.state.get("delivery_receipts", {})
        .get(destination_id(model.args), {})
        .get(raw["filename"])
        == raw["sha256"]
        and not model.output_path(raw).exists()
    )


def validate_delivery(model: ModelPipeline) -> None:
    names = {Path(raw["filename"]) for raw in model.state["raw"]}
    if model.name.startswith(META) or model.name.endswith(SUFFIX):
        raise ValueError(f"Reserved delivery model name: {model.name}")
    for path in names:
        if (
            path.parts[0] == META
            or "\x00" in str(path)
            or any(parent in names for parent in path.parents)
        ):
            raise ValueError(f"Conflicting or reserved delivery path: {path}")
    ssh_options(model.args.ssh_host, model.args.ssh_option)
    normalize_destination(model.args.destination_path)


def _check_delivery_connection(connection: SSHConnection, cause: Exception) -> None:
    if not connection.is_open():
        raise SSHConnectionLost(
            f"SSH connection to {connection.host} was lost; rerun to resume delivery"
        ) from cause


def run_with_retry(
    command: list[str], data: bytes | None = None, *,
    connection: SSHConnection, timeout: int = 6 * 3600, rsync_progress: bool = False,
) -> str:
    def run() -> str:
        try:
            if rsync_progress and (report := current_byte_progress()) is not None:
                return _run_rsync_progress(command, timeout, report)
            result = subprocess.run(
                command,
                input=data or b"",
                capture_output=True,
                check=True,
                timeout=timeout,
            )
            return result.stdout.decode()
        except subprocess.TimeoutExpired as exc:
            _check_delivery_connection(connection, exc)
            raise TimeoutError(
                f"{command[0]} exceeded the delivery command timeout"
            ) from None
        except subprocess.CalledProcessError as exc:
            _check_delivery_connection(connection, exc)
            stderr = (exc.stderr or b"").decode(errors="replace").strip()
            failure = subprocess.CalledProcessError(
                exc.returncode, command[0], stderr=stderr
            )
            raise RuntimeError(f"{command[0]} exited {exc.returncode}: {stderr}") from failure

    # Standalone callers do not own the master and cannot reopen a dead socket.
    return attempt(run, retryable=lambda exc: not isinstance(exc, SSHConnectionLost) and transient(exc))


def _run_rsync_progress(command: list[str], timeout: int, report: Callable[[int, int], None]) -> str:
    # Rsync emits carriage-return-delimited counters for reconstruction of the
    # destination file. They include reused blocks, so these are payload bytes.
    counter = re.compile(rb"\s*([\d,]+)\s+\d+%\s")
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as output, subprocess.Popen(
        [command[0], "--progress", "--outbuf=N", *command[1:]], stdin=subprocess.DEVNULL,
        stdout=output, stderr=subprocess.PIPE, env={**os.environ, "LC_ALL": "C"},
    ) as process:
        report(0, 0)
        offset = 0
        pending = b""
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    _, stderr = process.communicate(timeout=min(2, remaining))
                except subprocess.TimeoutExpired:
                    stderr = None
                while chunk := os.pread(output.fileno(), 65536, offset):
                    offset += len(chunk)
                    *lines, pending = re.split(rb"[\r\n]", pending + chunk)
                    for line in lines:
                        if match := counter.match(line):
                            report(int(match[1].replace(b",", b"")), 0)
                if stderr is not None:
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command, stderr=stderr)
                    return ""
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def receiver_source() -> str:
    return Path(__file__).with_name("delivery_remote.py").read_text(encoding="utf-8")


@contextmanager
def delivery_connection(args: argparse.Namespace) -> Iterator[SSHConnection]:
    host = args.ssh_host
    root = normalize_destination(args.destination_path)
    with ExitStack() as stack:
        try:
            if not shutil.which("rsync") or not shutil.which("ssh"):
                raise RuntimeError("deliver_llm requires local rsync and the OpenSSH client")
            options = [
                *ssh_options(host, args.ssh_option),
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3",
            ]
            logger.info("Checking SSH delivery destination %s:%s", host, root)
            connection = stack.enter_context(ssh_connection(host, options))
            command = (
                "command -v rsync >/dev/null || { echo 'Delivery receiver: remote rsync is required' >&2; exit 1; }; "
                "command -v python3 >/dev/null || { echo 'Delivery receiver: remote python3 is required' >&2; exit 1; }; "
                + shlex.join(["python3", "-c", receiver_source(), "preflight", root])
            )
            run_with_retry([*connection.transport, host, command], connection=connection, timeout=60)
        except (OSError, RuntimeError) as exc:
            raise DeliverySetupError(f"Delivery preflight failed for {host}:{root}: {exc}") from exc
        yield connection


def encode_manifest(files: list[Record]) -> bytes:
    return json.dumps({raw["filename"]: [raw["size_bytes"], raw["sha256"]] for raw in files},
                      sort_keys=True, separators=(",", ":")).encode()


class Receiver:
    def __init__(self, name: str, manifest: bytes, root: str, connection: SSHConnection | None, *, host: str = "") -> None:
        self.session = connection
        self.name = name
        self.root = normalize_destination(root)
        self.host = connection.host if connection else host
        self.manifest = manifest
        self.identity = hashlib.sha256(self.manifest).hexdigest()
        self.source = receiver_source()

    @property
    def connection(self) -> SSHConnection:
        if self.session is None:
            raise SSHConnectionLost(f"No SSH connection to {self.host}")
        return self.session

    @property
    def transport(self) -> list[str]:
        return self.connection.transport

    def command(self, op: str, *args: str) -> str:
        return shlex.join(
            [
                "python3",
                "-c",
                self.source,
                op,
                self.root,
                self.name,
                self.identity,
                *args,
            ]
        )

    def inspect(self) -> tuple[bool, set[str]]:
        stdout = run_with_retry(
            [*self.transport, self.host, self.command("inspect")],
            self.manifest,
            connection=self.connection,
        )
        result = json.loads(stdout)
        return result["published"], set(result["verified"])

    def file(self, path: Path, raw: Record, verified: bool) -> FileStamp | None:
        root = path.parents[len(Path(raw["filename"]).parts) - 1]
        if path.is_symlink() or any(
            parent.is_symlink()
            for parent in path.parents
            if parent.is_relative_to(root)
        ):
            raise ValueError(f"Symlinks are not supported in restored payload: {path}")
        stamp = file_stamp(path)
        if verified:
            # Never remove unexpected local content when the destination was already correct.
            return (
                stamp if path_matches(path, raw["size_bytes"], raw["sha256"]) else None
            )
        if stamp[2] != raw["size_bytes"]:
            raise ValueError(f"Local file does not match the manifest: {path}")
        run_with_retry(
            [
                "rsync",
                "--times",
                "--inplace",
                "--no-whole-file",
                "--ignore-times",
                "--no-protect-args",
                "--timeout=60",
                "-e",
                shlex.join(self.transport),
                "--rsync-path",
                self.command("rsync", raw["filename"]),
                "--",
                str(path.absolute()),
                f"{self.host}:download-llm-partial",
            ],
            connection=self.connection,
            rsync_progress=True,
        )
        run_with_retry(
            [*self.transport, self.host, self.command("verify", raw["filename"])],
            self.manifest,
            connection=self.connection,
        )
        return stamp

    def publish(self) -> None:
        run_with_retry(
            [*self.transport, self.host, self.command("publish")], self.manifest,
            connection=self.connection,
        )


@dataclass
class Target:
    model: ModelPipeline
    receiver: Receiver
    progress: PhaseProgress
    inspected: bool = False
    published: bool = False
    verified: set[str] = field(default_factory=set)
    handled: set[str] = field(default_factory=set)
    failure: Exception | None = None
    recovery: Recovery = field(default_factory=Recovery)


class Delivery:
    """Dispatch independently of restore limits; commit receipts on the coordinator."""

    def __init__(self, notify: Callable[[], None], connection: SSHConnection | None, reconnect: Callable[[], SSHConnection], setup_failure: Exception | None = None) -> None:
        self.notify = notify
        self.connection = connection
        self.reconnect = reconnect
        self.setup_failure = setup_failure
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.targets: dict[str, Target] = {}
        self.failures: dict[str, Exception] = {}
        self.running: tuple[Target, str, Record | None, Future[Any], float] | None = (
            None
        )
        self.sent_bytes = 0
        self.send_seconds = 0.0

    def close(self) -> None:
        self.worker.shutdown(wait=True)

    def add(self, model: ModelPipeline) -> None:
        try:
            receiver = Receiver(model.name, encode_manifest(model.state["raw"]), model.args.destination_path, self.connection, host=model.args.ssh_host)
            progress = PhaseProgress(
                f"deliver_llm [{model.name} -> {receiver.host}:{receiver.root}]",
                {raw["filename"]: raw["size_bytes"] for raw in model.state["raw"]},
                awaiting_publication=True,
            )
            target = Target(model, receiver, progress)
            self.targets[model.name] = target
            if self.setup_failure is not None:
                target.recovery.defer(("inspect", ""), self.setup_failure)
        except (OSError, ValueError) as exc:
            self.failures[model.name] = exc
            logger.error("Delivery setup failed [%s]: %s", model.name, exc)

    def _submit(
        self, target: Target, op: str, raw: Record | None, work: Callable[[], Any]
    ) -> None:
        started = time.monotonic()
        key = (op, raw["filename"] if raw else "")
        recovery = key in target.recovery.pending
        def perform() -> Any:
            if self.connection is None or (replaying.get() and not self.connection.is_open()):
                self.connection = self.reconnect()
                self.setup_failure = None
            receiver = target.receiver
            receiver.session = self.connection
            if replaying.get() and op != "inspect":
                published, verified = receiver.inspect()
                if op == "publish" and published:
                    return None
                if raw and raw["filename"] in verified:
                    return receiver.file(target.model.output_path(raw), raw, True)
            return work()

        def run() -> Any:
            label = f"Delivery {op} [{target.model.name} -> {target.receiver.host}:{target.receiver.root}]"
            if raw is not None:
                label += f" {raw['filename']!r} ({len(target.verified)}/{len(target.model.state['raw'])} files verified)"
            def report_work() -> Any:
                item = raw["filename"] if raw is not None else target.model.name
                with target.progress.work(item, label, stage=None if op == "file" else op):
                    return perform()

            return attempt(report_work, recovery=recovery)

        future = self.worker.submit(run)
        self.running = target, op, raw, future, started
        future.add_done_callback(lambda _: self.notify())

    def collect(self) -> bool:
        if self.running is None:
            return False
        target, op, raw, future, started = self.running
        if not future.done():
            return False
        self.running = None
        model = target.model
        key = (op, raw["filename"] if raw else "")
        try:
            result = future.result()
            if op == "inspect":
                target.published, target.verified = result
                target.inspected = True
                if target.published:
                    target.progress.published()
                target.progress.reuse(target.verified)
            elif op == "publish":
                target.published = True
                target.progress.published()
            elif raw is not None:
                name = raw["filename"]
                if name not in target.verified:
                    self.sent_bytes += raw["size_bytes"]
                    self.send_seconds += time.monotonic() - started
                target.verified.add(name)
                target.progress.checkpoint(name)
                target.handled.add(name)
                logger.info("Delivered [%s] %s (SHA-256 verified)", model.name, name)
                if result is not None and not model.args.keep_local:
                    local = model.directory / expected_restored_path(name)
                    if file_stamp(local) != result:
                        raise RuntimeError(
                            f"Retaining file changed during delivery: {local}"
                        )
                    receipts = model.state.setdefault(
                        "delivery_receipts", {}
                    ).setdefault(destination_id(model.args), {})
                    receipts[name] = raw["sha256"]
                    model.save()  # A crash after unlink can still resume without restoring again.
                    local.unlink()
                    for record in model.state["restore"]:
                        if record["raw_filename"] == name:
                            record["deleted"] = True
                            break
                    model.save()
            target.recovery.checkpoint(key)
        except Exception as exc:  # noqa: BLE001 - isolate delivery from pull/restore
            if future.exception() is exc and transient(exc):
                target.recovery.defer(key, exc)
                return True
            target.failure = self.failures[model.name] = exc
            logger.error("Delivery failed [%s] (%s): %s", model.name, op, exc)
        return True

    def submit_next(self, *, recover: bool = False) -> bool:
        if self.running is not None:
            return False
        candidates: list[tuple[int, Target, Record, Path]] = []
        publish: list[Target] = []
        for target in self.targets.values():
            if target.failure is not None:
                continue
            if not target.inspected:
                if target.recovery.blocked(("inspect", "")):
                    continue
                self._submit(target, "inspect", None, target.receiver.inspect)
                return True
            model = target.model
            raw_list = model.state["raw"]
            for raw in raw_list:
                name = raw["filename"]
                if target.recovery.blocked(("file", name)):
                    continue
                if name in target.handled or (
                    name in target.verified and model.args.keep_local
                ):
                    continue
                if model.restoring and name not in model.restored:
                    continue
                path = model.output_path(raw)
                if path.is_file():
                    candidates.append((raw["size_bytes"], target, raw, path))
            if len(target.verified) == len(raw_list) and not target.published and not target.recovery.blocked(("publish", "")):
                publish.append(target)
        if candidates:
            _, target, raw, path = max(candidates, key=lambda item: item[0])
            verified = raw["filename"] in target.verified
            self._submit(
                target, "file", raw, lambda: target.receiver.file(path, raw, verified)
            )
            return True
        if publish:
            target = publish[0]
            self._submit(target, "publish", None, target.receiver.publish)
            return True
        if recover:
            pending = [target for target in self.targets.values() if target.recovery.pending and not target.failure]
            if pending:
                for target in pending:
                    try:
                        target.recovery.advance()
                    except RuntimeError as exc:
                        target.failure = self.failures[target.model.name] = exc
                eligible = [target for target in pending if not target.failure]
                if not eligible:
                    return False
                pause(max(target.recovery.wait_seconds() for target in eligible))
                if shutdown.signum:
                    return False
                return self.submit_next()
        return False

    def finish(self) -> None:
        for name, target in self.targets.items():
            if not target.published and name not in self.failures:
                missing = len(target.model.state["raw"]) - len(target.verified)
                self.failures[name] = RuntimeError(
                    f"{missing} file(s) not verified at destination; rerun delivery after restoring missing local files"
                )
            if target.model.restoring:
                restored = len(target.model.restored)
                total = len(target.model.state["raw"])
                logger.info(
                    "Restore [%s]: %s (%d/%d files)",
                    name,
                    "done"
                    if target.model.failure is None and restored == total
                    else "incomplete",
                    restored,
                    total,
                )
            if target.published and name not in self.failures:
                logger.info("Delivery [%s]: done", name)
        for name, exc in self.failures.items():
            logger.error("Delivery [%s]: incomplete: %s", name, exc)
