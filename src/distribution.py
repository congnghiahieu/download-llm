"""Copy manifest-listed restored weights, optionally relaying two SSH sessions."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path

from src.delivery import Receiver, encode_manifest, receiver_source
from src.delivery_remote import META, SUFFIX
from src.network_retry import Job, diagnostic, run_groups, transient
from src.progress import PhaseProgress, current_byte_progress
from src.run_logging import activity, logger
from src.sizes import human_size
from src.ssh import SSHConnection, SSHConnectionLost, ssh_connection, ssh_options
from src.state import effective_base_dir, load_state, resolve_model_names
from src.transfer import normalize_destination


def manifest_files(directory: Path) -> list[dict]:
    if directory.name.startswith(META) or directory.name.endswith(SUFFIX):
        raise ValueError(f"Reserved delivery model name: {directory.name}")
    files = load_state(directory)["raw"]
    paths: set[Path] = set()
    for item in files:
        key = item["filename"]
        path = Path(key)
        if (
            not path.parts
            or path.is_absolute()
            or path.as_posix() != key
            or ".." in path.parts
            or path.parts[0] == META
            or "\x00" in key
            or path in paths
        ):
            raise ValueError(f"Invalid or duplicate manifest path: {key!r}")
        if (
            type(item["size_bytes"]) is not int
            or item["size_bytes"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", item.get("sha256") or "")
        ):
            raise ValueError(f"Invalid manifest size or SHA-256: {key}")
        paths.add(path)
    if not files or any(parent in paths for path in paths for parent in path.parents):
        raise ValueError(f"Empty or conflicting manifest: {directory}")
    return files


def source_command(
    connection: SSHConnection | None, op: str, folder: Path, *args: str
) -> list[str]:
    command = ["-c", receiver_source(), op, str(folder), *args]
    if connection is None:
        return [sys.executable, *command]
    return [*connection.transport, connection.host, shlex.join(["python3", *command])]


def distribute_to(
    receiver: Receiver,
    source: SSHConnection | None,
    folder: Path,
    files: list[dict],
    checkpoints: set[str],
    progress: PhaseProgress,
) -> None:
    label = f"{receiver.host}:{receiver.root}/{receiver.name}"
    with progress.work(receiver.name, f"Inspecting destination {label}", stage="inspect"):
        published, verified = receiver.inspect()
    checkpoints.update(verified)
    if published:
        progress.published()
    progress.reuse(verified)
    if published:
        logger.info("Already published and verified: %s", label)
        return
    logger.info("%s: %d/%d files already verified", label, len(verified), len(files))
    for index, item in enumerate(files, 1):
        key = item["filename"]
        if key in verified:
            continue
        command = source_command(source, "source-read", folder, key)
        message = (
            f"Streaming and verifying {label}: file {index}/{len(files)} "
            f"{key!r} ({human_size(item['size_bytes'])})"
        )
        with (
            progress.work(key, message),
            tempfile.TemporaryFile() as source_error,
            subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=source_error
            ) as reader,
        ):
            assert reader.stdout is not None
            try:
                with subprocess.Popen(
                    [
                        *receiver.transport,
                        receiver.host,
                        receiver.command("stream", key, "progress"),
                    ],
                    stdin=reader.stdout,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                ) as writer:
                    assert writer.stderr is not None
                    tail: deque[str] = deque(maxlen=8)
                    report = current_byte_progress()
                    for line in writer.stderr:
                        if line.startswith("download-llm-stream-bytes "):
                            position = line.removeprefix("download-llm-stream-bytes ").strip()
                            if position.isascii() and position.isdecimal():
                                if report is not None:
                                    report(int(position), 0)
                                continue
                        print(line, end="", file=sys.stderr, flush=True)
                        tail.append(line[-2000:])
                    if writer.wait():
                        raise subprocess.CalledProcessError(
                            writer.returncode, "ssh stream", stderr="".join(tail)
                        )
            except subprocess.CalledProcessError as exc:
                if reader.poll() is None:
                    reader.kill()
                reader.wait()
                source_error.seek(0)
                detail = source_error.read().decode(errors="replace").strip()
                if source and detail and transient(RuntimeError(detail)):
                    raise SSHConnectionLost(detail) from exc
                if not receiver.connection.is_open() or (
                    source and not source.is_open()
                ):
                    raise SSHConnectionLost(f"Lost SSH stream for {key}") from exc
                raise
            finally:
                reader.stdout.close()
            if reader.wait():
                if source and not source.is_open():
                    raise SSHConnectionLost(f"Lost SSH source for {key}")
                source_error.seek(0)
                raise RuntimeError(
                    f"Source read failed for {folder / key}: {source_error.read().decode(errors='replace')}"
                )
        verified.add(key)
        checkpoints.add(key)
        progress.checkpoint(key)
        logger.info(
            "Verified %d/%d files at %s: %r", len(verified), len(files), label, key
        )
    with progress.work(receiver.name, f"Verifying and publishing {label}", stage="publish"):
        receiver.publish()
    progress.published()


@contextmanager
def source_guard(source: SSHConnection | None, folder: Path) -> Iterator[None]:
    with subprocess.Popen(
        source_command(source, "source-guard", folder),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as guard:
        assert guard.stdin is not None and guard.stdout is not None
        try:
            if guard.stdout.readline() != b"ready\n":
                raise RuntimeError(f"Cannot guard source directory: {folder}")
            yield
        finally:
            guard.stdin.close()
        if guard.wait():
            raise RuntimeError(f"Source guard lost: {folder}")


def run_distribution(args: argparse.Namespace) -> int:
    with ExitStack() as sessions:
        return _run_distribution(args, sessions)


def _run_distribution(args: argparse.Namespace, sessions: ExitStack) -> int:
    root = effective_base_dir(args)
    names = dict.fromkeys(resolve_model_names(args, "distribute", base_dir=root))
    models = {name: manifest_files(root / name) for name in names}
    targets = list(
        dict.fromkeys((host, normalize_destination(path)) for host, path in args.to)
    )
    options = ["ConnectTimeout=15", "ServerAliveInterval=15", "ServerAliveCountMax=3"]
    failed = False
    source_root = (
        Path(normalize_destination(args.source_root))
        if args.source_host
        else root.absolute()
    )
    source_connection: SSHConnection | None = None

    def source_session() -> SSHConnection | None:
        nonlocal source_connection
        if args.source_host and (
            not source_connection or not source_connection.is_open()
        ):
            sessions.close()
            source_connection = sessions.enter_context(
                ssh_connection(args.source_host, ssh_options(args.source_host, options))
            )
        return source_connection

    logger.info(
        "Distributing %d model(s) from %s:%s to %d destination(s)",
        len(models),
        args.source_host or "local",
        source_root,
        len(targets),
    )
    stamps: dict[str, str] = {}
    checkpoints: dict[Job, set[str]] = {}
    progress: dict[Job, PhaseProgress] = {}
    folders = {name: source_root / name for name in names}
    if args.source_layout == "weights":
        folders = {
            name: path / "extracted" / "restored" for name, path in folders.items()
        }

    def deliver(key: Job, host: str, path: str, index: int) -> None:
        name = key[0]
        folder = folders[name]
        manifest = encode_manifest(models[name])
        logger.info(
            "[%s] Destination %d/%d: %s:%s", name, index, len(targets), host, path
        )
        source = source_session()
        try:
            if name not in stamps:
                with activity(f"Checking source SHA-256: {folder}"):
                    stamps[name] = (
                        subprocess.check_output(
                            source_command(source, "source-check", folder),
                            input=manifest,
                            stderr=subprocess.PIPE,
                        )
                        .decode()
                        .strip()
                    )
            guard = (
                source_guard(source, folder) if args.delete_source else nullcontext()
            )
            with guard, ssh_connection(host, ssh_options(host, options)) as connection:
                distribute_to(
                    Receiver(name, manifest, path, connection),
                    source,
                    folder,
                    models[name],
                    checkpoints[key],
                    progress[key],
                )
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            if source and not source.is_open():
                raise SSHConnectionLost(f"Lost SSH source for {name}") from exc
            raise
        logger.info("Distributed %s to %s:%s", name, host, path)

    jobs = {}
    for model_index, name in enumerate(models, 1):
        total = sum(item["size_bytes"] for item in models[name])
        logger.info(
            "Model %d/%d: %s (%d files, %s)",
            model_index,
            len(models),
            name,
            len(models[name]),
            human_size(total),
        )
        for index, (host, path) in enumerate(targets, 1):
            key = (name, f"{host}:{path}")
            checkpoints[key] = set()
            progress[key] = PhaseProgress(
                f"distribute [{name} -> {host}:{path}]",
                {item["filename"]: item["size_bytes"] for item in models[name]},
                awaiting_publication=True,
            )
            jobs[key] = partial(deliver, key, host, path, index)
    results, errors = run_groups(jobs, verified=lambda key: len(checkpoints[key]))
    for key, error in errors.items():
        logger.error("Distribution failed %s: %s", key, diagnostic(error))
    if args.delete_source:
        for name, folder in folders.items():
            if not all((name, f"{host}:{path}") in results for host, path in targets):
                continue
            try:
                source = source_session()
                with activity(f"Rechecking and deleting verified source {folder}"):
                    subprocess.run(
                        source_command(source, "source-delete", folder, stamps[name]),
                        input=encode_manifest(models[name]),
                        stderr=subprocess.PIPE,
                        check=True,
                    )
                logger.info("Removed verified source payload %s", folder)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                failed = True
                logger.error(
                    "Source cleanup unconfirmed [%s]: %s", folder, diagnostic(exc)
                )
                if args.source_host:
                    try:
                        status = subprocess.check_output(
                            source_command(source_session(), "source-status", folder),
                            stderr=subprocess.PIPE,
                        )
                        logger.error(
                            "Source path after cleanup [%s]: %s",
                            folder,
                            status.decode().strip(),
                        )
                    except (
                        OSError,
                        RuntimeError,
                        subprocess.CalledProcessError,
                    ) as probe:
                        logger.error(
                            "Cannot confirm source path [%s]: %s",
                            folder,
                            diagnostic(probe),
                        )
    return int(failed or bool(errors))
