"""Copy manifest-listed restored weights, optionally relaying two SSH sessions."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

from src.delivery import Receiver, encode_manifest, receiver_source
from src.delivery_remote import META, SUFFIX
from src.run_logging import activity, logger
from src.sizes import human_size
from src.ssh import SSHConnection, ssh_connection, ssh_options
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
    receiver: Receiver, source: SSHConnection | None, folder: Path, files: list[dict]
) -> None:
    label = f"{receiver.host}:{receiver.root}/{receiver.name}"
    with activity(f"Inspecting destination {label}"):
        published, verified = receiver.inspect()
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
        with activity(message), subprocess.Popen(command, stdout=subprocess.PIPE) as reader:
            assert reader.stdout is not None
            try:
                subprocess.run(
                    [
                        *receiver.transport,
                        receiver.host,
                        receiver.command("stream", key),
                    ],
                    stdin=reader.stdout,
                    check=True,
                )
            except BaseException:
                reader.kill()
                raise
            finally:
                reader.stdout.close()
            if reader.wait():
                raise RuntimeError(f"Source read failed for {folder / key}")
        verified.add(key)
        logger.info("Verified %d/%d files at %s: %r", len(verified), len(files), label, key)
    with activity(f"Verifying and publishing {label}"):
        receiver.publish()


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


def distribute_model(
    name: str,
    files: list[dict],
    folder: Path,
    source: SSHConnection | None,
    targets: list[tuple[str, str]],
    options: list[str],
    delete_source: bool,
) -> bool:
    manifest = encode_manifest(files)
    with activity(f"Checking source SHA-256: {source.host if source else 'local'}:{folder}"):
        output = subprocess.check_output(
            source_command(source, "source-check", folder), input=manifest
        )
    stamp = output.decode().strip()
    complete = True
    with source_guard(source, folder) if delete_source else nullcontext():
        for index, (host, path) in enumerate(targets, 1):
            logger.info("[%s] Destination %d/%d: %s:%s", name, index, len(targets), host, path)
            try:
                with ssh_connection(host, ssh_options(host, options)) as connection:
                    distribute_to(
                        Receiver(name, manifest, path, connection),
                        source,
                        folder,
                        files,
                    )
                logger.info("Distributed %s to %s:%s", name, host, path)
            except (
                subprocess.CalledProcessError,
                OSError,
                ValueError,
                RuntimeError,
            ) as exc:
                complete = False
                logger.error(
                    "Distribution failed [%s -> %s:%s]: %s",
                    name,
                    host,
                    path,
                    diagnostic(exc),
                )
    if complete and delete_source:
        with activity(f"Rechecking and deleting verified source {folder}"):
            subprocess.run(
                source_command(source, "source-delete", folder, stamp),
                input=manifest,
                check=True,
            )
        logger.info("Removed verified source payload %s", folder)
    return complete


def diagnostic(exc: Exception) -> str:
    # Subprocess commands contain the entire remote program; its stderr is already visible.
    if isinstance(exc, subprocess.CalledProcessError):
        return f"command exited {exc.returncode}"
    return str(exc)


def run_distribution(args: argparse.Namespace) -> int:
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
    session = (
        ssh_connection(args.source_host, ssh_options(args.source_host, options))
        if args.source_host
        else nullcontext(None)
    )
    logger.info(
        "Distributing %d model(s) from %s:%s to %d destination(s)",
        len(models), args.source_host or "local", source_root, len(targets),
    )
    with session as source:
        for index, (name, files) in enumerate(models.items(), 1):
            total = sum(item["size_bytes"] for item in files)
            logger.info(
                "Model %d/%d: %s (%d files, %s)",
                index, len(models), name, len(files), human_size(total),
            )
            folder = source_root / name
            if args.source_layout == "weights":
                folder = folder / "extracted" / "restored"
            try:
                if not distribute_model(
                    name, files, folder, source, targets, options, args.delete_source
                ):
                    failed = True
            except (
                subprocess.CalledProcessError,
                OSError,
                RuntimeError,
                ValueError,
            ) as exc:
                failed = True
                logger.error(
                    "Source operation failed [%s]: %s", folder, diagnostic(exc)
                )
    return int(failed)
