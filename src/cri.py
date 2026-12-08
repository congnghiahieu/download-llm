"""Receive model images through the node's configured CRI endpoint."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.constants import (
    ALPINE_IMAGE_NAME,
    EXTRACTED_DIRNAME,
    MODEL_PARTS_CONTAINER_DIR,
    PARTS_DIRNAME,
)
from src.run_logging import logger
from src.runtime import current
from src.shutdown import runtime_process

LABEL = "download-llm.job"


def command(*args: str) -> str:
    argv = current.get().command(*args)
    with runtime_process(
        argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        output, error = process.communicate()
        if process.returncode:
            raise RuntimeError(
                f"{' '.join(argv)}: {error.strip() or output.strip() or process.returncode}"
            )
    return output.strip()


def full_reference(reference: str) -> str:
    first, slash, _ = reference.partition("/")
    if not slash:
        return "docker.io/library/" + reference
    if first == "localhost" or "." in first or ":" in first:
        return reference
    return "docker.io/" + reference


def images() -> list[dict[str, Any]]:
    return json.loads(command("images", "-o", "json"))["images"] or []


def _refs(image: dict[str, Any], field: str) -> set[str]:
    return {full_reference(ref) for ref in image.get(field) or []}


def image_for(reference: str, inventory: list[dict[str, Any]]) -> dict[str, Any] | None:
    ref = full_reference(reference)
    return next(
        (i for i in inventory if ref in _refs(i, "repoTags") | _refs(i, "repoDigests")),
        None,
    )


def pull(reference: str, *, cached_ok: bool = False) -> str | None:
    before = images()
    if cached_ok and image_for(reference, before):
        return None
    command("pull", full_reference(reference))
    image = image_for(reference, images())
    if image is None:
        raise RuntimeError(
            f"CRI pull finished but {reference} is absent from the image service"
        )
    return None if any(i["id"] == image["id"] for i in before) else image["id"]


def remove_owned(reference: str, owned: str | None) -> bool:
    inventory = images()
    image = image_for(reference, inventory)
    if image is None:
        return True
    aliases = [i for i in inventory if i["id"] == image["id"]]
    tags = set().union(*(_refs(i, "repoTags") for i in aliases))
    digests = set().union(*(_refs(i, "repoDigests") for i in aliases))
    ref = full_reference(reference)
    repo = ref.partition("@")[0] if "@" in ref else ref.rsplit(":", 1)[0]
    shared = (
        bool(tags - {ref})
        or len(digests) > 1
        or any(d.partition("@")[0] != repo for d in digests)
    )
    if image["id"] != owned or image.get("pinned") or shared:
        logger.info("Keeping pre-existing, pinned or shared CRI image %s", reference)
        return False
    containers = json.loads(command("ps", "-a", "-o", "json"))["containers"] or []
    for container in containers:
        refs = {
            container.get("imageRef"),
            container.get("imageId"),
            container.get("image", {}).get("image"),
        }
        if refs & (tags | digests | {owned, ref, reference}):
            logger.info("Keeping CRI image in use: %s", reference)
            return False
    command("rmi", ref)
    return True


def storage_path() -> Path | None:
    try:
        info = json.loads(command("imagefsinfo", "-o", "json"))
        paths = {Path(fs["fsId"]["mountpoint"]) for fs in info["imageFilesystems"]}
        if len(paths) == 1:
            return paths.pop()
    except (RuntimeError, KeyError, TypeError, ValueError):
        pass
    return None


def _base(directory: Path) -> Path:
    return directory / EXTRACTED_DIRNAME / PARTS_DIRNAME


def _cleanup(job: Path) -> None:
    selector = f"{LABEL}={job.name[5:]}"
    try:
        if (job / "pod.json").exists():
            for cid in command("ps", "-a", "--label", selector, "-q").split():
                command("rm", "--force", cid)
            for pod in command("pods", "--label", selector, "-q").split():
                command("stopp", pod)
                command("rmp", pod)
        probe_image = job / "probe-image-id"
        if probe_image.is_file():
            remove_owned(ALPINE_IMAGE_NAME, probe_image.read_text().strip())
        shutil.rmtree(job)
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(
            f"CRI cleanup incomplete: {selector}, journal {job}: {exc}"
        ) from exc


def recover(directory: Path) -> None:
    # Caller owns model_lock. Only jobs belonging to this model may be recovered.
    for job in _base(directory).glob(".cri-*"):
        if re.fullmatch(r"\.cri-[0-9a-f]{32}", job.name) and not job.is_symlink():
            _cleanup(job)


@contextmanager
def staged(
    directory: Path, image: str, script: str, *, probe: bool = False
) -> Iterator[Path]:
    job = (_base(directory) / (".cri-" + uuid4().hex)).absolute()
    job.mkdir(mode=0o700, parents=True)
    try:
        if probe:
            owned = pull(image, cached_ok=True)
            if owned:
                (job / "probe-image-id").write_text(owned)
        output = job / "parts"
        output.mkdir()
        labels = {LABEL: job.name[5:]}
        pod = {
            "metadata": {
                "name": "download-llm-" + job.name[5:],
                "namespace": "download-llm",
                "uid": job.name[5:],
                "attempt": 0,
            },
            "labels": labels,
            "log_directory": str(job),
            "linux": {},
        }
        container = {
            "metadata": {"name": "extract"},
            "labels": labels,
            "image": {"image": full_reference(image)},
            "command": ["/bin/sh", "-ec", script],
            "mounts": [{"container_path": "/output", "host_path": str(output)}],
            "log_path": "extract.log",
            "linux": {
                "security_context": {
                    "run_as_user": {"value": os.getuid()},
                    "run_as_group": {"value": os.getgid()},
                }
            },
        }
        sandbox_path, config_path = job / "pod.json", job / "container.json"
        sandbox_path.write_text(json.dumps(pod))
        config_path.write_text(json.dumps(container))
        pod_id = command("runp", str(sandbox_path))
        cid = command("create", pod_id, str(config_path), str(sandbox_path))
        command("start", cid)
        while True:
            status = json.loads(command("inspect", "-o", "json", cid))["status"]
            if status["state"] == "CONTAINER_EXITED":
                if status["exitCode"]:
                    raise RuntimeError(
                        f"CRI container {cid} exited {status['exitCode']}: {command('logs', cid)}"
                    )
                break
            if status["state"] != "CONTAINER_RUNNING":
                raise RuntimeError(
                    f"Unexpected CRI container state: {cid}: {status['state']}"
                )
            time.sleep(0.5)
        yield output
    finally:
        _cleanup(job)


def preflight(directory: Path) -> None:
    with staged(
        directory, ALPINE_IMAGE_NAME, "printf ok > /output/probe", probe=True
    ) as output:
        probe = output / "probe"
        if probe.read_bytes() != b"ok":
            raise RuntimeError(f"CRI bind mount check failed: {probe}")
        probe.unlink()


def extract(directory: Path, image: str):
    return staged(directory, image, f"cp -R {MODEL_PARTS_CONTAINER_DIR}/. /output/")
