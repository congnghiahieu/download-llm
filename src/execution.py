from __future__ import annotations

import argparse
import os
import shlex
import sys
import time

from src.constants import PHASE_PULL_LLM
from src.huggingface import parse_huggingface_url
from src.naming import safe_path_name
from src.phases import PHASE_HANDLERS
from src.run_logging import logger, redact


def resolve_pull_targets(
    args: argparse.Namespace,
) -> list[tuple[str, str]]:
    from src.state import get_huggingface_links, get_model_names

    links = get_huggingface_links(args)
    if not links:
        raise ValueError(f"--huggingface-link is required for {PHASE_PULL_LLM}")
    seen: dict[str, None] = {}
    for link in links:
        seen.setdefault(link, None)
    unique_links = list(seen.keys())

    explicit_names = get_model_names(args)
    if len(unique_links) > 1 and explicit_names:
        print(
            "WARNING: --model-name is ignored with multiple --huggingface-link values; "
            "model names are derived from each link.",
            file=sys.stderr,
            flush=True,
        )
    targets: list[tuple[str, str]] = []
    for link in unique_links:
        repo_id, _ = parse_huggingface_url(link, getattr(args, "revision", None))
        if len(unique_links) == 1 and explicit_names:
            model_name = safe_path_name(explicit_names[0])
        else:
            model_name = safe_path_name(repo_id.split("/", 1)[1])
        targets.append((link, model_name))
    return targets


def copy_args_for_model(
    args: argparse.Namespace,
    model_name: str,
    huggingface_link: str | None = None,
) -> argparse.Namespace:
    single = argparse.Namespace(**vars(args))
    single.model_name = model_name
    single.model_names = [model_name]
    if huggingface_link is not None:
        single.huggingface_link = huggingface_link
        single.huggingface_links = [huggingface_link]
    return single


def run_phases_for_model(args: argparse.Namespace) -> None:
    label = args.model_name or ""
    for phase in args.phases:
        start = time.monotonic()
        logger.info("Phase %s started [model=%r]", phase, label)
        try:
            PHASE_HANDLERS[phase](args)
        except Exception as exc:
            logger.error(
                "Phase %s failed [model=%r] (%s)", phase, label, type(exc).__name__
            )
            raise
        logger.info(
            "Phase %s finished [model=%r] (%.2fs)",
            phase,
            label,
            time.monotonic() - start,
        )


def detect_command_prefix() -> str:
    executable = sys.executable or ""
    if (
        os.environ.get("VIRTUAL_ENV")
        or os.environ.get("UV_PROJECT_ENVIRONMENT")
        or ".venv" in executable
    ):
        return "uv run python main.py"
    return "python3 main.py"


def phase_argv(item: argparse.Namespace) -> list[str]:
    from src.state import get_huggingface_links, get_model_names

    parts = ['--phases', ','.join(item.phases)]
    for link in get_huggingface_links(item):
        parts.extend(['--huggingface-link', link])
    for name in get_model_names(item):
        parts.extend(['--model-name', name])
    for flag in ('revision', 'runtime', 'docker_namespace', 'docker_pull_prefix', 'max_part_size',
                 'max_docker_image_size', 'model_weights_dir', 'ssh_host', 'destination_path', 'max_workers'):
        if (value := getattr(item, flag, None)) is not None:
            parts.extend(['--' + flag.replace('_', '-'), str(value)])
    for option in getattr(item, "ssh_option", []):
        parts.extend(['--ssh-option', option])
    for task, count in getattr(item, 'task_limit', None) or []:
        parts.extend(['--task-limit', task, str(count)])
    for flag in ("keep_raw", "keep_parts", "keep_images", "prefetch_images", "keep_extracted_parts", "keep_local", "accept_disk_peak_risk"):
        if getattr(item, flag, False):
            parts.append(f"--{flag.replace('_', '-')}")
    return parts


def build_retry_command(item: argparse.Namespace) -> str:
    argv = phase_argv(item)
    if any(redact(value) != value for value in argv):
        return detect_command_prefix()
    return f'{detect_command_prefix()} {shlex.join(argv)}'


def report_multi_failures(
    failures: dict[str, BaseException],
    retry_commands: dict[str, str],
    total: int,
) -> None:
    print(f"FAILED {len(failures)}/{total} model(s):", flush=True)
    for label in sorted(failures):
        exc = failures[label]
        print(
            f"FAILED [{label}]: {type(exc).__name__}: {exc}",
            flush=True,
        )
    print("Retry each failed model individually:", flush=True)
    for label in sorted(failures):
        print(f"  {retry_commands[label]}", flush=True)
    print(
        "Or rerun the original command: completed files and entries "
        "are skipped via state.json, only unfinished work resumes.",
        flush=True,
    )
    summary = ", ".join(sorted(failures.keys()))
    raise RuntimeError(f"{len(failures)} model(s) failed: {summary}")


def run_parallel_models(
    work_items: list[argparse.Namespace], args: argparse.Namespace
) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_workers = getattr(args, "max_workers", None) or len(work_items)
    max_workers = max(1, min(max_workers, len(work_items)))
    print(
        f"Running {len(work_items)} models in parallel with {max_workers} workers",
        flush=True,
    )
    retry_commands = {
        (item.model_name or ""): build_retry_command(item) for item in work_items
    }
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_label = {
            executor.submit(run_phases_for_model, item): (item.model_name or "")
            for item in work_items
        }
        failures: dict[str, BaseException] = {}
        for future in as_completed(future_to_label):
            label = future_to_label[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - collect per-model failures
                failures[label] = exc
                print(
                    f"FAILED [{label}]: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        if failures:
            report_multi_failures(failures, retry_commands, len(work_items))


def run_sequential_models(
    work_items: list[argparse.Namespace], args: argparse.Namespace | None = None
) -> None:
    print(
        f"Running {len(work_items)} models sequentially in input order",
        flush=True,
    )
    retry_commands = {
        (item.model_name or ""): build_retry_command(item) for item in work_items
    }
    failures: dict[str, BaseException] = {}
    for item in work_items:
        label = item.model_name or ""
        try:
            run_phases_for_model(item)
        except Exception as exc:  # noqa: BLE001 - best effort, continue next model
            failures[label] = exc
            print(
                f"FAILED [{label}]: {type(exc).__name__}: {exc}",
                flush=True,
            )
    if failures:
        report_multi_failures(failures, retry_commands, len(work_items))


def run_multi_models(
    work_items: list[argparse.Namespace], args: argparse.Namespace
) -> None:
    if getattr(args, "max_workers", None) == 1:
        run_sequential_models(work_items, args)
    else:
        run_parallel_models(work_items, args)
