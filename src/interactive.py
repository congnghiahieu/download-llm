from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from src.console import Confirm, Console, Panel, Prompt, Table
from src.constants import (
    BASE_DIR,
    DEFAULT_DOCKER_NAMESPACE,
    DEFAULT_MAX_DOCKER_IMAGE_SIZE,
    DEFAULT_MAX_PART_SIZE,
    DOCKER_PULL_PREFIX_ENV,
    MODEL_WEIGHTS_DIR_ENV,
    PHASE_DELIVER_LLM,
    PHASE_PULL_DOCKERHUB,
    PHASE_PULL_LLM,
    PHASE_PUSH_DOCKER,
    PHASE_RESTORE_LLM,
)
from src.execution import detect_command_prefix, phase_argv
from src.interactive_prompts import (
    FLOW_PULL_PUSH,
    FLOW_RESTORE,
    prompt_execution_mode,
    prompt_hf_token,
    prompt_keep_flags,
    prompt_links,
    prompt_model_names,
    prompt_model_selection,
    prompt_output_format,
    prompt_phases,
    prompt_sizes,
    prompt_weights_dir,
    show_available_models,
)
from src.run_history import (
    Batch,
    announce,
    command,
    history,
    recoverable,
    retry_message,
)
from src.shutdown import retry_hint

if TYPE_CHECKING:
    from src.planning import PhasePlan

__all__ = [
    "FLOW_PULL_PUSH",
    "FLOW_RESTORE",
    "build_args",
    "prompt_execution_mode",
    "prompt_hf_token",
    "prompt_keep_flags",
    "prompt_links",
    "prompt_model_names",
    "prompt_output_format",
    "prompt_phases",
    "prompt_sizes",
    "prompt_weights_dir",
    "run_interactive",
    "show_available_models",
    "show_summary",
]


def show_summary(
    console: Console,
    phases: list[str],
    links: list[str],
    models: list[str],
    revision: str | None,
    namespace: str | None,
    prefix: str | None,
    max_workers: int | None,
    hf_token_set: bool,
    weights_dir: str | None = None,
    max_part_size: str | None = None,
    max_docker_image_size: str | None = None,
    keep_flags: dict[str, bool] | None = None,
) -> None:
    table = Table(title="Selected configuration")
    table.add_column("Key")
    table.add_column("Value")
    if weights_dir is not None:
        table.add_row("model-weights-dir", weights_dir)
    table.add_row("phases", ",".join(phases))
    if links:
        table.add_row("huggingface-links", "\n".join(links))
    if models:
        table.add_row("model-names", "\n".join(models))
    if revision is not None:
        table.add_row("revision", revision)
    if namespace is not None:
        table.add_row("docker-namespace", namespace)
    if prefix is not None:
        table.add_row("docker-pull-prefix", prefix)
    if max_part_size is not None:
        table.add_row("max-part-size", max_part_size)
    if max_docker_image_size is not None:
        table.add_row("max-docker-image-size", max_docker_image_size)
    if keep_flags:
        enabled = [key for key, value in keep_flags.items() if value]
        table.add_row("keep-flags", ", ".join(enabled) if enabled else "none")
    if max_workers is None:
        table.add_row("execution", "parallel (default workers)")
    elif max_workers == 1:
        table.add_row("execution", "sequential")
    else:
        table.add_row("execution", f"parallel ({max_workers} workers)")
    table.add_row("HF_TOKEN", "set" if hf_token_set else "not set")
    console.print(table)


def build_args(
    phases: list[str],
    links: list[str],
    models: list[str],
    revision: str | None,
    namespace: str,
    prefix: str | None,
    max_workers: int | None,
    weights_dir: str | None = None,
    max_part_size: str | None = None,
    max_docker_image_size: str | None = None,
    keep_flags: dict[str, bool] | None = None,
) -> argparse.Namespace:
    from src.sizes import parse_size

    part_size = max_part_size or DEFAULT_MAX_PART_SIZE
    image_size = max_docker_image_size or DEFAULT_MAX_DOCKER_IMAGE_SIZE
    flags = keep_flags or {}
    return argparse.Namespace(
        phases=phases,
        runtime="auto",
        list_models=False,
        output="table",
        model_weights_dir=weights_dir
        or os.environ.get(MODEL_WEIGHTS_DIR_ENV, BASE_DIR.as_posix()),
        huggingface_links=list(links),
        huggingface_link=links[0] if links else None,
        model_names=list(models),
        model_name=models[0] if models else None,
        revision=revision,
        docker_namespace=namespace,
        docker_pull_prefix=prefix,
        max_part_size=part_size,
        max_docker_image_size=image_size,
        max_part_size_bytes=parse_size(part_size),
        max_docker_image_size_bytes=parse_size(image_size),
        max_workers=max_workers,
        keep_raw=bool(flags.get("keep_raw", False)),
        keep_parts=bool(flags.get("keep_parts", False)),
        keep_images=bool(flags.get("keep_images", False)),
        prefetch_images=bool(flags.get("prefetch_images", False)),
        keep_extracted_parts=bool(flags.get("keep_extracted_parts", False)),
    )


def confirm_run(message: str, *, default: bool) -> bool:
    if Confirm.ask(message, default=default):
        return True
    sys.stderr.write(retry_hint.get().decode())
    return False


def replay(console: Console, batch: Batch) -> int:
    from src.cli import execute, parse_args

    def run() -> int:
        configs = [parse_args(argv) for argv in batch]
        if all(args.cleanup for args in configs):
            from src.cleanup import (
                apply_cleanup_batch,
                make_cleanup_plans,
                render_cleanup,
            )

            cleanup = []
            for args in configs:
                categories = set(args.delete)
                for plan in make_cleanup_plans(args, categories):
                    render_cleanup(plan, categories)
                    cleanup.append((plan, categories))
            return apply_cleanup_batch(cleanup, confirm=lambda: confirm_run('Remove the selected local data?', default=False))
        for args in configs:
            if args.phases:
                args.interactive_plan = True
                if PHASE_PULL_LLM in args.phases:
                    prompt_hf_token(console)
            status = execute(args)
            if status:
                return status
        return 0

    return recoverable(batch, run, remember=True)


def run_interactive() -> int:
    from src.cli import execute
    from src.listing import resolve_listing_model

    console = Console()
    console.print(
        Panel(
            "Download, split, ship, and restore Hugging Face LLM weights "
            "via Docker Hub.",
            title="download-llm interactive",
        )
    )
    try:
        entries = history()
        if entries:
            console.print('0. New configuration')
            for index, batch in enumerate(entries, 1):
                console.print(f'{index}. {command(batch)}', markup=False, highlight=False)
            choice = Prompt.ask('Configuration', choices=[str(i) for i in range(len(entries) + 1)], default='0')
            if choice != '0':
                selected = entries[int(choice) - 1]
                if Confirm.ask('Run this saved configuration?', default=False):
                    return replay(console, selected)
                print(retry_message(selected), file=sys.stderr)
                return 0
        weights_dir = prompt_weights_dir(console)
        base_dir = Path(weights_dir)
        phases = prompt_phases(console)
        if phases == ["cleanup"]:
            return prompt_cleanup(console, weights_dir)
        if phases == ["transfer"]:
            return prompt_transfer(console, weights_dir)
        if phases == ["distribute"]:
            return prompt_distribution(console, weights_dir)
        if phases is None:
            selection = prompt_model_selection(
                console,
                False,
                base_dir,
                empty_action="list all",
                resolve_alias=resolve_listing_model,
            )
            output = prompt_output_format(console)
            argv = ['--list-models', '--output', output, '--model-weights-dir', weights_dir]
            for name in selection.values():
                argv.extend(['--model-name', name])
            return replay(console, [argv])
        hf_token: str | None = None
        if PHASE_PULL_LLM in phases:
            hf_token = prompt_hf_token(console)
        revision: str | None = None
        if PHASE_PULL_LLM in phases:
            revision = Prompt.ask("Revision", default="main").strip() or "main"
        namespace = DEFAULT_DOCKER_NAMESPACE
        if PHASE_PUSH_DOCKER in phases:
            namespace = (
                Prompt.ask("Docker namespace", default=DEFAULT_DOCKER_NAMESPACE).strip()
                or DEFAULT_DOCKER_NAMESPACE
            )
        prefix: str | None = None
        if PHASE_PULL_DOCKERHUB in phases or PHASE_RESTORE_LLM in phases:
            console.print(
                "Optional DOCKER_PULL_PREFIX for pull via a proxy registry "
                "instead of direct Docker Hub access. Empty to skip."
            )
            default_prefix = os.environ.get(DOCKER_PULL_PREFIX_ENV) or ""
            entered = Prompt.ask("Docker pull prefix", default=default_prefix).strip()
            prefix = entered or None
        links: list[str] = []
        models: list[str] = []
        if PHASE_PULL_LLM in phases:
            links = prompt_links(console)
        else:
            require_complete = (
                any(phase in phases for phase in (PHASE_PULL_DOCKERHUB, PHASE_RESTORE_LLM, PHASE_DELIVER_LLM))
            ) and PHASE_PUSH_DOCKER not in phases
            models = prompt_model_names(console, require_complete, base_dir)
        count = len(links) if links else len(models)
        max_part_size, max_docker_image_size = prompt_sizes(console, phases)
        keep_flags = prompt_keep_flags(console, phases)
        max_workers = None if phases == [PHASE_DELIVER_LLM] else prompt_execution_mode(console, count)
        summary_part_size = max_part_size if PHASE_PULL_LLM in phases else None
        summary_image_size = (
            max_docker_image_size
            if (PHASE_PULL_LLM in phases or PHASE_PUSH_DOCKER in phases)
            else None
        )
        show_summary(
            console,
            phases,
            links,
            models,
            revision,
            namespace if PHASE_PUSH_DOCKER in phases else None,
            prefix,
            max_workers,
            hf_token is not None,
            weights_dir,
            summary_part_size,
            summary_image_size,
            keep_flags,
        )
        args = build_args(
            phases,
            links,
            models,
            revision,
            namespace,
            prefix,
            max_workers,
            weights_dir,
            max_part_size,
            max_docker_image_size,
            keep_flags,
        )
        if PHASE_DELIVER_LLM in phases:
            args.ssh_host, args.destination_path, args.ssh_option = prompt_ssh_destination(console)
            args.keep_local = Confirm.ask("Keep verified files on this host?", default=False)
            console.print(f"Delivery: {args.ssh_host}:{args.destination_path}/<model>/ (one rsync worker)")
        args.interactive_plan = True
        return recoverable([phase_argv(args)], lambda: execute(args), remember=True)
    except (KeyboardInterrupt, EOFError):
        print(f'\nAborted by user. Reopen interactive: {detect_command_prefix()}', file=sys.stderr)
        return 1
    except (Exception, SystemExit):
        print(f'Reopen interactive: {detect_command_prefix()}', file=sys.stderr)
        raise


def preview_plan(plan: PhasePlan, args: argparse.Namespace) -> bool:
    from src.planning import TASK_LABELS, render_plan

    def limit(label: str, default: int) -> int:
        while True:
            value = Prompt.ask(label, default=str(default))
            if value.isdecimal() and int(value) > 0:
                return int(value)
            print("Enter a positive integer.")

    while True:
        render_plan(plan)
        choices = ["run", "edit", "cancel"] if plan.selected_task_limits() else ["run", "cancel"]
        action = Prompt.ask("Plan", choices=choices, default="run")
        if action != "edit":
            if action == 'cancel':
                sys.stderr.write(retry_hint.get().decode())
            return action == "run"
        workers = limit("Max active models", plan.requested_workers)
        limits = plan.limits | {
            kind: limit(TASK_LABELS[kind], current)
            for kind, current in plan.selected_task_limits().items()
        }
        plan.configure(workers, limits)
        args.max_workers = workers
        args.task_limit = list(plan.selected_task_limits().items())
        for model in plan.models:
            model.args.max_workers = workers
            model.args.task_limit = args.task_limit
        batch = [phase_argv(args)]
        history(batch)
        announce(batch)


def prompt_cleanup(console: Console, weights_dir: str) -> int:
    from src.cleanup import (
        CATEGORIES,
        apply_cleanup_batch,
        make_cleanup_plans,
        render_cleanup,
        resolve_cleanup_model,
    )

    try:
        models = prompt_model_selection(
            console,
            False,
            Path(weights_dir),
            empty_action="cancel",
            resolve_alias=resolve_cleanup_model,
        )
        if not models:
            print(f'Reopen interactive: {detect_command_prefix()}', file=sys.stderr)
            return 0
        plans = make_cleanup_plans(
            argparse.Namespace(
                model_names=list(models.values()),
                model_weights_dir=weights_dir,
                docker_pull_prefix=os.environ.get(DOCKER_PULL_PREFIX_ENV),
            )
        )
        batch = []
        for plan in plans:
            render_cleanup(plan)
            choices = {
                str(i): key for i, key in enumerate(CATEGORIES, 1) if plan.items[key].targets
            }
            if choices and (selected := _prompt_cleanup_categories(choices)):
                batch.append((plan, selected))
        if batch:
            console.print("Final cleanup preview (selected categories only):")
        for plan, selected in batch:
            render_cleanup(plan, selected)
        if not batch:
            print(f'Reopen interactive: {detect_command_prefix()}', file=sys.stderr)
            return 0
        commands = []
        for plan, selected in batch:
            argv = ['--cleanup', '--model-weights-dir', weights_dir, '--model-name', plan.directory.name,
                    '--delete', ','.join(sorted(selected)), '--yes']
            if plan.prefix:
                argv.extend(['--docker-pull-prefix', plan.prefix])
            commands.append(argv)
        return recoverable(commands, lambda: apply_cleanup_batch(
            batch, confirm=lambda: confirm_run(
                f"Remove the selected local data for {len(batch)} model(s)?",
                default=False,
            ),
        ), remember=True)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Cleanup failed: {exc}")
        print(f'Reopen interactive: {detect_command_prefix()}', file=sys.stderr)
        return 1


def _prompt_cleanup_categories(choices: dict[str, str]) -> set[str]:
    selected: set[str] = set()
    while True:
        for index, key in choices.items():
            print(f"  {index}. [{'x' if key in selected else ' '}] {key}")
        choice = Prompt.ask("Toggle number(s), or Enter to finish", default="").strip()
        if not choice:
            return selected
        toggles = dict.fromkeys(choice.replace(",", " ").split())
        if not toggles or any(number not in choices for number in toggles):
            print("Choose numbers from the available items.")
            continue
        selected.symmetric_difference_update(choices[number] for number in toggles)


def prompt_ssh_destination(console: Console) -> tuple[str, str, list[str]]:
    host = Prompt.ask("SSH host (username@hostname or config alias)").strip()
    destination = Prompt.ask("Absolute destination path on server").strip()
    console.print("No key file required if the server accepts passwords: OpenSSH will prompt after you start, if needed. Use BatchMode=yes to disable prompts.")
    options = []
    while True:
        option = Prompt.ask("SSH option (Key=Value, empty to finish)", default="").strip()
        if not option:
            break
        options.append(option)
    return host, destination, options


def prompt_distribution(console: Console, weights_dir: str) -> int:
    from src.cli import execute, parse_args

    models = prompt_model_names(console, False, Path(weights_dir))
    argv = ["--distribute", "--model-weights-dir", weights_dir]
    for name in models:
        argv.extend(["--model-name", name])
    source = Prompt.ask("Source SSH host (empty for local weights)", default="").strip()
    if source:
        root = Prompt.ask("Absolute source root containing model folders").strip()
        layout = Prompt.ask("Source layout", choices=["weights", "published"], default="weights")
        argv.extend(["--source-host", source, "--source-root", root, "--source-layout", layout])
    while True:
        host = Prompt.ask("Destination SSH host").strip()
        path = Prompt.ask("Absolute destination root").strip()
        argv.extend(["--to", host, path])
        if not Confirm.ask("Add another destination?", default=False):
            break
    if Confirm.ask("Delete the source payload after all destinations are verified?", default=False):
        argv.append("--delete-source")
    return recoverable([argv], lambda: execute(parse_args(argv)) if confirm_run("Start distribution?", default=True) else 0, remember=True)


def prompt_transfer(console: Console, weights_dir: str) -> int:
    from src.cli import execute, parse_args

    models = prompt_model_names(console, False, Path(weights_dir))
    host, destination, options = prompt_ssh_destination(console)
    workers = prompt_execution_mode(console, len(models))
    policy = Prompt.ask("Existing destination policy", choices=["ask", "merge"], default="ask")
    dry_run = Confirm.ask("Dry run only?", default=False)
    argv = ["--transfer-models", "--model-weights-dir", weights_dir,
            "--ssh-host", host, "--destination-path", destination,
            "--existing-destination", policy]
    for option in options:
        argv.extend(["--ssh-option", option])
    for name in models:
        argv.extend(["--model-name", name])
    if workers is not None:
        argv.extend(["--max-workers", str(workers)])
    if dry_run:
        argv.append("--dry-run")
    console.print(f"Transfer {', '.join(models)} to {host}:{destination}/<model>/")
    return recoverable([argv], lambda: execute(parse_args(argv)) if confirm_run("Start now?", default=True) else 0, remember=True)
