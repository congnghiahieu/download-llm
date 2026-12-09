from __future__ import annotations

import argparse
import json
import logging
import os
import sys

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
    VALID_PHASES,
)
from src.docker import ensure_docker_available
from src.execution import (
    build_retry_command,
    copy_args_for_model,
    detect_command_prefix,
    report_multi_failures,
    resolve_pull_targets,
    run_multi_models,
    run_parallel_models,
    run_phases_for_model,
    run_sequential_models,
)
from src.run_logging import log_file, logger, run_logging
from src.runtime import Runtime, current, maintain_sudo_ticket, select_runtime
from src.sizes import parse_size

__all__ = [
    "DOCKER_PHASES",
    "build_retry_command",
    "copy_args_for_model",
    "detect_command_prefix",
    "execute",
    "main",
    "parse_args",
    "report_multi_failures",
    "resolve_pull_targets",
    "run_multi_models",
    "run_parallel_models",
    "run_phases_for_model",
    "run_sequential_models",
    "validate_execution_prereqs",
]

DOCKER_PHASES = (PHASE_PUSH_DOCKER, PHASE_PULL_DOCKERHUB, PHASE_RESTORE_LLM)

DESCRIPTION = (
    "Download, split, ship, and restore Hugging Face LLM weights via Docker Hub."
)
DOCKER_PULL_PREFIX_HELP = (
    "Optional registry/path prefix for pull/create/rmi, "
    "for example docker.internal/proxy-cache"
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    from src.cleanup import CATEGORIES

    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--runtime", choices=("auto", "docker", "crictl"), default="auto", help="Receive runtime; auto prefers Docker. Publishing requires Docker.")
    parser.add_argument(
        "--phases",
        required=False,
        default=None,
        help=f"Comma-separated phases: {','.join(VALID_PHASES)}",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List models with 4-phase status and sizes; optionally filter by --model-name.",
    )
    parser.add_argument("--plan", action="store_true", help="Preview phase execution without writing data.")
    parser.add_argument("--accept-disk-peak-risk", action="store_true", help="Accept estimated temporary disk shortfalls; runtime checks still apply.")
    parser.add_argument(
        "--output",
        choices=("table", "json"),
        default=None,
        help="Output format for --list-models or --plan. Defaults to table.",
    )
    parser.add_argument(
        "--model-weights-dir",
        default=os.environ.get(MODEL_WEIGHTS_DIR_ENV, BASE_DIR.as_posix()),
        help=(
            "Weights folder holding one subfolder per model. "
            f"Defaults to env {MODEL_WEIGHTS_DIR_ENV} or {BASE_DIR.as_posix()}."
        ),
    )
    parser.add_argument(
        "--huggingface-link",
        dest="huggingface_links",
        action="append",
        default=None,
        help="Hugging Face model URL. Repeat the flag or comma-separate to select multiple models.",
    )
    parser.add_argument(
        "--model-name",
        dest="model_names",
        action="append",
        default=None,
        help="Model name or alias. Repeat the flag or comma-separate to select multiple models.",
    )
    parser.add_argument("--revision")
    parser.add_argument("--docker-namespace", default=DEFAULT_DOCKER_NAMESPACE)
    parser.add_argument(
        "--docker-pull-prefix",
        default=os.environ.get(DOCKER_PULL_PREFIX_ENV),
        help=DOCKER_PULL_PREFIX_HELP,
    )
    parser.add_argument("--max-part-size", default=DEFAULT_MAX_PART_SIZE)
    parser.add_argument(
        "--max-docker-image-size", default=DEFAULT_MAX_DOCKER_IMAGE_SIZE
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Max parallel model workers. Defaults to number of models. "
            "Use --max-workers 1 for sequential execution in input order."
        ),
    )
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument('--task-limit', nargs=2, action='append', metavar=('TASK', 'COUNT'), help='Override a phase plan task limit (repeatable).')
    parser.add_argument("--keep-parts", action="store_true")
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--prefetch-images", action="store_true",
                        help="Pull all images of each model before extracting any; use --keep-images to retain them afterward")
    parser.add_argument("--keep-extracted-parts", action="store_true")
    parser.add_argument("--keep-local", action="store_true", help="Keep restored files after deliver_llm verifies them remotely.")
    parser.add_argument("--transfer-models", action="store_true",
                        help="Transfer restored model payloads over SSH, independently of phases.")
    parser.add_argument("--distribute", action="store_true", help="Distribute completed model folders to one or more SSH destinations.")
    parser.add_argument("--to", action="append", nargs=2, metavar=("HOST", "ROOT"), help="Repeat for each distribution destination.")
    parser.add_argument("--source-host", help="SSH source host for distribution (default: local weights).")
    parser.add_argument("--source-root", help="Absolute source root on --source-host, containing model folders.")
    parser.add_argument("--source-layout", choices=("weights", "published"), help="Source layout under --source-root (default: weights).")
    parser.add_argument("--delete-source", action="store_true", help="Remove the source payload only after every destination is verified.")
    parser.add_argument("--ssh-host", help="SSH config alias or username@hostname. OpenSSH prompts on a terminal if needed.")
    parser.add_argument("--ssh-option", action="append", default=[],
                        help="Repeatable OpenSSH option, e.g. Port=2222 or ProxyJump=bastion. Use BatchMode=yes for no prompts.")
    parser.add_argument("--destination-path", help="Absolute destination root; model folders are added beneath it.")
    parser.add_argument("--existing-destination", choices=("ask", "merge"),
                        help="Non-empty model folders: ask (default) or explicitly allow merge.")
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove selected local data for one or more models in input order, independently of phases.",
    )
    parser.add_argument(
        "--delete",
        action="append",
        help=f"Cleanup categories for all selected models (repeatable or comma-separated): {','.join(CATEGORIES)}.",
    )
    parser.add_argument("--yes", action="store_true", help="Explicitly authorize the selected cleanup.")
    parser.add_argument("--dry-run", action="store_true", help="Preview cleanup or transfer without changing data.")
    args = parser.parse_args(argv)
    phases = [phase.strip() for phase in (args.phases or "").split(",") if phase.strip()]
    if args.runtime != "auto" and not phases:
        parser.error("--runtime applies only to phase execution or --plan")
    if args.runtime == "crictl" and PHASE_PUSH_DOCKER in phases:
        parser.error("push_docker requires Docker; crictl cannot build or push images")
    delivering = PHASE_DELIVER_LLM in phases
    if args.prefetch_images and not {PHASE_PULL_DOCKERHUB, PHASE_RESTORE_LLM}.issubset(phases):
        parser.error("--prefetch-images requires both pull_dockerhub and restore_llm")
    if args.task_limit:
        from src.planning import TASK_LABELS

        for task, count in args.task_limit:
            if not phases or task not in TASK_LABELS or not count.isascii() or not count.isdecimal() or int(count) < 1:
                parser.error(f'--task-limit requires phases, a task from {",".join(TASK_LABELS)}, and a positive count')

    if args.distribute:
        if args.phases is not None or args.transfer_models or args.list_models or args.plan or args.cleanup or args.huggingface_links:
            parser.error("--distribute is a standalone workflow for restored models")
        if not args.to:
            parser.error("--distribute requires at least one --to HOST ROOT")
        if bool(args.source_host) != bool(args.source_root) or (args.source_layout and not args.source_host):
            parser.error("specify --source-host and --source-root together for a remote source layout")
        args.source_layout = args.source_layout or "weights"
    elif args.to or args.source_host or args.source_root or args.source_layout or args.delete_source:
        parser.error("--to and source options require --distribute")

    if args.transfer_models:
        if args.phases or args.list_models or args.plan or args.cleanup:
            parser.error("--transfer-models cannot be combined with --phases, --list-models, --plan or --cleanup")
        if not args.ssh_host or not args.destination_path:
            parser.error("--transfer-models requires --ssh-host and --destination-path")
    elif delivering:
        if not args.ssh_host or not args.destination_path:
            parser.error("deliver_llm requires --ssh-host and --destination-path")
        if args.existing_destination:
            parser.error("deliver_llm never merges into an existing destination")
    elif (args.ssh_host or args.ssh_option or args.destination_path
          or args.existing_destination):
        parser.error("SSH and destination options require --transfer-models or deliver_llm")
    if args.keep_local and not delivering:
        parser.error("--keep-local requires deliver_llm")
    if args.dry_run and not (args.transfer_models or args.cleanup):
        parser.error("--dry-run requires --transfer-models or --cleanup")
    if args.accept_disk_peak_risk and not phases:
        parser.error("--accept-disk-peak-risk requires --phases")
    if args.cleanup and (args.phases is not None or args.list_models or args.plan or args.huggingface_links):
        parser.error("--cleanup is standalone; specify --model-name, not phases or Hugging Face links")
    if not args.cleanup and (args.delete is not None or args.yes):
        parser.error("--delete and --yes require --cleanup")
    args.existing_destination = args.existing_destination or "ask"

    if args.list_models and args.phases:
        parser.error("--list-models cannot be combined with --phases")
    if args.plan and (not args.phases or args.list_models):
        parser.error("--plan requires --phases and cannot be combined with --list-models")
    if not args.list_models and not args.phases and not args.transfer_models and not args.cleanup and not args.distribute:
        parser.error("--phases is required unless --list-models, --transfer-models or --cleanup is set")
    if args.output is not None and not (args.list_models or args.plan):
        parser.error("--output requires --list-models or --plan")
    if args.output is None:
        args.output = "table"
    invalid = [phase for phase in phases if phase not in VALID_PHASES]
    if invalid:
        parser.error(f"Invalid phases: {', '.join(invalid)}")
    if args.plan and not phases:
        parser.error("--plan requires at least one phase")
    args.phases = phases
    args.max_part_size_bytes = parse_size(args.max_part_size)
    args.max_docker_image_size_bytes = parse_size(args.max_docker_image_size)

    from src.state import get_huggingface_links, get_model_names, split_multi_values

    args.huggingface_links = get_huggingface_links(args)
    model_names = get_model_names(args)
    if args.list_models and args.model_names is not None and not model_names:
        parser.error("--model-name requires at least one model alias")
    args.model_names = model_names
    args.huggingface_link = (
        args.huggingface_links[0] if args.huggingface_links else None
    )
    args.model_name = args.model_names[0] if args.model_names else None
    if args.cleanup:
        if not args.model_names:
            parser.error("--cleanup requires at least one --model-name")
        args.delete = split_multi_values(args.delete)
        if set(args.delete) - set(CATEGORIES):
            parser.error(f"Invalid cleanup category; choose from {','.join(CATEGORIES)}")
        if not args.dry_run and not (args.yes and args.delete):
            parser.error("Cleanup requires explicit --delete categories and --yes (or use --dry-run)")
    if args.max_workers is not None and args.max_workers <= 0:
        parser.error("--max-workers must be a positive integer")
    return args


def validate_execution_prereqs(args: argparse.Namespace) -> None:
    requested = getattr(args, "runtime", "auto")
    publishing = PHASE_PUSH_DOCKER in args.phases
    if publishing and requested != "crictl":
        ensure_docker_available()
    elif any(phase in DOCKER_PHASES for phase in args.phases):
        current.set(select_runtime(requested, publishing, getattr(args, "interactive_plan", False)))


def execute(args: argparse.Namespace) -> int:
    token = current.set(Runtime())
    try:
        return _execute(args)
    finally:
        current.reset(token)


def _execute(args: argparse.Namespace) -> int:
    if getattr(args, "cleanup", False):
        from src.cleanup import run_cleanup

        return run_cleanup(args)
    if getattr(args, "list_models", False):
        from src.listing import run_list_models

        return run_list_models(args)
    if getattr(args, "plan", False):
        from src.planning import make_plan, render_plan

        if any(p in DOCKER_PHASES for p in args.phases):
            requested = getattr(args, "runtime", "auto")
            try:
                current.set(select_runtime(requested, PHASE_PUSH_DOCKER in args.phases, False, prompt_sudo=False))
            except RuntimeError:
                if requested != "auto":
                    raise
                # Offline previews can still estimate without a local image store.
        plan = make_plan(args)
        render_plan(plan, args.output)
        return int(bool(plan.preparation_errors))

    with run_logging():
        logger.info("Run started")
        try:
            status = _execute_work(args)
        except KeyboardInterrupt:
            logger.warning("Run interrupted")
            raise
        except Exception as exc:
            logger.error("Run failed (%s)", type(exc).__name__)
            log_file(logging.ERROR, "Run failure traceback", exc_info=True)
            raise
        logger.log(
            logging.INFO if status == 0 else logging.ERROR,
            "Run finished (exit=%d)",
            status,
        )
        return status


def _execute_work(args: argparse.Namespace) -> int:
    if getattr(args, "distribute", False):
        from src.distribution import run_distribution

        return run_distribution(args)
    if getattr(args, "transfer_models", False):
        from src.transfer import run_transfer

        return run_transfer(args)
    validate_execution_prereqs(args)
    with maintain_sudo_ticket():
        return _execute_pipeline(args)


def _execute_pipeline(args: argparse.Namespace) -> int:
    from src.pipeline import run_models
    from src.planning import DeliveryDiskForecast, make_plan, render_plan

    logger.info("Preparing execution plan and checking storage")
    plan = make_plan(args, allow_sudo=True)
    interactive = getattr(args, "interactive_plan", False)
    if interactive:
        from src.interactive import preview_plan

        if not preview_plan(plan, args):
            return 0
    else:
        render_plan(plan, to_stderr=True)
    log_file(logging.INFO, "Execution plan: %s", json.dumps(plan.output()))
    for role, storage in plan.storage.items():
        if storage.measurement_error:
            log_file(logging.INFO, "Storage measurement unavailable [role=%s, path=%s]: %s", role, storage.path, storage.measurement_error)
    authorized = plan.authorize_run(accept_peak_risk=getattr(args, "accept_disk_peak_risk", False))
    log_file(logging.INFO, "Execution authorized: %s", authorized)
    if not authorized:
        return 1
    if PHASE_PULL_LLM in args.phases and not interactive:
        from src.console import Console
        from src.interactive_prompts import prompt_hf_token

        prompt_hf_token(Console(stderr=True))
    if PHASE_DELIVER_LLM in args.phases:
        from src.delivery import DeliverySetupError

        forecast = DeliveryDiskForecast(plan) if PHASE_RESTORE_LLM in args.phases else None
        try:
            run_models(plan.models, plan.max_workers, plan.scheduler(), forecast)
        except DeliverySetupError as exc:
            logger.error("%s", exc)
            return 1
    else:
        run_models(plan.models, plan.max_workers, plan.scheduler())
    return int(bool(plan.preparation_errors))


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        from src.interactive import run_interactive

        return run_interactive()
    from src.run_history import recoverable

    try:
        args = parse_args(argv)
    except (ValueError, SystemExit) as exc:
        if not isinstance(exc, SystemExit) or exc.code:
            print(f"Correct the arguments or configure interactively: {detect_command_prefix()}", file=sys.stderr)
        raise
    effective = list(argv)
    if not any(s.split('=', 1)[0] == '--model-weights-dir' for s in argv):
        effective.extend(['--model-weights-dir', str(args.model_weights_dir)])
    if args.docker_pull_prefix is not None and not any(s.split('=', 1)[0] == '--docker-pull-prefix' for s in argv):
        effective.extend(['--docker-pull-prefix', args.docker_pull_prefix])
    return recoverable([effective], lambda: execute(args))
