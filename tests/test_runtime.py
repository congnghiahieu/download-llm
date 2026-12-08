from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from src import cri
from src.pipeline import run_models
from src.planning import make_plan
from src.runtime import Runtime, select_runtime
from src.state import load_state


class RuntimeTests(unittest.TestCase):
    def test_selection_prefers_docker_and_only_authenticates_selected_engine(self):
        def probe(runtime):
            if runtime.name == "docker":
                return ""
            return (
                "sudo: a password is required"
                if runtime.elevated
                else "permission denied"
            )

        with (
            patch("src.runtime._probe", side_effect=probe),
            patch("src.runtime.os.isatty", return_value=True),
            patch("src.runtime.shutil.which", return_value="/bin/sudo"),
            patch("src.runtime.subprocess.run") as sudo,
            patch("src.runtime.Prompt.ask", return_value="docker") as choose,
        ):
            self.assertEqual(select_runtime("auto", False, True), Runtime("docker"))
            choose.assert_called_once_with(
                "Container runtime", choices=["docker", "crictl"], default="docker"
            )
            sudo.assert_not_called()
        with (
            patch(
                "src.runtime._probe",
                side_effect=["permission denied", "sudo: a password is required", ""],
            ),
            patch("src.runtime.os.isatty", return_value=True),
            patch("src.runtime.shutil.which", return_value="sudo"),
            patch("src.runtime.subprocess.run") as sudo,
        ):
            self.assertTrue(select_runtime("crictl", False, False).elevated)
            sudo.assert_called_once_with(["sudo", "-v"], check=True)

    def test_cri_receive_verifies_model_and_removes_only_its_own_resources(self):
        payload = b"some weights"
        sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            state = main.make_initial_state(
                "model", "org/model", "main", "https://huggingface.co/org/model", 32, 32
            )
            state["raw"] = [
                {
                    "filename": "model.bin",
                    "downloaded": True,
                    "split": True,
                    "sha256": sha,
                    "size_bytes": len(payload),
                }
            ]
            state["parts"] = [
                {
                    "part_filename": "part",
                    "raw_filename": "model.bin",
                    "sha256": sha,
                    "size_bytes": len(payload),
                    "index": 1,
                }
            ]
            state["dockerfiles"] = [
                {
                    "tag": "org/model:part",
                    "label": "part",
                    "built": True,
                    "pushed": True,
                    "included_parts": ["part"],
                }
            ]
            main.save_state(model, state)
            cached = cri.full_reference(cri.ALPINE_IMAGE_NAME)
            images = {cached}
            calls = []
            sandbox = container = None
            config = {}

            def command(op, *args):
                nonlocal sandbox, container, config
                calls.append(op)
                if op == "images":
                    return json.dumps(
                        {"images": [{"id": tag, "repoTags": [tag]} for tag in images]}
                    )
                if op == "imagefsinfo":
                    return json.dumps(
                        {"imageFilesystems": [{"fsId": {"mountpoint": tmp}}]}
                    )
                if op == "runp":
                    sandbox = json.loads(Path(args[0]).read_text())["labels"][cri.LABEL]
                    return "sandbox-id"
                if op == "create":
                    config = json.loads(Path(args[1]).read_text())
                    container = config["labels"][cri.LABEL]
                    self.assertEqual(sandbox, container)
                    return "container-id"
                if op == "start":
                    out = Path(config["mounts"][0]["host_path"])
                    if config["image"]["image"] == cached:
                        (out / "probe").write_bytes(b"ok")
                    else:
                        (out / "part").write_bytes(payload)
                elif op == "inspect":
                    return json.dumps(
                        {"status": {"state": "CONTAINER_EXITED", "exitCode": 0}}
                    )
                elif op == "ps":
                    if "--label" not in args:
                        return '{"containers": []}'
                    self.assertIn(f"{cri.LABEL}={container}", args)
                    return "container-id"
                elif op == "pods":
                    self.assertIn(f"{cri.LABEL}={sandbox}", args)
                    return "sandbox-id"
                elif op == "rm":
                    container = None
                elif op == "rmp":
                    self.assertIsNone(container)
                    sandbox = None
                elif op == "pull":
                    self.assertIsNone(
                        sandbox, "preflight must finish before pulling model images"
                    )
                    images.add(args[0])
                elif op == "rmi":
                    images.remove(args[0])
                elif op != "stopp":
                    self.fail(op)
                return ""

            args = main.parse_args(
                [
                    "--phases",
                    "pull_dockerhub,restore_llm",
                    "--runtime",
                    "crictl",
                    "--model-name",
                    "model",
                    "--model-weights-dir",
                    tmp,
                ]
            )
            with (
                patch("src.cri.command", side_effect=command),
                patch("src.runtime._probe", return_value=""),
                patch("src.run_logging.LOG_PATH", root / "test.log"),
                patch("src.planning.WslStorageProbe.detect", return_value=None),
            ):
                self.assertEqual(main.execute(args), 0)
            self.assertEqual(
                (model / "extracted/restored/model.bin").read_bytes(), payload
            )
            self.assertTrue(main.phase_status(load_state(model))["restore_llm"])
            self.assertEqual(images, {cached})
            self.assertEqual(calls.count("rmp"), 2)
            self.assertFalse(list(model.rglob(".cri-*")))

    def test_cri_cleanup_failure_leaves_recoverable_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with (
                patch(
                    "src.cri.command",
                    side_effect=[
                        "pod-id",
                        RuntimeError("create denied"),
                        "",
                        "pod-id",
                        RuntimeError("stop denied"),
                    ],
                ),
                self.assertRaisesRegex(RuntimeError, "journal .*stop denied"),
                cri.staged(directory, "example", "true"),
            ):
                self.fail("create denied")
            (job,) = directory.rglob(".cri-*")
            with patch(
                "src.cri.command", side_effect=["", "pod-id", "", ""]
            ) as command:
                cri.recover(directory)
            self.assertIn(f"{cri.LABEL}={job.name[5:]}", command.call_args_list[1].args)
            self.assertFalse(job.exists())

    def test_cri_retains_shared_image_even_when_tool_pulled_it(self):
        with (
            patch(
                "src.cri.images",
                return_value=[{"id": "same", "repoTags": ["org/m:a", "org/m:b"]}],
            ),
            patch("src.cri.command") as command,
        ):
            self.assertFalse(cri.remove_owned("org/m:a", "same"))
            command.assert_not_called()

    def test_sigterm_checkpoints_download_without_starting_split(self):
        def download(repo, name, revision, dest):
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / name
            path.write_bytes(b"data")
            os.kill(os.getpid(), signal.SIGTERM)
            return path

        with tempfile.TemporaryDirectory() as tmp:
            args = main.parse_args(
                [
                    "--phases",
                    "pull_llm",
                    "--model-weights-dir",
                    tmp,
                    "--huggingface-link",
                    "https://huggingface.co/o/m",
                ]
            )
            with (
                patch(
                    "src.pipeline.model_snapshot",
                    return_value=("a" * 40, [("model.bin", 4)]),
                ),
                patch("src.pipeline.download_snapshot_file", side_effect=download),
                patch("src.planning.planning_cache_dir", return_value=None),
                patch("src.pipeline.split_raw_file") as split,
                self.assertRaises(SystemExit) as stop,
            ):
                plan = make_plan(args)
                run_models(plan.models, 1, plan.scheduler())
            self.assertEqual(stop.exception.code, 143)
            split.assert_not_called()
            self.assertTrue(load_state(Path(tmp) / "m")["raw"][0]["downloaded"])

    def test_foreground_interrupt_spares_active_command_and_second_interrupt_forces_exit(
        self,
    ):
        script = """
import subprocess, sys
from src.shutdown import runtime_process, shutdown
with shutdown.listen():
    with runtime_process([sys.executable, '-c', 'print(input(), flush=True)'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        print('ready', flush=True)
        input()
        print(child.communicate('checkpoint\\n')[0].strip(), flush=True)
        input()
"""
        with subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as process:
            assert process.stdout and process.stderr and process.stdin
            self.assertEqual(process.stdout.readline().strip(), "ready")
            os.killpg(process.pid, signal.SIGINT)
            self.assertIn("Stopping admissions", process.stderr.readline())
            process.stdin.write("\n")
            process.stdin.flush()
            self.assertEqual(process.stdout.readline().strip(), "checkpoint")
            os.killpg(process.pid, signal.SIGINT)
            self.assertEqual(process.wait(timeout=5), 130)
