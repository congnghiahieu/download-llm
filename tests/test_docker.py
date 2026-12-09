from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import main
from scripts import src_image
from src.docker import (
    build_isolated_image,
    docker_uses_containerd_store,
    push_image_digest,
)
from src.network_retry import attempt
from src.run_logging import run_logging
from src.scheduling import docker_storage


class DockerUtilsTests(unittest.TestCase):
    def test_lost_push_ack_reconciles_remote_config_before_repush(self):
        config = "sha256:" + "a" * 64
        digest = "sha256:" + "b" * 64
        manifest = {"Descriptor": {"digest": digest}, "SchemaV2Manifest": {"config": {"digest": config}}}
        with (
            patch("src.docker._run_docker_logged", side_effect=ConnectionResetError()) as push,
            patch("src.docker.subprocess.check_output", return_value=config),
            patch("src.docker.subprocess.run", return_value=subprocess.CompletedProcess([], 0, json.dumps(manifest))),
            patch("src.network_retry.pause"),
        ):
            self.assertEqual(attempt(lambda: push_image_digest("org/model:part1")), digest)
            push.assert_called_once()

    def test_pack_commit_failure_removes_container_and_preserves_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "part.bin"
            source.write_bytes(b"data")
            part = {"path": "part.bin", "part_filename": "part.bin", "size_bytes": 4}
            failure = subprocess.CalledProcessError(1, "docker commit")
            with (
                patch("src.docker.run_docker", side_effect=[None, None, failure, None]) as docker,
                self.assertRaises(subprocess.CalledProcessError),
            ):
                build_isolated_image(root, {"tag": "test/model:part"}, [part])
            commands = [call.args[0] for call in docker.call_args_list]
            self.assertEqual([cmd[0] for cmd in commands], ["create", "cp", "commit", "rm"])
            self.assertEqual(commands[-1][1], commands[0][2])
            self.assertEqual(list(root.iterdir()), [source])

    def test_containerd_store_requires_explicit_daemon_marker(self) -> None:
        with patch("src.docker.subprocess.check_output") as info:
            info.return_value = '[["driver-type", "io.containerd.snapshotter.v1"]]'
            self.assertTrue(docker_uses_containerd_store())
            for status in ('[["Backing Filesystem", "extfs"]]', "null", "invalid JSON"):
                info.return_value = status
                self.assertFalse(docker_uses_containerd_store())
            info.side_effect = subprocess.TimeoutExpired("docker info", 5)
            self.assertFalse(docker_uses_containerd_store())

    def test_docker_desktop_storage_is_not_treated_as_local_through_unix_socket(
        self,
    ) -> None:
        with (
            patch.dict(
                os.environ,
                {"DOCKER_HOST": "unix:///var/run/docker.sock", "DOCKER_CONTEXT": ""},
            ),
            patch(
                "src.scheduling._docker_output",
                return_value="Docker Desktop (containerized)\n/var/lib/docker",
            ),
        ):
            self.assertIsNone(docker_storage())

    def test_docker_output_and_exit_status_are_logged_and_remain_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "download-llm.log"
            docker = root / "docker"
            docker.write_text(
                "#!/bin/sh\nprintf 'layer retrying\\n'\n"
                "printf 'write /var/lib/docker: no space left on device\\n' >&2\nexit 1\n",
                encoding="utf-8",
            )
            docker.chmod(0o700)
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                patch("src.run_logging.LOG_PATH", log_path),
                patch.dict(
                    os.environ,
                    {"PATH": str(root) + os.pathsep + os.environ.get("PATH", "")},
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                run_logging(),
                self.assertRaises(subprocess.CalledProcessError) as failure,
            ):
                push_image_digest("test/image:part001")
            self.assertIn("layer retrying", stdout.getvalue())
            self.assertIn("no space left on device", stderr.getvalue())
            self.assertIn("no space left on device", failure.exception.stderr)
            log = log_path.read_text(encoding="utf-8")
            self.assertIn("layer retrying", log)
            self.assertIn("no space left on device", log)
            self.assertIn("exit=1", log)
            self.assertEqual(len(set(re.findall(r"command=([0-9a-f]+)", log))), 1)

    def test_confirm_unpushed_yes_all_and_no_all(self) -> None:
        with (
            patch("builtins.input", return_value="ya"),
            patch("sys.stderr", io.StringIO()),
        ):
            should_pull, decision = main.confirm_unpushed("repo/model:part0001", None)
        self.assertTrue(should_pull)
        self.assertEqual(decision, "yes_all")
        should_pull, decision = main.confirm_unpushed("repo/model:part0002", "no_all")
        self.assertFalse(should_pull)
        self.assertEqual(decision, "no_all")

    def test_join_docker_prefix(self) -> None:
        self.assertEqual(
            main.join_docker_prefix(
                "docker.internal/proxy-cache", "hieucien/model:part0001"
            ),
            "docker.internal/proxy-cache/hieucien/model:part0001",
        )
        self.assertEqual(
            main.join_docker_prefix(
                "docker.internal/proxy-cache/",
                "docker.internal/proxy-cache/hieucien/model:part0001",
            ),
            "docker.internal/proxy-cache/hieucien/model:part0001",
        )

    def test_docker_pull_tag_reuses_recorded_proxy_tag(self) -> None:
        entry = {
            "tag": "hieucien/model:part0001",
            "pull_tag": "docker.internal/proxy-cache/hieucien/model:part0001",
        }
        self.assertEqual(
            main.docker_pull_tag(entry),
            "docker.internal/proxy-cache/hieucien/model:part0001",
        )
        self.assertEqual(
            main.docker_pull_tag(entry, "docker.internal/proxy-cache"),
            "docker.internal/proxy-cache/hieucien/model:part0001",
        )

    def test_docker_pull_tag_overrides_recorded_registry(self) -> None:
        entry = {
            "tag": "hieucien/model:part0001",
            "pull_tag": "172.20.1.22/proxy-cache/hieucien/model:part0001",
        }
        self.assertEqual(
            main.docker_pull_tag(entry, "localhost:443/proxy-cache"),
            "localhost:443/proxy-cache/hieucien/model:part0001",
        )

    def test_src_image_tag_with_proxy_prefix(self) -> None:
        self.assertEqual(
            src_image.parse_image_tag(
                "docker.internal/proxy-cache/hieucien/download-llm-src:2026-06-03_17-22-20"
            ),
            "2026-06-03_17-22-20",
        )


if __name__ == "__main__":
    unittest.main()
