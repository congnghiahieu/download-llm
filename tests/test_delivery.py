from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from src.cli import execute, parse_args
from src.delivery import DeliverySetupError, Receiver, file_stamp, run_with_retry
from src.delivery_remote import META, receive
from src.pipeline import run_models
from src.planning import DeliveryDiskForecast, _backlog_peak, make_plan
from src.scheduling import DISK_HEADROOM
from src.ssh import SSHConnection, SSHConnectionLost
from src.state import expected_restored_path, make_initial_state, save_state


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.weights = self.root / "weights"
        self.destination = self.root / "destination's space"
        self.connection = Mock(spec=SSHConnection, host="local", transport=["ssh"])
        self.connection.is_open.return_value = True
        connection = patch("src.pipeline.delivery_connection", return_value=nullcontext(self.connection))
        self.delivery_connection = connection.start()
        self.addCleanup(connection.stop)

    def manifest(self, model, files, *, staged=()):
        directory = self.weights / model
        directory.mkdir(parents=True)
        state = make_initial_state(
            model, f"o/{model}", "main", f"https://huggingface.co/o/{model}", 50, 50
        )
        for i, (name, content) in enumerate(files.items()):
            digest = hashlib.sha256(content).hexdigest()
            part = f"part-{i}"
            state["raw"].append(
                {
                    "filename": name,
                    "size_bytes": len(content),
                    "sha256": digest,
                    "downloaded": True,
                    "split": True,
                }
            )
            state["parts"].append(
                {
                    "part_filename": part,
                    "raw_filename": name,
                    "size_bytes": len(content),
                    "sha256": digest,
                    "index": 1,
                }
            )
            state["dockerfiles"].append(
                {
                    "tag": f"o/{model}:{i}",
                    "built": True,
                    "pushed": True,
                    "included_parts": [part],
                }
            )
            if name in staged:
                file = directory / expected_restored_path(name)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(content)
        save_state(directory, state)
        return directory

    def args(self, names="m", phases="deliver_llm", *extra):
        return parse_args(
            [
                "--phases",
                phases,
                "--model-name",
                names,
                "--model-weights-dir",
                str(self.weights),
                "--ssh-host",
                "local",
                "--destination-path",
                str(self.destination),
                *extra,
            ]
        )

    def distribute(self, roots, *options):
        from src.distribution import run_distribution

        argv = ["--distribute", "--model-name", "m", "--model-weights-dir", str(self.weights), *options]
        for index, root in enumerate(roots):
            argv.extend(["--to", f"dest{index}", str(root)])
        # Run both ends' actual Python programs and pipe their binary streams;
        # replace only the SSH transport, mapping all hosts to temporary folders.
        def session(host, _options):
            return nullcontext(Mock(host=host, transport=["sh", "-c", 'exec sh -c "$1"']))

        with patch("src.distribution.ssh_connection", side_effect=session):
            return run_distribution(parse_args(argv))

    def test_distribution_local_and_remote_many_destinations(self):
        files = {"nested/weights": bytes(range(256)) * 5000, "empty": b""}
        directory = self.manifest("m", files, staged=files)
        published = self.root / "published models"
        with self.assertLogs("download_llm", level="INFO") as logs:
            self.assertEqual(self.distribute([published, self.destination]), 0)
        output = "\n".join(logs.output)
        self.assertIn("Progress distribute [m -> dest0:", output)
        self.assertIn("Progress distribute [m -> dest1:", output)
        self.assertEqual(output.count("2/2 files (100.0%), 0 left; 1.28MB/1.28MB"), 2)
        self.assertEqual(output.count("payload verified, awaiting publication confirmation"), 2)
        self.assertEqual(output.count("Published and verified distribute [m ->"), 2)
        for milestone in ("Model 1/1: m", "Checking source SHA-256", "Destination 2/2",
                          "file 1/2 'nested/weights'", "Verified 2/2 files", "Verifying and publishing"):
            self.assertIn(milestone, output)
        for key, data in files.items():
            self.assertEqual((self.destination / "m" / key).read_bytes(), data)
            self.assertEqual((directory / expected_restored_path(key)).read_bytes(), data)
        options = ["--source-host", "A", "--source-layout", "published", "--source-root", str(published), "--delete-source"]
        # A destination aliasing the source must never authorize deletion.
        self.assertEqual(self.distribute([published], *options), 1)
        self.assertTrue((published / "m").is_dir())
        final = self.root / "final"
        self.assertEqual(self.distribute([self.destination, final], *options), 0)
        self.assertFalse((published / "m").exists())
        self.assertEqual((final / "m/nested/weights").read_bytes(), files["nested/weights"])

    def test_distribution_retains_source_on_failure_then_deletes_after_retry(self):
        directory = self.manifest("m", {"weights": b"abcd"}, staged=["weights"])
        conflict = self.root / "conflict"
        (conflict / "m").mkdir(parents=True)
        roots = [conflict, self.destination]
        options = ["--source-host", "A", "--source-root", str(self.weights), "--delete-source"]
        self.assertEqual(self.distribute(roots, *options), 1)
        source = directory / expected_restored_path("weights")
        self.assertTrue(source.is_file())
        self.assertEqual((self.destination / "m/weights").read_bytes(), b"abcd")
        (conflict / "m").rmdir()
        source.write_bytes(b"bad!")
        self.assertEqual(self.distribute(roots, *options), 1)
        self.assertFalse((conflict / "m").exists())
        source.write_bytes(b"abcd")
        self.assertEqual(self.distribute(roots, "--delete-source"), 0)
        self.assertFalse(source.parent.exists())
        self.assertTrue((directory / "state.json").exists())

    def test_distribution_recovers_lost_publish_ack_without_resending(self):
        self.manifest("m", {"weights": b"1234"}, staged=["weights"])
        other = self.root / "other"
        publish = Receiver.publish
        calls = []

        def lost_ack(receiver):
            calls.append(receiver.root)
            publish(receiver)
            if receiver.root == str(self.destination):
                raise ConnectionResetError("publish acknowledgement lost")

        with patch.object(Receiver, "publish", lost_ack), patch("src.network_retry.time.sleep"):
            self.assertEqual(self.distribute([self.destination, other], "--delete-source"), 0)
        self.assertEqual(calls, [str(self.destination), str(other)])
        self.assertEqual((self.destination / "m/weights").read_bytes(), b"1234")
        self.assertFalse((self.weights / "m" / expected_restored_path("weights")).exists())

    def run_delivery(self, args):
        with patch(
            "src.planning.docker_storage",
            side_effect=AssertionError("must not call Docker"),
        ):
            plan = make_plan(args)
            self.assertTrue(plan.authorize_run())
            run_models(plan.models, plan.max_workers, plan.scheduler())

    def test_slow_stream_reports_received_bytes_only_on_stderr(self):
        data = bytes(range(256)) * 8192
        manifest = json.dumps({"weights": [len(data), hashlib.sha256(data).hexdigest()]}).encode()
        stage = self.destination / "m.transferring"
        (stage / META).mkdir(parents=True)
        (stage / META / "manifest.json").write_bytes(manifest)
        with (
            patch("sys.stdin", io.TextIOWrapper(io.BytesIO(data))),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("src.delivery_remote.time.monotonic", side_effect=iter(range(0, 150, 16))),
        ):
            receive("stream", self.destination, "m", hashlib.sha256(manifest).hexdigest(), ["weights"])
        self.assertIn("1048576/2097152 bytes (50.0%)", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual((stage / "weights").read_bytes(), data)

    def test_plain_rename_resumes_publish_after_failure(self):
        payload = b"weights already verified on the receiver"
        manifest = json.dumps(
            {
                "weights.bin": [len(payload), hashlib.sha256(payload).hexdigest()],
            }
        ).encode()
        identity = hashlib.sha256(manifest).hexdigest()
        stage = self.destination / "m.transferring"
        final = self.destination / "m"
        (stage / META).mkdir(parents=True)
        (stage / META / "manifest.json").write_bytes(manifest)
        (stage / "weights.bin").write_bytes(payload)
        original = (stage / "weights.bin").stat()
        rename = os.rename
        fail_publish = True

        def rename_with_failure(source, target):
            if source == stage and target == final and fail_publish:
                raise PermissionError("publish temporarily denied")
            rename(source, target)

        def publish():
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(manifest))):
                receive("publish", self.destination, "m", identity, [])

        with patch("src.delivery_remote.os.rename", side_effect=rename_with_failure):
            with self.assertRaisesRegex(PermissionError, "publish temporarily denied"):
                publish()
            self.assertFalse(final.exists())
            self.assertEqual((stage / META / "manifest.json").read_bytes(), manifest)
            fail_publish = False
            publish()

        self.assertFalse(stage.exists())
        self.assertTrue(final.is_dir())
        self.assertFalse(final.is_symlink())
        self.assertFalse((final / META).exists())
        self.assertTrue(os.path.samestat(original, (final / "weights.bin").stat()))

    @unittest.skipUnless(shutil.which("rsync"), "real rsync required")
    def test_real_rsync_stages_and_resumes_then_publishes_without_clobbering(self):
        ssh = self.root / "ssh"
        ssh.write_text(
            '#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\ncase "$1" in\n'
            "  -o|-l|-p|-i) shift 2 ;;\n  -*) shift ;;\n  *) shift; break ;;\n"
            'esac\ndone\nexec /bin/sh -c "$*"\n'
        )
        ssh.chmod(0o700)
        a, b = "folder /a's file", "weights.bin"
        directory = self.manifest("m", {a: b"first", b: b"second"}, staged=[a])
        stage = self.destination / "m.transferring"
        final = self.destination / "m"
        with patch.dict(os.environ, {"PATH": f"{self.root}:{os.environ['PATH']}"}):
            with self.assertRaisesRegex(RuntimeError, r"1 file\(s\) not verified"):
                self.run_delivery(self.args())
            self.assertEqual((stage / a).read_bytes(), b"first")
            self.assertFalse((directory / expected_restored_path(a)).exists())
            self.assertFalse(final.exists())

            local = directory / expected_restored_path(b)
            local.write_bytes(b"wrong!")
            with self.assertRaisesRegex(RuntimeError, "failed SHA-256 verification"):
                self.run_delivery(self.args())
            self.assertEqual(local.read_bytes(), b"wrong!")
            self.assertFalse(final.exists())

            # Simulate an interrupted rsync with a partial already at the receiver.
            partial = (
                stage / META / (hashlib.sha256(b.encode()).hexdigest() + ".partial")
            )
            partial.write_bytes(b"sec")
            local.write_bytes(b"second")
            with self.assertLogs("download_llm", level="INFO") as logs:
                self.run_delivery(self.args("m", "deliver_llm", "--keep-local"))
            self.assertIn(
                "2/2 files (100.0%), 0 left, 1 already satisfied; 11B/11B",
                "\n".join(logs.output),
            )
            self.assertEqual((final / a).read_bytes(), b"first")
            self.assertEqual((final / b).read_bytes(), b"second")
            self.assertFalse((final / META).exists())
            self.assertIn("Published and verified deliver_llm [m ->", "\n".join(logs.output))
            self.assertFalse(stage.exists())
            self.assertTrue(local.exists())
            self.run_delivery(self.args())
            self.assertFalse(local.exists())

            with (
                patch("src.planning.docker_storage", return_value=self.root),
                patch("src.pipeline.run_docker") as docker,
            ):
                plan = make_plan(self.args("m", "restore_llm,deliver_llm"))
                run_models(plan.models, plan.max_workers, plan.scheduler())
            docker.assert_not_called()
            self.assertFalse(
                local.exists(), "combined resume reuses its verified receipts"
            )

            (final / b).write_bytes(b"wrong!")
            with self.assertRaisesRegex(RuntimeError, "does not match manifest"):
                self.run_delivery(self.args())
            self.assertEqual((final / b).read_bytes(), b"wrong!")

    def test_worker_chooses_largest_ready_file_across_models(self):
        self.manifest("m", {"small": b"a", "large": b"aaaa"}, staged=["small", "large"])
        self.manifest("other", {"largest": b"aaaaaa"}, staged=["largest"])
        with (
            patch.object(Receiver, "inspect", side_effect=lambda: (False, set())),
            patch.object(Receiver, "file", return_value=True) as copy,
            patch.object(Receiver, "publish") as publish,
        ):
            self.run_delivery(self.args("m,other", "deliver_llm", "--keep-local"))
            self.assertEqual(
                [call.args[1]["filename"] for call in copy.call_args_list],
                ["largest", "large", "small"],
            )
            self.assertEqual(publish.call_count, 2)

    def test_cli_requires_delivery_destination_and_scopes_keep_local(self):
        with (
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            parse_args(["--phases", "deliver_llm", "--model-name", "m"])
        with (
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            parse_args(["--phases", "restore_llm", "--keep-local"])

    def test_delivery_preflight_failure_prevents_model_work(self):
        self.manifest("m", {"weights.bin": b"weights"})
        args = self.args("m", "pull_dockerhub,restore_llm,deliver_llm")
        self.delivery_connection.side_effect = DeliverySetupError("Destination not writable")
        with (
            patch("src.planning.docker_storage", return_value=self.root),
            patch("src.pipeline.ModelPipeline.start") as start,
            patch("src.pipeline.run_docker") as docker,
            patch("src.cli.validate_execution_prereqs"),
            patch("src.planning.PhasePlan.authorize_run", return_value=True),
            self.assertLogs("download_llm", level="ERROR") as logs,
        ):
            self.assertEqual(execute(args), 1)
        self.assertIn("Destination not writable", "\n".join(logs.output))
        self.delivery_connection.assert_called_once()
        start.assert_not_called()
        docker.assert_not_called()

    def test_delivery_plan_does_not_connect(self):
        self.manifest("m", {"weights.bin": b"weights"})
        with patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(execute(self.args("m", "deliver_llm", "--plan")), 0)
        self.delivery_connection.assert_not_called()

    def test_preflight_network_outage_defers_then_reconnects(self):
        self.manifest("m", {"weights": b"ok"}, staged=["weights"])
        self.delivery_connection.side_effect = [*[ConnectionResetError()] * 4, nullcontext(self.connection)]
        with (
            patch("src.network_retry.time.sleep"),
            patch.object(Receiver, "inspect", return_value=(True, {"weights"})),
        ):
            self.run_delivery(self.args("m", "deliver_llm", "--keep-local"))
        self.assertEqual(self.delivery_connection.call_count, 5)

    def test_transfer_failure_does_not_stop_restore(self):
        directory = self.manifest("m", {"first": b"a", "second": b"bb"})
        delivery_started = Event()

        def failed_copy(*_args):
            delivery_started.set()
            raise SSHConnectionLost("link down; rerun to resume delivery")

        def pull(command):
            if command[1].endswith(":1"):
                self.assertTrue(
                    delivery_started.wait(5),
                    "first delivery starts before the next pull finishes",
                )

        def extract(_directory, entry, _prefix, *, target_dir):
            for part in entry["included_parts"]:
                (target_dir / part).write_bytes({"part-0": b"a", "part-1": b"bb"}[part])

        with (
            patch("src.planning.docker_storage", return_value=self.root),
            patch("src.pipeline.run_docker", side_effect=pull),
            patch("src.pipeline.extract_image_parts", side_effect=extract),
            patch("src.pipeline.remove_local_image"),
            patch.object(Receiver, "inspect", return_value=(False, set())),
            patch.object(Receiver, "file", side_effect=failed_copy) as send,
            patch("src.network_retry.time.sleep"),
            self.assertLogs("download_llm", level="INFO") as logs,
        ):
            plan = make_plan(self.args("m", "pull_dockerhub,restore_llm,deliver_llm"))
            with self.assertRaisesRegex(RuntimeError, "link down"):
                run_models(
                    plan.models,
                    plan.max_workers,
                    plan.scheduler(),
                    DeliveryDiskForecast(plan),
                )
        self.assertIn("Restore [m]: done (2/2 files)", "\n".join(logs.output))
        self.assertIn("Delivery [m]: incomplete", "\n".join(logs.output))
        self.assertEqual(send.call_count, 14, "4 initial attempts and 3 recovery rounds per file")
        self.assertEqual(
            (directory / expected_restored_path("first")).read_bytes(), b"a"
        )
        self.assertEqual(
            (directory / expected_restored_path("second")).read_bytes(), b"bb"
        )

    def test_disk_stops_restore_without_waiting_for_transfer(self):
        directory = self.manifest(
            "m", {"first": b"a", "second": b"bb"}, staged=["first"]
        )
        disk_reported = Event()

        def copy(path, *_args):
            self.assertTrue(
                disk_reported.wait(3),
                "disk admission must stop before transfer completes",
            )
            return file_stamp(path)

        def report(*args, **kwargs):
            if kwargs.get("blocked"):
                disk_reported.set()
            return forecast_report(*args, **kwargs)

        with (
            patch("src.planning.docker_storage", return_value=self.root),
            patch.object(Receiver, "inspect", return_value=(False, set())),
            patch.object(Receiver, "file", side_effect=copy),
            patch("src.scheduling.Storage.measure", return_value=(1, DISK_HEADROOM)),
            patch("src.pipeline.run_docker") as docker,
            self.assertLogs("download_llm", level="INFO") as logs,
        ):
            plan = make_plan(self.args("m", "restore_llm,deliver_llm"))
            self.assertTrue(plan.authorize_run())
            forecast = DeliveryDiskForecast(plan)
            forecast_report = forecast.report
            with (
                patch.object(forecast, "report", side_effect=report),
                self.assertRaisesRegex(RuntimeError, "disk budget"),
            ):
                run_models(plan.models, plan.max_workers, plan.scheduler(), forecast)
        self.assertIn("Restore remaining: 1 file(s)", "\n".join(logs.output))
        self.assertIn("Disk admission stopped", "\n".join(logs.output))
        self.assertFalse(
            (directory / expected_restored_path("first")).exists(),
            "verified staged file still drains",
        )
        self.assertFalse((directory / expected_restored_path("second")).exists())
        docker.assert_not_called()

    def test_retry_only_transient_network_failures(self):
        connection = subprocess.CalledProcessError(
            255, "ssh", stderr=b"Connection reset by peer"
        )
        auth = subprocess.CalledProcessError(
            255, "ssh", stderr=b"Permission denied (publickey)"
        )
        success = subprocess.CompletedProcess("ssh", 0, b"done", b"")
        with (
            patch("src.delivery.time.sleep"),
            patch(
                "src.delivery.subprocess.run",
                side_effect=[connection, connection, success],
            ) as run,
        ):
            self.assertEqual(run_with_retry(["ssh"], connection=self.connection), "done")
            self.assertEqual(run.call_count, 3)
        with patch("src.delivery.subprocess.run", side_effect=auth) as run:
            with self.assertRaisesRegex(RuntimeError, "Permission denied"):
                run_with_retry(["ssh"], connection=self.connection)
            run.assert_called_once()
        self.connection.is_open.return_value = False
        with patch("src.delivery.subprocess.run", side_effect=connection) as run:
            with self.assertRaisesRegex(SSHConnectionLost, "rerun to resume delivery"):
                run_with_retry(["ssh"], connection=self.connection)
            run.assert_called_once()

    def test_forecast_frees_only_a_whole_completed_file(self):
        self.assertEqual(_backlog_peak([(9, True), (2, True)], [], 1, 1), 11)
        self.assertEqual(_backlog_peak([(9, True), (12, True)], [], 1, 1), 12)
        self.assertEqual(_backlog_peak([(9, False), (12, False)], [], 1, 1), 21)
        self.assertEqual(_backlog_peak([(9, True)], [12], 1, 2), 0)
