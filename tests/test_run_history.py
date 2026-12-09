from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.cli import main
from src.run_history import history, recoverable


class RunHistoryTests(unittest.TestCase):
    def test_failed_configuration_can_be_selected_after_restart(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.run_history.HISTORY", Path(tmp) / "runs.json"),
        ):
            argv = [
                "--list-models",
                "--model-weights-dir",
                "path with 'quotes'",
                "--model-name",
                "missing",
            ]
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertEqual(recoverable([argv], lambda: 1, remember=True), 1)
            lines = errors.getvalue().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(shlex.split(lines[-1])[-len(argv) :], argv)
            with (
                patch("src.interactive.Prompt.ask", return_value="1"),
                patch("src.interactive.Confirm.ask", return_value=True),
                patch("src.cli.execute", return_value=0) as execute,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main([]), 0)
            self.assertEqual(execute.call_args.args[0].model_weights_dir, argv[2])
            self.assertEqual(history(), [[argv]])

    def test_credentials_not_printed_or_saved(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.run_history.HISTORY", Path(tmp) / "runs.json"),
            patch.dict(os.environ, HF_TOKEN="secret-value"),
            redirect_stderr(io.StringIO()) as errors,
        ):
            recoverable([["--revision", "secret-value"]], lambda: 1, remember=True)
            self.assertNotIn("secret-value", errors.getvalue())
            self.assertEqual(history(), [])

    def test_concurrent_saves_preserve_distinct_configurations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("src.run_history.HISTORY", Path(tmp) / "runs.json"):
            batches = [[["--model-name", str(i)]] for i in range(30)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(history, batches))
            saved = history()
            self.assertCountEqual(saved, batches)
            self.assertEqual(history(saved[-1]), [saved[-1], *saved[:-1]])
            self.assertEqual(history([["--list-models"]]), [[["--list-models"]], saved[-1], *saved[:-2]])

    def test_invalid_json_is_reported_and_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.json"
            path.write_text("{", encoding="utf-8")
            with patch("src.run_history.HISTORY", path), redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(history([["--list-models"]]), [])
            self.assertIn(str(path), errors.getvalue())
            self.assertEqual(path.read_text(encoding="utf-8"), "{")

    def test_first_and_second_interrupt_report_before_exit(self) -> None:
        for count in (1, 2):
            script = f"""
import os, signal
from src.shutdown import shutdown
from src.run_history import recoverable
def run():
    with shutdown.listen():
        for _ in range({count}):
            os.kill(os.getpid(), signal.SIGINT)
    return 0
recoverable([['--list-models']], run)
"""
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(result.returncode, 130)
            self.assertIn(
                "--list-models", result.stderr.split("Stopping admissions;")[1]
            )
