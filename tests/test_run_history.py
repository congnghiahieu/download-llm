from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.cli import main
from src.run_history import history, recoverable


class RunHistoryTests(unittest.TestCase):
    def test_failed_configuration_can_be_selected_after_restart(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.run_history.HISTORY", Path(tmp) / "runs.db"),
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
            patch("src.run_history.HISTORY", Path(tmp) / "runs.db"),
            patch.dict(os.environ, HF_TOKEN="secret-value"),
            redirect_stderr(io.StringIO()) as errors,
        ):
            recoverable([["--revision", "secret-value"]], lambda: 1, remember=True)
            self.assertNotIn("secret-value", errors.getvalue())
            self.assertEqual(history(), [])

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
