from __future__ import annotations

import argparse
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import main
from src.huggingface import _hf_auth_headers
from src.interactive_prompts import prompt_hf_token


class MultiExecutionTests(unittest.TestCase):
    def test_hf_token_from_environment_skips_prompt(self) -> None:
        for value, expected in ((" primary-token ", "primary-token"), (" ", "legacy-token")):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"HF_TOKEN": value, "HUGGING_FACE_HUB_TOKEN": "legacy-token"}),
                patch("src.interactive_prompts.Prompt.ask") as ask,
            ):
                console = Mock()
                self.assertEqual(prompt_hf_token(console), expected)
                self.assertEqual(_hf_auth_headers(), {"Authorization": f"Bearer {expected}"})
                ask.assert_not_called()
                console.print.assert_not_called()

    def test_cli_prompts_for_missing_hf_token_only_with_terminal(self) -> None:
        for terminal, answer, expected in (
            (True, " test-token ", "test-token"),
            (True, "", None),
            (False, "unused", None),
        ):
            with (
                self.subTest(terminal=terminal, expected=expected),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, {}, clear=True),
                patch("sys.stdin.isatty", return_value=terminal),
                patch("src.run_logging.LOG_PATH", Path(tmp) / "download-llm.log"),
                patch("src.planning.make_plan") as make_plan,
                patch("src.planning.render_plan"),
                patch("src.pipeline.run_models") as run_models,
                patch("src.interactive_prompts.Prompt.ask", return_value=answer) as ask,
            ):
                make_plan.return_value.output.return_value = {}
                make_plan.return_value.storage = {}
                make_plan.return_value.preparation_errors = {}

                def check_token(*_args: object, expected_token: str | None = expected) -> None:
                    self.assertEqual(os.environ.get("HF_TOKEN"), expected_token)

                run_models.side_effect = check_token
                args = main.parse_args([
                    "--phases", "pull_llm", "--huggingface-link", "https://huggingface.co/Org/A",
                ])
                self.assertEqual(main.execute(args), 0)
                run_models.assert_called_once()
                if terminal:
                    ask.assert_called_once()
                    self.assertTrue(ask.call_args.kwargs["password"])
                else:
                    ask.assert_not_called()

    def _make_pull_item(self, name: str, link: str) -> argparse.Namespace:
        return argparse.Namespace(
            phases=["pull_llm"],
            model_name=name,
            model_names=[name],
            huggingface_link=link,
            huggingface_links=[link],
            revision="main",
            docker_namespace="ns",
            docker_pull_prefix=None,
            max_part_size="5GB",
            max_docker_image_size="5GB",
            keep_raw=False,
            keep_parts=False,
            keep_images=False,
            keep_extracted_parts=False,
        )

    def _make_restore_item(self, name: str) -> argparse.Namespace:
        return argparse.Namespace(
            phases=["pull_dockerhub"],
            model_name=name,
            model_names=[name],
            huggingface_link=None,
            huggingface_links=[],
            revision=None,
            docker_namespace="ns",
            docker_pull_prefix=None,
            max_part_size="5GB",
            max_docker_image_size="5GB",
            keep_raw=False,
            keep_parts=False,
            keep_images=False,
            keep_extracted_parts=False,
        )

    def test_sequential_multi_is_best_effort_with_retry_report(self) -> None:
        calls = []

        def fake_phase(args: argparse.Namespace) -> None:
            calls.append(args.model_name)
            if args.model_name == "A":
                raise ConnectionError("network down")

        work_items = [
            self._make_pull_item("A", "https://huggingface.co/Qwen/A"),
            self._make_pull_item("B", "https://huggingface.co/Org/B"),
        ]
        with (
            patch.dict(main.PHASE_HANDLERS, {"pull_llm": fake_phase}),
            self.assertRaises(RuntimeError) as ctx,
        ):
            main.run_sequential_models(work_items, argparse.Namespace(max_workers=1))
        self.assertIn("A", str(ctx.exception))
        self.assertEqual(calls, ["A", "B"])
        retry = main.build_retry_command(work_items[0])
        self.assertIn("https://huggingface.co/Qwen/A", retry)
        self.assertIn("--phases pull_llm", retry)

    def test_parallel_multi_reports_failed_model_with_retry(self) -> None:
        calls = []

        def fake_phase(args: argparse.Namespace) -> None:
            calls.append(args.model_name)
            if args.model_name == "B":
                raise TimeoutError("lost connection")

        work_items = [self._make_restore_item("A"), self._make_restore_item("B")]
        with (
            patch.dict(main.PHASE_HANDLERS, {"pull_dockerhub": fake_phase}),
            self.assertRaises(RuntimeError) as ctx,
        ):
            main.run_parallel_models(work_items, argparse.Namespace(max_workers=2))
        self.assertIn("B", str(ctx.exception))
        self.assertEqual(sorted(calls), ["A", "B"])

    def test_execute_fails_fast_when_docker_unavailable(self) -> None:
        args = argparse.Namespace(
            phases=["push_docker"],
            model_names=["Qwen3.6-27B"],
            model_name="Qwen3.6-27B",
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.run_logging.LOG_PATH", Path(tmp) / "download-llm.log"),
            patch(
                "src.cli.ensure_docker_available",
                side_effect=RuntimeError("Docker is not available"),
            ),
            patch.dict(main.PHASE_HANDLERS, {"push_docker": lambda a: None}),
            self.assertRaises(RuntimeError),
        ):
            main.execute(args)

    def test_execute_logs_parallel_phases_to_console_and_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "logs" / "download-llm.log"
            console = io.StringIO()
            args = main.parse_args([
                "--phases", "pull_llm", "--model-weights-dir", tmp,
                "--huggingface-link", "https://huggingface.co/Org/A,https://huggingface.co/Org/B",
            ])

            def download(repo: str, name: str, commit: str, directory: Path) -> Path:
                if repo.endswith("/B"):
                    raise RuntimeError("403 repository unavailable: https://example.test/file?secret=abc fake-token-123")
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / name
                path.write_bytes(b"a")
                return path

            with (
                patch("src.run_logging.LOG_PATH", log_path),
                patch("src.pipeline.model_snapshot", return_value=("a" * 40, [("file", 1)])),
                patch("src.pipeline.download_snapshot_file", side_effect=download),
                patch("src.planning.planning_cache_dir", return_value=None),
                patch("src.planning.WslStorageProbe.detect", return_value=None),
                patch.dict(os.environ, {"HF_TOKEN": "fake-token-123"}),
                redirect_stderr(console),
                self.assertRaises(RuntimeError),
            ):
                main.execute(args)
            log = log_path.read_text(encoding="utf-8")
            self.assertIn("Run started", console.getvalue())
            self.assertNotIn("Task failure details", console.getvalue())
            self.assertIn("Pipeline finished [model='A']", log)
            self.assertIn("Pipeline failed [model='B'] (RuntimeError)", log)
            self.assertIn("Run failed", log)
            self.assertIn("Traceback", log)
            self.assertIn("403 repository unavailable", log)
            self.assertIn("free_bytes", log)
            self.assertIn("Retry command [model='B']", log)
            self.assertNotIn("secret=abc", log)
            self.assertNotIn("fake-token-123", log)

    def test_detect_command_prefix_uses_uv_inside_venv(self) -> None:
        with (
            patch("sys.executable", "/repo/.venv/bin/python"),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(main.detect_command_prefix(), "uv run python main.py")
        with (
            patch.dict(os.environ, {"VIRTUAL_ENV": "/repo/.venv"}, clear=True),
            patch("sys.executable", "/usr/bin/python3"),
        ):
            self.assertEqual(main.detect_command_prefix(), "uv run python main.py")

    def test_detect_command_prefix_defaults_python3(self) -> None:
        with (
            patch("sys.executable", "/usr/bin/python3"),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(main.detect_command_prefix(), "python3 main.py")

    def test_retry_command_uses_detected_prefix(self) -> None:
        item = argparse.Namespace(
            phases=["pull_llm"],
            model_name=None,
            model_names=[],
            huggingface_link="https://huggingface.co/Qwen/A",
            huggingface_links=["https://huggingface.co/Qwen/A"],
            revision=None,
            docker_namespace=None,
            docker_pull_prefix=None,
            max_part_size=None,
            max_docker_image_size=None,
            model_weights_dir="model_weights",
        )
        with (
            patch("sys.executable", "/usr/bin/python3"),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertTrue(
                main.build_retry_command(item).startswith("python3 main.py")
            )


if __name__ == "__main__":
    unittest.main()
