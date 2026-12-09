from __future__ import annotations

import io
import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.cleanup import apply_cleanup, make_cleanup_plans
from src.cli import execute, parse_args
from src.console import Console
from src.huggingface import _hf_cache_paths, snapshot_cache_lock
from src.interactive import prompt_cleanup
from src.state import load_state, make_initial_state, model_lock, save_state


class CleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(root)
        stack.enter_context(patch('src.run_history.HISTORY', self.root / 'history.sqlite3'))
        self.model = self.root / "model"
        self.model.mkdir()
        self.repo = "org/model"
        self.commit = "a" * 40
        self.state = make_initial_state(
            "model", self.repo, "main", "https://huggingface.co/org/model", 2, 2
        )
        self.state["snapshot"] = {"commit": self.commit, "files": [["file.bin", 4]]}
        self.state["raw"] = [
            {"filename": "file.bin", "downloaded": True, "split": True}
        ]
        self.state["parts"] = [
            {"part_filename": "file-part0001.bin", "extracted": True}
        ]
        self.state["restore"] = [{"raw_filename": "file.bin", "restored": True}]
        save_state(self.model, self.state)
        self.logs, self.errors = io.StringIO(), io.StringIO()
        stack.enter_context(redirect_stdout(self.logs))
        stack.enter_context(redirect_stderr(self.errors))
        stack.enter_context(
            patch.dict(os.environ, {"DOWNLOAD_LLM_CACHE": str(self.root / "cache")})
        )

    def args(self, *extra: str):
        return parse_args(
            [
                "--cleanup",
                "--model-name",
                "model",
                "--model-weights-dir",
                str(self.root),
                *extra,
            ]
        )

    def add_model(self, name: str) -> Path:
        model = self.root / name
        state = make_initial_state(
            name, f"org/{name}", "main", f"https://huggingface.co/org/{name}", 2, 2
        )
        save_state(model, state)
        return model

    def write(self, name: str, data: bytes = b"1234", *, model: Path | None = None) -> Path:
        path = (model or self.model) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_cli_requires_exact_selection_and_yes(self) -> None:
        for flags in (
            ("--delete", "raw"),
            ("--yes",),
            ("--delete", "state", "--yes"),
            ("--delete", "dockerfiles", "--yes"),
            ("--phases", "pull_llm", "--dry-run"),
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.args(*flags)
        with self.assertRaises(SystemExit):
            parse_args(["--cleanup", "--dry-run"])

    def test_dry_run_measures_and_does_not_write(self) -> None:
        raw = self.write("raw/file.bin")
        state = (self.model / "state.json").read_bytes()
        self.assertEqual(execute(self.args("--delete", "raw", "--dry-run")), 0)
        self.assertIn("raw: 4B", self.logs.getvalue())
        self.assertIn(str(raw.parent), self.logs.getvalue())
        self.assertEqual(raw.read_bytes(), b"1234")
        self.assertEqual((self.model / "state.json").read_bytes(), state)
        self.assertFalse((self.model / ".pipeline.lock").exists())

    def test_cli_previews_and_cleans_multiple_models_in_input_order(self) -> None:
        other = self.add_model("other")
        raw_a = self.write("raw/file.bin")
        raw_b = self.write("raw/file.bin", model=other)
        part_b = self.write("parts/file.bin", model=other)
        selection = ("--model-name", "org/other,org/model", "--delete", "raw")
        self.assertEqual(execute(self.args(*selection, "--dry-run")), 0)
        self.assertEqual(
            [line for line in self.logs.getvalue().splitlines() if line.startswith("Local cleanup:")],
            [f"Local cleanup: {self.model}", f"Local cleanup: {other}"],
        )
        self.assertTrue(raw_a.is_file() and raw_b.is_file())
        self.assertFalse(any((model / ".pipeline.lock").exists() for model in (self.model, other)))

        self.assertEqual(execute(self.args(*selection, "--yes")), 0)
        self.assertFalse(raw_a.exists() or raw_b.exists())
        self.assertTrue(part_b.is_file())
        self.assertLess(self.logs.getvalue().index(f"Removed {raw_a.parent}"),
                        self.logs.getvalue().index(f"Removed {raw_b.parent}"))

    def test_cli_invalid_later_target_prevents_any_deletion(self) -> None:
        raw = self.write("raw/file.bin")
        other = self.add_model("other")
        (other / "raw").symlink_to(raw.parent, target_is_directory=True)
        for name, error in (("missing", "Invalid --model-name"), ("other", "Refusing symlink")):
            with self.subTest(name=name):
                args = self.args("--model-name", name, "--delete", "raw", "--yes")
                self.assertEqual(execute(args), 1)
                self.assertIn(error, self.errors.getvalue())
                self.assertTrue(raw.is_file())

    def test_runtime_failure_stops_later_models_and_reports_results(self) -> None:
        locked = self.add_model("locked")
        pending = self.add_model("pending")
        raw_a = self.write("raw/file.bin")
        raw_b = self.write("raw/file.bin", model=locked)
        raw_c = self.write("raw/file.bin", model=pending)
        args = self.args("--model-name", "locked,pending", "--delete", "raw", "--yes")
        with model_lock(locked):
            self.assertEqual(execute(args), 1)
        self.assertFalse(raw_a.exists())
        self.assertTrue(raw_b.is_file() and raw_c.is_file())
        self.assertIn("Cleanup completed: model", self.logs.getvalue())
        self.assertIn("Cleanup incomplete: locked", self.errors.getvalue())
        self.assertIn("Cleanup not attempted: pending", self.errors.getvalue())

    def test_artifact_selections_keep_state_dockerfiles_and_restore_independent(
        self,
    ) -> None:
        raw = self.write("raw/file.bin")
        part = self.write("parts/file-part0001.bin")
        extracted = self.write("extracted/parts/file-part0001.bin")
        restored = self.write("extracted/restored/file.bin")
        dockerfile = self.write("dockerfiles/Dockerfile.part0001")
        self.assertEqual(execute(self.args("--delete", "parts,extracted", "--yes")), 0)
        self.assertTrue(all(path.is_file() for path in (raw, restored, dockerfile)))
        self.assertFalse(part.exists())
        self.assertFalse(extracted.exists())
        state = load_state(self.model)
        self.assertTrue(state["parts"][0]["deleted"])
        self.assertFalse(state["parts"][0]["extracted"])
        self.assertTrue(state["restore"][0]["restored"])
        self.assertEqual(state["snapshot"]["commit"], self.commit)

    def test_active_pipeline_and_preview_changes_prevent_deletion(self) -> None:
        raw = self.write("raw/file.bin")
        args = self.args("--delete", "raw", "--yes")
        with model_lock(self.model):
            self.assertEqual(execute(args), 1)
            self.assertIn("owns this model directory", self.errors.getvalue())
        (preview,) = make_cleanup_plans(args)
        raw.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "changed since preview"):
            apply_cleanup(preview, {"raw"})
        self.assertEqual(raw.read_bytes(), b"changed")

    def test_cache_scope_includes_partial_and_local_hub_cache(self) -> None:
        raw = self.write("raw/file.bin")
        local = self.write("raw/.cache/huggingface/download/file.incomplete")
        blob, etag, partial, partial_etag = _hf_cache_paths(
            self.repo, self.commit, "file.bin"
        )
        cache_files = (blob, etag, partial, partial_etag)
        other, *_ = _hf_cache_paths(self.repo, "b" * 40, "file.bin")
        extra = blob.with_name("untracked.bin")
        for path in (*cache_files, other, extra):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"12")
        args = self.args("--delete", "hf-cache", "--yes")
        with snapshot_cache_lock(self.repo, self.commit, wait=True):
            self.assertEqual(execute(args), 1)
            self.assertTrue(partial.exists())
            self.assertTrue(local.exists())
        self.assertEqual(execute(args), 0)
        self.assertFalse(any(path.exists() for path in (*cache_files, local)))
        self.assertTrue(all(path.is_file() for path in (raw, other, extra)))

    def test_symlinked_directory_is_not_followed(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        payload = outside / "file.bin"
        payload.write_bytes(b"preserve")
        (self.model / "raw").symlink_to(outside, target_is_directory=True)
        self.assertEqual(execute(self.args("--delete", "raw", "--yes")), 1)
        self.assertTrue(payload.is_file())

    def test_shared_snapshot_cache_blocks_batch_before_deletion(self) -> None:
        other = self.add_model("other")
        state = load_state(other)
        state.update(repo_id=self.repo, snapshot=self.state["snapshot"])
        save_state(other, state)
        cache = _hf_cache_paths(self.repo, self.commit, "file.bin")[0]
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"12")
        raw = self.write("raw/file.bin")
        selection = ("--model-name", "other", "--delete", "raw,hf-cache")
        self.assertEqual(execute(self.args(*selection, "--dry-run")), 0)
        self.assertIn("Cleanup would be blocked:", self.errors.getvalue())
        self.assertIn("'model' and 'other' share HF cache path", self.errors.getvalue())
        self.assertTrue(cache.is_file() and raw.is_file())
        self.errors.truncate(0)
        self.errors.seek(0)
        self.assertEqual(execute(self.args(*selection, "--yes")), 1)
        self.assertIn("'model' and 'other' share HF cache path", self.errors.getvalue())
        self.assertTrue(cache.is_file() and raw.is_file())

    def test_shared_docker_image_blocks_batch_even_with_distinct_refs(self) -> None:
        other = self.add_model("other")
        for model in (self.model, other):
            state = load_state(model)
            state["dockerfiles"] = [{"tag": f"org/{model.name}:part0001"}]
            save_state(model, state)

        def docker(*command: str) -> subprocess.CompletedProcess[str]:
            self.assertEqual(command[:2], ("image", "inspect"))
            return subprocess.CompletedProcess(command, 0, "sha256:shared 500", "")

        with patch("src.cleanup._docker_local"), patch("src.cleanup._docker", side_effect=docker):
            args = self.args("--model-name", "other", "--delete", "images", "--yes")
            self.assertEqual(execute(args), 1)
        self.assertIn("'model' and 'other' share Docker image", self.errors.getvalue())

    def test_partial_failure_keeps_state_aligned_with_each_path(self) -> None:
        import shutil

        raw = self.write("raw/file.bin")
        part = self.write("parts/file-part0001.bin")
        rmtree = shutil.rmtree

        def remove(path: Path) -> None:
            if path.name == "parts":
                raise PermissionError("parts are read-only")
            rmtree(path)

        with patch("src.cleanup.shutil.rmtree", side_effect=remove):
            self.assertEqual(execute(self.args("--delete", "raw,parts", "--yes")), 1)
        state = load_state(self.model)
        self.assertFalse(raw.exists())
        self.assertTrue(state["raw"][0]["deleted"])
        self.assertTrue(part.exists())
        self.assertFalse(state["parts"][0]["deleted"])
        self.assertIn("parts are read-only", self.errors.getvalue())

    def test_image_cleanup_uses_only_confirmed_refs_and_keeps_publication(self) -> None:
        digest = "sha256:" + "c" * 64
        tag = "org/model:part0001"
        self.state["dockerfiles"] = [
            {"tag": tag, "digest": digest, "built": True, "pushed": True}
        ]
        self.state["publication"] = {"complete": True}
        save_state(self.model, self.state)
        removed = []

        def docker(*command: str) -> subprocess.CompletedProcess[str]:
            if command[0] == "context":
                return subprocess.CompletedProcess(
                    command, 0, "unix:///run/docker.sock", ""
                )
            if command[:2] == ("image", "inspect"):
                return (
                    subprocess.CompletedProcess(command, 0, "sha256:local 500", "")
                    if command[-1] == tag
                    else subprocess.CompletedProcess(
                        command, 1, "", "Error: No such image: absent"
                    )
                )
            self.assertEqual(command, ("image", "rm", "--no-prune", "--", tag))
            removed.append(command[-1])
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch.dict(os.environ, {"DOCKER_HOST": "", "DOCKER_CONTEXT": ""}),
            patch("src.cleanup._docker", side_effect=docker),
        ):
            self.assertEqual(execute(self.args("--delete", "images", "--yes")), 0)
        self.assertEqual(removed, [tag])
        result = load_state(self.model)
        self.assertTrue(result["dockerfiles"][0]["removed"])
        self.assertTrue(result["dockerfiles"][0]["pushed"])
        self.assertEqual(result["dockerfiles"][0]["digest"], digest)
        self.assertTrue(result["publication"]["complete"])

    def test_image_failure_is_reported_without_marking_image_removed(self) -> None:
        self.state["dockerfiles"] = [{"tag": "org/model:part0001", "built": True}]
        save_state(self.model, self.state)

        def docker(*command: str) -> subprocess.CompletedProcess[str]:
            if command[1] == "inspect":
                return subprocess.CompletedProcess(command, 0, "sha256:local 500", "")
            return subprocess.CompletedProcess(
                command, 1, "", "image is being used by a container"
            )

        with (
            patch("src.cleanup._docker_local"),
            patch("src.cleanup._docker", side_effect=docker),
        ):
            self.assertEqual(execute(self.args("--delete", "images", "--yes")), 1)
        self.assertIn("being used by a container", self.errors.getvalue())
        self.assertFalse(load_state(self.model)["dockerfiles"][0]["removed"])

    def test_interactive_selection_has_no_default(self) -> None:
        raw = self.write("raw/file.bin")
        part = self.write("parts/file-part0001.bin")
        with (
            patch("src.interactive.Prompt.ask", side_effect=["model", "", ""]),
            patch("src.interactive.Confirm.ask") as confirm,
        ):
            self.assertEqual(prompt_cleanup(Console(), str(self.root)), 0)
        confirm.assert_not_called()
        self.assertTrue(raw.exists())
        with (
            patch("src.interactive.Prompt.ask", side_effect=["model", "", "1", ""]),
            patch("src.interactive.Confirm.ask", return_value=True),
        ):
            self.assertEqual(prompt_cleanup(Console(), str(self.root)), 0)
        self.assertFalse(raw.exists())
        self.assertTrue(part.exists())

    def test_interactive_selects_categories_per_model_and_confirms_once(self) -> None:
        other = self.add_model("other")
        raw_a = self.write("raw/file.bin")
        part_a = self.write("parts/file.bin")
        raw_b = self.write("raw/file.bin", model=other)
        part_b = self.write("parts/file.bin", model=other)
        for approved in (False, True):
            with (
                patch("src.interactive.Prompt.ask", side_effect=["org/model,other", "model", "", "1", "", "2", ""]),
                patch("src.interactive.Confirm.ask", return_value=approved) as confirm,
            ):
                self.assertEqual(prompt_cleanup(Console(), str(self.root)), 0)
            confirm.assert_called_once()
            self.assertFalse(confirm.call_args.kwargs["default"])
            self.assertEqual(raw_a.exists(), not approved)
            self.assertEqual(part_b.exists(), not approved)
            self.assertTrue(part_a.is_file() and raw_b.is_file())
