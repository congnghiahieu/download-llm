from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from main import parse_args
from src.planner_capacity import ResourceCapacity
from src.planning import Estimate, PhasePlan, make_plan
from src.scheduling import DEFAULT_LIMITS, DISK_HEADROOM, Device, Scheduler, Storage
from src.wsl_storage import (
    DockerWslStorage,
    WindowsBackingStorage,
    WslStorageProbe,
    _registry_entries,
    _windows_path,
)


class FixedStorage(Storage):
    def __init__(self, device: Device, free: int) -> None:
        super().__init__(None)
        self.device = device
        self.free = free

    def measure(self) -> tuple[Device, int]:
        return self.device, self.free


class WslStorageTests(unittest.TestCase):
    def test_reuse_uses_windows_physical_allocation_and_guest_limit(self) -> None:
        with patch("src.wsl_storage._linux_path", return_value=Path("/mnt/c")):
            store = WindowsBackingStorage(Path("/mnt/c/test.vhdx"), _windows_path("C:\\test.vhdx"))
        store.guest_usage = lambda: (100, 800)
        for allocation, expected in [("700", 600), ("50", 0), ("1000", 800), ("invalid", None)]:
            with self.subTest(allocation=allocation), patch("src.wsl_storage._output", return_value=allocation):
                self.assertEqual(store.reusable_bytes(), expected)

    def test_host_growth_shares_each_vhdx_once_and_adds_direct_writes(self) -> None:
        estimate = Estimate({"weights": "ubuntu", "weights_host": "vhd1", "docker": "desktop",
                             "docker_host": "vhd2", "hf_cache": "C"})
        for role, amount in [("weights", 400), ("docker", 80), ("hf_cache", 15)]:
            estimate.step(role, amount, amount, temporary=False)
            estimate.keep(role, amount)
        volumes = {"C": {"roles": ["weights_host", "docker_host", "hf_cache"], "free_bytes": DISK_HEADROOM + 70}}
        plan = PhasePlan([Mock()], {}, [estimate], volumes, 1, backing={"C": {"vhd1": 600, "vhd2": 20}})
        plan.configure(1, DEFAULT_LIMITS)
        self.assertEqual(volumes["C"]["peak_additional_bytes"], 75)
        self.assertEqual(volumes["C"]["status"], "insufficient_final")
        self.assertFalse(plan.authorize_run(accept_peak_risk=True))

    def test_temporary_shortfall_requires_consent(self) -> None:
        plan = PhasePlan([], {}, [], {"guest": {"roles": ["weights"], "status": "insufficient_temporary"}}, 1)
        with patch("src.planning.confirm", return_value=False) as confirm:
            self.assertFalse(plan.authorize_run())
            confirm.assert_called_once()
        self.assertTrue(plan.authorize_run(accept_peak_risk=True))

    def test_scheduler_reserves_reuse_once_across_roles_and_remeasures(self) -> None:
        guest = FixedStorage(1, DISK_HEADROOM + 1000)
        host = FixedStorage(2, DISK_HEADROOM + 10)
        host.backing_key = "vhd:test"
        storage: dict[str, Storage] = {"weights": guest, "docker": guest, "weights_host": host, "docker_host": host}
        finish = Event()
        with (
            closing(Scheduler(DEFAULT_LIMITS, storage, overlap=True, unknown=set())) as scheduler,
            patch.object(host, "reusable_bytes", side_effect=[100, 100, 120]),
        ):
            try:
                self.assertIsNotNone(scheduler.submit("split", {"weights": 80}, finish.wait))
                self.assertIsNone(scheduler.submit("docker_build", {"docker": 40}, lambda: None))
                self.assertIsNotNone(scheduler.submit("docker_build", {"docker": 40}, lambda: None))
            finally:
                finish.set()

    def test_plan_chooses_docker_storage_from_active_daemon(self) -> None:
        cases = (
            ("Linux native", False, "Ubuntu 24.04 LTS", False),
            ("WSL native", True, "Ubuntu 24.04 LTS", False),
            ("WSL Docker Desktop", True, "Docker Desktop", True),
        )
        wsl = Mock(spec=WslStorageProbe)
        wsl.guest_host.return_value = FixedStorage("windows-ubuntu", 20 * DISK_HEADROOM)
        wsl.docker_host.return_value = FixedStorage("windows-desktop", 30 * DISK_HEADROOM)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                "os.environ",
                {"DOCKER_CONTEXT": "", "DOCKER_HOST": "unix:///var/run/docker.sock"},
            ),
            patch("src.scheduling._docker_output") as docker_info,
            patch.object(WslStorageProbe, "detect") as detect_wsl,
            patch.object(
                DockerWslStorage, "measure",
                return_value=("docker-wsl:1", 10 * DISK_HEADROOM),
            ),
            patch("src.pipeline.model_snapshot", return_value=("a" * 40, [("a.bin", 2)])),
            patch("src.planning.planning_cache_dir", return_value=None),
            patch("src.planning.docker_uses_containerd_store", return_value=False),
            patch(
                "src.planning.measure_resources",
                return_value=ResourceCapacity(2, 4 * DISK_HEADROOM),
            ),
        ):
            weights = Path(tmp).resolve()
            docker_root = weights / "custom-docker-root"
            docker_root.mkdir()
            args = parse_args([
                "--phases", "pull_llm,push_docker",
                "--model-weights-dir", str(weights),
                "--huggingface-link", "https://huggingface.co/o/m",
            ])
            for name, is_wsl, daemon_os, is_desktop in cases:
                with self.subTest(name=name):
                    docker_info.return_value = f"{daemon_os}\n{docker_root}"
                    detect_wsl.return_value = wsl if is_wsl else None
                    plan = make_plan(args)

                    self.assertEqual(plan.storage["docker"].path, docker_root)
                    filesystems = {
                        role: fs for fs in plan.output()["filesystems"] for role in fs["roles"]
                    }
                    self.assertIsNotNone(filesystems["docker"]["free_bytes"])
                    if is_desktop:
                        self.assertIsNot(filesystems["docker"], filesystems["weights"])
                        self.assertEqual(filesystems["docker"]["free_bytes"], 10 * DISK_HEADROOM)
                        self.assertIsNot(filesystems["docker_host"], filesystems["weights_host"])
                        self.assertEqual(filesystems["docker_host"]["free_bytes"], 30 * DISK_HEADROOM)
                    else:
                        self.assertIs(filesystems["docker"], filesystems["weights"])
                        if is_wsl:
                            self.assertIs(filesystems["docker_host"], filesystems["weights_host"])
                        else:
                            self.assertNotIn("docker_host", filesystems)

    def test_registry_keeps_distribution_and_backing_path_paired(self) -> None:
        entries = _registry_entries(
            "HKEY_CURRENT_USER\\Software\\Lxss\\{1}\n"
            "    DistributionName    REG_SZ    Ubuntu-24.04\n"
            "    BasePath    REG_SZ    D:\\WSL Images\\Ubuntu\n"
            "    VhdFileName    REG_SZ    ubuntu.vhdx\n"
            "HKEY_CURRENT_USER\\Software\\Lxss\\{2}\n"
            "    BasePath    REG_SZ    \\\\?\\C:\\Docker\\wsl\\main\n"
            "    DistributionName    REG_SZ    docker-desktop\n"
        )
        self.assertEqual(_windows_path(entries["ubuntu-24.04"]["BasePath"]).drive, "D:")
        self.assertEqual(entries["ubuntu-24.04"]["VhdFileName"], "ubuntu.vhdx")
        self.assertEqual(
            _windows_path(entries["docker-desktop"]["BasePath"]).drive, "C:"
        )

    def test_docker_guest_probe_has_distinct_device_and_reports_bytes(self) -> None:
        with patch(
            "src.wsl_storage._output",
            side_effect=["Ubuntu-24.04\ndocker-desktop", "2080 1000 852714008"],
        ) as output:
            storage = DockerWslStorage(Path("/var/lib/docker"))
            self.assertEqual(storage.measure(), ("docker-wsl:2080", 852714008 * 1024))
        self.assertEqual(output.call_args.args[-1], "/var/lib/docker")

    def test_unavailable_docker_guest_stays_unknown_without_starting_distro(
        self,
    ) -> None:
        with patch("src.wsl_storage._output", return_value="Ubuntu-24.04") as output:
            storage = DockerWslStorage(Path("/var/lib/docker"))
            self.assertIsNone(storage.measure())
        output.assert_called_once()
        self.assertIn("not running", str(storage.measurement_error))

    def test_configured_docker_disk_does_not_fall_back_to_old_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp)
            (settings / "settings-store.json").write_text(
                json.dumps({"dataFolder": {"value": r"D:\Docker Data"}}),
                encoding="utf-8",
            )
            with (
                patch.object(
                    WslStorageProbe,
                    "_entry",
                    return_value={"BasePath": r"C:\Docker\wsl\main"},
                ),
                patch("src.wsl_storage._output", return_value=r"C:\Profile"),
                patch(
                    "src.wsl_storage._linux_path",
                    side_effect=[settings, Path("/mnt/d/Docker Data")],
                ),
                patch(
                    "src.wsl_storage._vhd_storage",
                    side_effect=ValueError("disk missing"),
                ) as verify,
            ):
                backing = WslStorageProbe().docker_host()
            self.assertIn(
                Path("/mnt/d/Docker Data/disk/docker_data.vhdx"),
                verify.call_args.args[0],
            )
            self.assertEqual(verify.call_args.args[1].drive, "D:")
            self.assertIsNone(backing.measure())
            self.assertIn("disk missing", str(backing.measurement_error))

    def test_planner_combines_host_demand_without_merging_guest_volumes(self) -> None:
        volumes = {
            "ubuntu": {"roles": ["weights"], "free_bytes": DISK_HEADROOM + 100},
            "engine": {"roles": ["docker"], "free_bytes": DISK_HEADROOM + 100},
            "C": {
                "roles": ["weights_host", "docker_host"],
                "free_bytes": DISK_HEADROOM + 120,
            },
        }
        estimate = Estimate(
            {
                "weights": "ubuntu",
                "docker": "engine",
                "weights_host": "C",
                "docker_host": "C",
            }
        )
        for role in ("weights", "docker"):
            estimate.step(role, 70, 70, temporary=False)
            estimate.keep(role, 70)
        plan = PhasePlan([Mock()], {}, [estimate], volumes, 1)
        plan.configure(1, DEFAULT_LIMITS)
        self.assertEqual(volumes["C"]["final_additional_bytes"], 140)
        self.assertEqual(volumes["C"]["status"], "insufficient_final")
        self.assertEqual(volumes["ubuntu"]["status"], "fits")
        self.assertEqual(volumes["engine"]["status"], "fits")

    def test_scheduler_reserves_one_shared_host_budget_for_different_tasks(
        self,
    ) -> None:
        host = FixedStorage(10, DISK_HEADROOM + 100)
        storage: dict[str, Storage] = {
            "weights": FixedStorage(1, DISK_HEADROOM + 1000),
            "docker": FixedStorage("docker-wsl:1", DISK_HEADROOM + 1000),
            "weights_host": host,
            "docker_host": host,
        }
        finish = Event()
        with closing(
            Scheduler(DEFAULT_LIMITS, storage, overlap=True, unknown=set())
        ) as scheduler:
            try:
                first = scheduler.submit("hf_download", {"weights": 60}, finish.wait)
                self.assertIsNotNone(first)
                self.assertIsNone(
                    scheduler.submit("docker_build", {"docker": 50}, lambda: None)
                )
                self.assertEqual(scheduler.reserved[10], 60)
            finally:
                finish.set()

    def test_different_windows_drives_have_separate_runtime_budgets(self) -> None:
        storage: dict[str, Storage] = {
            "weights": FixedStorage(1, DISK_HEADROOM + 1000),
            "docker": FixedStorage("docker-wsl:1", DISK_HEADROOM + 1000),
            "weights_host": FixedStorage(10, DISK_HEADROOM + 100),
            "docker_host": FixedStorage(11, DISK_HEADROOM + 100),
        }
        finish = Event()
        with closing(
            Scheduler(DEFAULT_LIMITS, storage, overlap=True, unknown=set())
        ) as scheduler:
            try:
                self.assertIsNotNone(
                    scheduler.submit("hf_download", {"weights": 60}, finish.wait)
                )
                self.assertIsNotNone(
                    scheduler.submit("docker_build", {"docker": 50}, lambda: None)
                )
            finally:
                finish.set()
