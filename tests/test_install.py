import tempfile
import unittest
import json
import hashlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from rocm_stack_manager.core.detection import detect_target
from rocm_stack_manager.core.backup import BackupSnapshot
from rocm_stack_manager.core.install import InstallationError, apply_install, build_install_plan, dry_run_install
from rocm_stack_manager.core.planning import PlanningError, validate_plan_binding
from rocm_stack_manager.core.platforms import UnsupportedPlatformError


class InstallPlanTests(unittest.TestCase):
    def _target(self, root):
        (root / "ComfyUI").mkdir()
        (root / "ComfyUI" / "main.py").write_text("", encoding="utf-8")
        python = root / "python_env" / "python.exe"
        python.parent.mkdir()
        python.write_text("", encoding="utf-8")
        return detect_target(root)

    def _staged(self, root):
        artifacts = root / "staging" / "wheelhouse"
        artifacts.mkdir(parents=True)
        wheel = artifacts / "torch-2.12.0-cp312-cp312-win_amd64.whl"
        wheel.write_bytes(b"test-wheel")
        requirements = artifacts.parent / "requirements-hashed.txt"
        import hashlib
        requirements.write_text(
            f"torch==2.12.0 --hash=sha256:{hashlib.sha256(wheel.read_bytes()).hexdigest()}\n",
            encoding="utf-8",
        )
        manifest = artifacts.parent / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "requirements_sha256": hashlib.sha256(requirements.read_bytes()).hexdigest(),
                    "files": [{"filename": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}],
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(
            root=artifacts.parent,
            artifacts_path=artifacts,
            requirements_path=requirements,
            manifest_path=manifest,
            files=(
                {
                    "filename": wheel.name,
                    "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                },
            ),
            install_command=("--no-index", "--find-links", str(artifacts), "--require-hashes", "--requirement", str(requirements)),
        )

    def _core_backup(self, root):
        requirements = root / "backup.txt"
        requirements.write_text("torch==2.12.0\n", encoding="utf-8")
        path = root / "backup.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "requirements": ["torch==2.12.0"],
                    "requirements_path": requirements.name,
                    "requirements_sha256": hashlib.sha256(requirements.read_bytes()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        return BackupSnapshot(path, requirements, "", ("torch==2.12.0",))

    def _archive_stub(self, root):
        archive = root / "backup-archive"
        archive.mkdir()
        return SimpleNamespace(root=archive)

    def test_historical_wheels_create_warning_only_dry_run(self):
        candidate = {
            "id": "legacy:stable:7.2.1",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "resolver_status": "resolver_failed",
            "wheel_urls": ["https://example.test/torch.whl"],
            "distribution_family": "legacy",
        }
        with tempfile.TemporaryDirectory() as directory:
            result = dry_run_install(self._target(Path(directory)), candidate)

        self.assertFalse(result.applied)
        self.assertIn("--no-input", result.plan.command)
        self.assertIn("resolver evidence is failed", result.plan.warnings[0])
        self.assertTrue(any("fresh resolver" in warning for warning in result.plan.warnings))

    def test_current_candidate_uses_target_python_and_index(self):
        candidate = {
            "id": "therock:windows:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch==2.12.0"],
            "index_url": "https://repo.example.test/",
        }
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            plan = build_install_plan(target, candidate)

        self.assertEqual(plan.command[0], str(target.python_executable))
        self.assertIn("--index-url", plan.command)
        self.assertNotIn("--extra-index-url", plan.command)
        self.assertIn("torch==2.12.0", plan.command)

    def test_warns_when_torchaudio_is_not_included(self):
        candidate = {
            "id": "therock:windows:nightly:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch==2.14.0"],
            "index_url": "https://repo.example.test/",
        }

        with tempfile.TemporaryDirectory() as directory:
            result = dry_run_install(self._target(Path(directory)), candidate)

        self.assertTrue(any("torchaudio is not included" in warning for warning in result.plan.warnings))

    def test_does_not_warn_when_torchaudio_is_included(self):
        candidate = {
            "id": "legacy:windows:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "wheel_urls": ["https://example.test/torchaudio-2.9.1.whl"],
        }

        with tempfile.TemporaryDirectory() as directory:
            result = dry_run_install(self._target(Path(directory)), candidate)

        self.assertFalse(any("torchaudio is not included" in warning for warning in result.plan.warnings))

    def test_incompatible_candidate_is_rejected(self):
        candidate = {
            "id": "candidate",
            "artifact_available": True,
            "python_compatibility": "incompatible",
            "wheel_urls": ["https://example.test/torch.whl"],
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(InstallationError):
                build_install_plan(self._target(Path(directory)), candidate)

    def test_plan_records_target_and_candidate_binding(self):
        candidate = {
            "id": "therock:windows:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "gfx": "gfx1201",
            "package_specs": ["torch==2.12.0"],
        }
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            plan = build_install_plan(
                target,
                candidate,
                catalog_hash="a" * 64,
                adapter_id="comfyui",
            )

        self.assertEqual(plan.binding["target_root"], str(target.root))
        self.assertEqual(plan.binding["target_python"], str(target.python_executable))
        self.assertEqual(plan.binding["target_gfx"], "gfx1201")
        self.assertEqual(plan.binding["catalog_hash"], "a" * 64)
        self.assertEqual(plan.binding["adapter_id"], "comfyui")

    def test_apply_rejects_plan_for_different_target(self):
        candidate = {
            "id": "therock:windows:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "gfx": "gfx1201",
            "wheel_urls": ["https://example.test/torch.whl"],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a").mkdir()
            (root / "b").mkdir()
            target_a = self._target(root / "a")
            target_b = self._target(root / "b")
            plan = build_install_plan(target_a, candidate, adapter_id="comfyui")
            backup = BackupSnapshot(root / "backup.json", root / "requirements.txt", "", ())

            with self.assertRaises(PlanningError):
                apply_install(target_b, candidate, backup, plan=plan)

    def test_plan_rejects_changed_catalog_binding(self):
        candidate = {
            "id": "therock:windows:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "gfx": "gfx1201",
            "package_specs": ["torch==2.12.0"],
        }
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            plan = build_install_plan(target, candidate, catalog_hash="a" * 64)

            with self.assertRaises(PlanningError):
                validate_plan_binding(plan, target, candidate, catalog_hash="b" * 64)

    def test_apply_rejects_cross_platform_candidate(self):
        candidate = {
            "id": "therock:linux:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "platform": "linux",
            "gfx": "gfx1201",
            "package_specs": ["torch==2.12.0"],
        }
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            backup = BackupSnapshot(Path(directory) / "backup.json", Path(directory) / "requirements.txt", "", ())

            with self.assertRaises(InstallationError):
                apply_install(target, candidate, backup)

    def test_apply_rejects_unsupported_host_platform(self):
        candidate = {
            "id": "therock:windows:stable:gfx1201",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "platform": "windows",
            "gfx": "gfx1201",
            "package_specs": ["torch==2.12.0"],
        }
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            backup = BackupSnapshot(Path(directory) / "backup.json", Path(directory) / "requirements.txt", "", ())
            with patch(
                "rocm_stack_manager.core.install.require_supported_host_platform",
                side_effect=UnsupportedPlatformError("unsupported host platform"),
            ):
                with self.assertRaisesRegex(InstallationError, "unsupported host platform"):
                    apply_install(target, candidate, backup)

    def test_resolver_failure_blocks_cleanup_and_install(self):
        candidate = {
            "id": "candidate",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "wheel_urls": ["https://example.test/torch.whl"],
        }
        failed = type("Resolver", (), {"status": "resolver_failed", "binding": {}})()
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            backup = BackupSnapshot(Path(directory) / "backup.json", Path(directory) / "requirements.txt", "", ())
            with patch("rocm_stack_manager.core.install.collect_inventory") as inventory:
                with patch("rocm_stack_manager.core.install.subprocess.run") as run:
                    with self.assertRaisesRegex(InstallationError, "fresh target-bound resolver"):
                        apply_install(
                            target,
                            candidate,
                            backup,
                            resolver_result=failed,
                        )
            inventory.assert_not_called()
            run.assert_not_called()

    def test_artifact_only_candidate_is_rejected(self):
        candidate = {
            "id": "therock:nightly:10.1.0:artifact-only",
            "artifact_available": True,
            "candidate_kind": "artifact_only",
            "python_compatibility": "compatible",
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(InstallationError):
                build_install_plan(self._target(Path(directory)), candidate)

    def test_apply_requires_artifact_evidence_even_with_unverified_policy(self):
        candidate = {
            "id": "candidate",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch==2.12.0"],
            "index_url": "https://repo.example/simple/",
        }
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            with patch("rocm_stack_manager.core.install.create_backup") as create:
                with self.assertRaisesRegex(InstallationError, "no artifact identities"):
                    apply_install(
                        target, candidate, allow_unverified=True,
                        resolver_runner=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
                    )
            create.assert_not_called()

    def test_apply_removes_stale_managed_packages_before_install(self):
        candidate = {
            "id": "legacy:stable:7.2.1",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "wheel_urls": [
                "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz",
                "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
            ],
        }
        completed = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        inventory = type(
            "Inventory",
            (),
            {
                "status": "detected",
                "packages": (
                    {"name": "rocm", "version": "10.1.0"},
                    {"name": "torch", "version": "2.14.0"},
                    {"name": "amd-torch-device-gfx1201", "version": "2.14.0"},
                ),
            },
        )()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            backup = self._core_backup(root)
            from rocm_stack_manager.core.install import read_owned_packages, write_ownership_document

            write_ownership_document(
                target,
                {
                    "packages": {
                        "rocm": {"version": "10.1.0", "record_sha256": "1" * 64},
                        "torch": {"version": "2.14.0", "record_sha256": "2" * 64},
                        "amd-torch-device-gfx1201": {"version": "2.14.0", "record_sha256": "3" * 64},
                    },
                    "staged_artifacts": {},
                },
            )
            installed_records = {
                "rocm": {"version": "10.1.0", "record_sha256": "1" * 64, "direct_url": None},
                "torch": {"version": "2.14.0", "record_sha256": "2" * 64, "direct_url": None},
                "amd-torch-device-gfx1201": {"version": "2.14.0", "record_sha256": "3" * 64, "direct_url": None},
            }
            with patch("rocm_stack_manager.core.install.probe_installed_package_records", return_value=installed_records):
                with patch("rocm_stack_manager.core.install.collect_inventory", return_value=inventory):
                    with patch("rocm_stack_manager.core.install.stage_candidate", return_value=self._staged(root)):
                        with patch(
                            "rocm_stack_manager.core.install.stage_backup_wheelhouse",
                            return_value=self._archive_stub(root),
                        ):
                            with patch(
                                "rocm_stack_manager.core.install.attach_wheelhouse",
                                return_value=backup,
                            ):
                                with patch("rocm_stack_manager.core.install.subprocess.run", return_value=completed) as run:
                                    result = apply_install(target, candidate, backup)

            owned_after = read_owned_packages(target)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(run.call_args_list[0].args[0][3], "install")
        self.assertIn("--dry-run", run.call_args_list[0].args[0])
        self.assertEqual(run.call_args_list[1].args[0][3], "uninstall")
        self.assertIn("amd-torch-device-gfx1201", run.call_args_list[1].args[0])
        self.assertEqual(run.call_args_list[2].args[0][3], "install")
        self.assertIn("Removed stale packages", result.output)
        self.assertEqual(owned_after, {"rocm", "torch"})

    def test_apply_does_not_remove_unowned_packages_without_ownership_history(self):
        from rocm_stack_manager.core.install import read_owned_packages

        candidate = {
            "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch[device-gfx1100]==2.15.0+rocm10.2.0"],
            "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
        }
        completed = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        inventory = type(
            "Inventory",
            (),
            {
                "status": "detected",
                "packages": ({"name": "amd-torch-device-gfx1201", "version": "2.14.0"},),
            },
        )()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            backup = self._core_backup(root)
            with patch("rocm_stack_manager.core.install.collect_inventory", return_value=inventory):
                with patch("rocm_stack_manager.core.install.stage_candidate", return_value=self._staged(root)):
                    with patch("rocm_stack_manager.core.install.stage_backup_wheelhouse", return_value=self._archive_stub(root)):
                        with patch("rocm_stack_manager.core.install.attach_wheelhouse", side_effect=lambda snapshot, _: snapshot):
                            with patch("rocm_stack_manager.core.install.subprocess.run", return_value=completed) as run:
                                result = apply_install(target, candidate, backup)
            owned_after = read_owned_packages(target)

        self.assertEqual(result.returncode, 0)
        # Only resolver dry-run + install; NO uninstall of unowned package!
        self.assertEqual(len(run.call_args_list), 2)
        self.assertEqual(owned_after, {"torch"})

    def test_apply_failure_without_stale_packages_triggers_rollback_and_preserves_ownership(self):
        from rocm_stack_manager.core.install import read_owned_packages, write_ownership_document

        candidate = {
            "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch[device-gfx1100]==2.15.0+rocm10.2.0"],
            "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
        }
        resolver_ok = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        install_fail = type("Completed", (), {"returncode": 1, "stdout": "", "stderr": "boom"})()
        restore_ok = type("Completed", (), {"returncode": 0, "stdout": "restored", "stderr": ""})()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            backup = self._core_backup(root)
            write_ownership_document(
                target,
                {
                    "packages": {
                        "rocm": {"version": "10.2.0", "record_sha256": "1" * 64},
                        "torch": {"version": "2.15.0", "record_sha256": "2" * 64},
                        "rocm-bootstrap": {"version": "0.3.0", "record_sha256": "3" * 64},
                    },
                    "staged_artifacts": {},
                },
            )
            installed_records = {
                "rocm": {"version": "10.2.0", "record_sha256": "1" * 64, "direct_url": None},
                "torch": {"version": "2.15.0", "record_sha256": "2" * 64, "direct_url": None},
                "rocm-bootstrap": {"version": "0.3.0", "record_sha256": "3" * 64, "direct_url": None},
            }
            with patch("rocm_stack_manager.core.install.probe_installed_package_records", return_value=installed_records):
                with patch("rocm_stack_manager.core.install.collect_inventory", return_value=type("Inv", (), {"status": "detected", "packages": ()})()):
                    with patch("rocm_stack_manager.core.install.stage_candidate", return_value=self._staged(root)):
                        with patch("rocm_stack_manager.core.install.stage_backup_wheelhouse", return_value=self._archive_stub(root)):
                            with patch("rocm_stack_manager.core.install.attach_wheelhouse", side_effect=lambda snapshot, _: snapshot):
                                with patch("rocm_stack_manager.core.install.subprocess.run", side_effect=[resolver_ok, install_fail, restore_ok]) as run:
                                    result = apply_install(target, candidate, backup)
            owned_after = read_owned_packages(target)

        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(run.call_args_list), 3)
        self.assertIn("--force-reinstall", run.call_args_list[2].args[0])
        self.assertIn("Automatic rollback status: returncode=0", result.output)
        self.assertEqual(owned_after, {"rocm", "torch", "rocm-bootstrap"})

    def test_apply_failure_after_stale_uninstall_triggers_automatic_rollback(self):
        from rocm_stack_manager.core.install import revalidate_owned_document, write_ownership_document

        candidate = {
            "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch[device-gfx1100]==2.15.0+rocm10.2.0"],
            "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
        }
        resolver_ok = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        uninstall_ok = type("Completed", (), {"returncode": 0, "stdout": "uninstalled", "stderr": ""})()
        install_fail = type("Completed", (), {"returncode": 1, "stdout": "", "stderr": "install boom"})()
        restore_ok = type("Completed", (), {"returncode": 0, "stdout": "restored", "stderr": ""})()
        inventory = type(
            "Inv",
            (),
            {"status": "detected", "packages": ({"name": "rocm-bootstrap", "version": "0.3.0"},)},
        )()
        installed_records = {
            "rocm-bootstrap": {"version": "0.3.0", "record_sha256": "a" * 64, "direct_url": None},
        }
        restored_records = {
            "rocm-bootstrap": {**installed_records["rocm-bootstrap"], "record_sha256": "b" * 64}
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            backup = self._core_backup(root)
            write_ownership_document(
                target,
                {"packages": {"rocm-bootstrap": {"version": "0.3.0", "record_sha256": "a" * 64}}, "staged_artifacts": {}},
            )
            with patch("rocm_stack_manager.core.install.probe_installed_package_records", side_effect=[installed_records, restored_records]):
                with patch("rocm_stack_manager.core.install.collect_inventory", return_value=inventory):
                    with patch("rocm_stack_manager.core.install.stage_candidate", return_value=self._staged(root)):
                        with patch("rocm_stack_manager.core.install.stage_backup_wheelhouse", return_value=self._archive_stub(root)):
                            with patch("rocm_stack_manager.core.install.attach_wheelhouse", side_effect=lambda snapshot, _: snapshot):
                                with patch(
                                    "rocm_stack_manager.core.install.subprocess.run",
                                    side_effect=[resolver_ok, uninstall_ok, install_fail, restore_ok],
                                ) as run:
                                    result = apply_install(target, candidate, backup)
            owned_after = revalidate_owned_document(target, installed_records=restored_records)["packages"]

        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(run.call_args_list), 4)
        self.assertEqual(run.call_args_list[1].args[0][3], "uninstall")
        self.assertIn("--force-reinstall", run.call_args_list[3].args[0])
        self.assertIn("Automatic rollback status: returncode=0", result.output)
        self.assertEqual(set(owned_after), {"rocm-bootstrap"})
        self.assertEqual(owned_after["rocm-bootstrap"]["record_sha256"], "b" * 64)

    def test_stale_cleanup_failure_triggers_rollback_and_failed_rollback_does_not_overwrite_ownership(self):
        from rocm_stack_manager.core.install import ownership_manifest_path, write_ownership_document

        candidate = {
            "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100",
            "artifact_available": True,
            "python_compatibility": "compatible",
            "package_specs": ["torch[device-gfx1100]==2.15.0+rocm10.2.0"],
            "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
        }
        resolver_ok = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        uninstall_fail = type("Completed", (), {"returncode": 1, "stdout": "", "stderr": "uninstall boom"})()
        restore_fail = type("Completed", (), {"returncode": 1, "stdout": "", "stderr": "restore boom"})()
        inventory = type(
            "Inv",
            (),
            {"status": "detected", "packages": ({"name": "rocm-bootstrap", "version": "0.3.0"},)},
        )()
        installed_records = {
            "rocm-bootstrap": {"version": "0.3.0", "record_sha256": "a" * 64, "direct_url": None},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            backup = self._core_backup(root)
            write_ownership_document(
                target,
                {"packages": {"rocm-bootstrap": {"version": "0.3.0", "record_sha256": "a" * 64}}, "staged_artifacts": {}},
                candidate_id="original-candidate",
            )
            before_text = ownership_manifest_path(target).read_text(encoding="utf-8")
            with patch("rocm_stack_manager.core.install.probe_installed_package_records", return_value=installed_records):
                with patch("rocm_stack_manager.core.install.collect_inventory", return_value=inventory):
                    with patch("rocm_stack_manager.core.install.stage_candidate", return_value=self._staged(root)):
                        with patch("rocm_stack_manager.core.install.stage_backup_wheelhouse", return_value=self._archive_stub(root)):
                            with patch("rocm_stack_manager.core.install.attach_wheelhouse", side_effect=lambda snapshot, _: snapshot):
                                with patch(
                                    "rocm_stack_manager.core.install.subprocess.run",
                                    side_effect=[resolver_ok, uninstall_fail, restore_fail],
                                ) as run:
                                    result = apply_install(target, candidate, backup)
            after_text = ownership_manifest_path(target).read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(run.call_args_list), 3)
        self.assertIn("Automatic rollback FAILED", result.output)
        self.assertEqual(after_text, before_text)

    def test_ownership_revalidation_fails_closed_on_v1_manifest_or_probe_failure(self):
        from rocm_stack_manager.core.install import ownership_manifest_path, revalidate_owned_document

        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            path = ownership_manifest_path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"schema_version": 1, "packages": ["torch"]}),
                encoding="utf-8",
            )
            # v1 manifest has no version/RECORD hash -> must revoke ownership
            reval_v1 = revalidate_owned_document(
                target,
                installed_records={"torch": {"version": "2.15.0", "record_sha256": "a" * 64, "direct_url": None}},
            )
            self.assertEqual(reval_v1["packages"], {})
            # Failed probe (None) -> must fail closed
            with patch("rocm_stack_manager.core.install.probe_installed_package_records", return_value=None):
                reval_none = revalidate_owned_document(target)
            self.assertEqual(reval_none["packages"], {})

    def test_clean_environment_strips_host_pip_vars_and_disables_host_config(self):
        import os
        from rocm_stack_manager.core.env import clean_environment

        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            with patch.dict(
                os.environ,
                {
                    "PIP_EXTRA_INDEX_URL": "https://evil.example/simple/",
                    "PIP_TARGET": "/tmp/hijack",
                    "PIP_INDEX_URL": "https://evil.example/simple/",
                },
            ):
                env = clean_environment(target)
        self.assertNotIn("PIP_EXTRA_INDEX_URL", env)
        self.assertNotIn("PIP_TARGET", env)
        self.assertNotIn("PIP_INDEX_URL", env)
        self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)

    def test_backup_rejects_direct_url_archive_hash_mismatch(self):
        from rocm_stack_manager.core.backup import BackupError, stage_backup_wheelhouse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            req_path = root / "backup.txt"
            req_path.write_text("torch==2.14.0\n", encoding="utf-8")
            backup = BackupSnapshot(root / "backup.json", req_path, "", ("torch==2.14.0",))

            def fake_download(command, **_kwargs):
                dest = Path(command[command.index("--dest") + 1])
                (dest / "torch-2.14.0-cp312-cp312-win_amd64.whl").write_bytes(b"tampered-bytes")
                return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            direct_json = json.dumps(
                {
                    "url": "https://files.example/torch-2.14.0-cp312-cp312-win_amd64.whl",
                    "archive_info": {"hashes": {"sha256": "f" * 64}},
                }
            )
            with self.assertRaisesRegex(BackupError, "direct_url.json"):
                stage_backup_wheelhouse(
                    target,
                    backup,
                    runner=fake_download,
                    installed_records={"torch": {"version": "2.14.0", "record_sha256": None, "direct_url": direct_json}},
                )

    def test_backup_requires_verifiable_direct_origin_before_download(self):
        from rocm_stack_manager.core.backup import BackupError, stage_backup_wheelhouse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            backup = self._core_backup(root)
            with patch("rocm_stack_manager.core.backup.subprocess.run") as download:
                for url, message in (
                    ("https://example.test/torch-2.12.0.whl", "no valid SHA-256"),
                    ("file:///external/torch-2.12.0.whl", "no supported archive URL"),
                ):
                    with self.subTest(url=url), self.assertRaisesRegex(BackupError, message):
                        stage_backup_wheelhouse(
                            target, backup, runner=download, installed_records={
                                "torch": {"direct_url": json.dumps({"url": url, "archive_info": {}})},
                            },
                        )
                with self.assertRaisesRegex(BackupError, "no supported archive URL"):
                    stage_backup_wheelhouse(
                        target, backup, runner=download, installed_records={"torch": {"direct_url": "  "}}
                    )
                download.assert_not_called()

    def test_ownership_revalidation_revokes_same_version_external_reinstall(self):
        from rocm_stack_manager.core.install import revalidate_owned_document, write_ownership_document

        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            write_ownership_document(
                target,
                {
                    "packages": {
                        "torch": {"version": "2.15.0+rocm10.2.0", "record_sha256": "a" * 64},
                        "rocm": {"version": "10.2.0", "record_sha256": "b" * 64},
                    },
                    "staged_artifacts": {},
                },
            )
            revalidated = revalidate_owned_document(
                target,
                installed_records={
                    # Same version as recorded, but RECORD SHA-256 changed -> externally reinstalled!
                    "torch": {"version": "2.15.0+rocm10.2.0", "record_sha256": "c" * 64, "direct_url": None},
                    "rocm": {"version": "10.2.0", "record_sha256": "b" * 64, "direct_url": None},
                },
            )
            self.assertEqual(set(revalidated["packages"]), {"rocm"})

    def test_backup_wheelhouse_reuses_manager_owned_and_user_wheels_offline(self):
        from rocm_stack_manager.core.backup import stage_backup_wheelhouse

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            staged = self._staged(root)
            torch_wheel = staged.artifacts_path / "torch-2.12.0-cp312-cp312-win_amd64.whl"
            torch_sha = hashlib.sha256(torch_wheel.read_bytes()).hexdigest()

            user_wh = root / "user-wheels"
            user_wh.mkdir()
            ext_wheel = user_wh / "rocm_bootstrap-0.3.0-py3-none-any.whl"
            ext_wheel.write_bytes(b"user-wheel-bytes")

            req_path = root / "backup.txt"
            req_path.write_text("torch==2.12.0\nrocm-bootstrap==0.3.0\n", encoding="utf-8")
            backup = BackupSnapshot(root / "backup.json", req_path, "", ("torch==2.12.0", "rocm-bootstrap==0.3.0"))

            def fail_if_network_called(*_args, **_kwargs):
                raise AssertionError("network pip download should not be called when all wheels are locally verified")

            archived = stage_backup_wheelhouse(
                target,
                backup,
                runner=fail_if_network_called,
                owned_artifacts={
                    "torch": {
                        "version": "2.12.0",
                        "artifact_sha256": torch_sha,
                        "filename": torch_wheel.name,
                        "wheelhouse_path": str(staged.artifacts_path),
                    }
                },
                user_wheelhouse=user_wh,
            )
            self.assertEqual({item["package"] for item in archived.files}, {"torch", "rocm-bootstrap"})

    def test_manual_apply_restore_preserves_exact_owned_packages_snapshot(self):
        from rocm_stack_manager.core.install import apply_restore, read_owned_packages

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)
            req_path = root / "backup.txt"
            req_path.write_text("rocm-bootstrap==0.3.0\ntorch==2.12.0\n", encoding="utf-8")
            # Backup had rocm-bootstrap (unowned!) and torch (Manager-owned).
            backup = BackupSnapshot(
                root / "backup.json",
                req_path,
                "",
                ("rocm-bootstrap==0.3.0", "torch==2.12.0"),
                owned_packages_snapshot={"packages": {"torch": {"version": "2.12.0", "record_sha256": None}}, "staged_artifacts": {}},
            )
            ok = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
            with patch("rocm_stack_manager.core.install.subprocess.run", return_value=ok):
                res = apply_restore(target, backup)
            self.assertEqual(res.returncode, 0)
            self.assertEqual(read_owned_packages(target), {"torch"})
