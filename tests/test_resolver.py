import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from rocm_stack_manager.core.resolver import build_resolver_command, run_resolver
from rocm_stack_manager.core.identity import candidate_hash


class CoreResolverTests(unittest.TestCase):
    def setUp(self):
        self.target = type(
            "Target",
            (),
            {
                "root": Path("target"),
                "comfyui_dir": Path("target"),
                "python_executable": Path("target/python.exe"),
            },
        )()
        self.candidate = {
            "id": "therock:windows:stable:gfx1201:7.14.0:2.12.0+rocm7.14.0",
            "candidate_hash": "core-hash",
            "platform": "windows",
            "package_specs": ["torch==2.12.0+rocm7.14.0"],
            "index_url": "https://repo.example/rocm/",
            "artifact_available": True,
            "candidate_kind": "installable",
            "python_compatibility": "compatible",
        }

    def test_command_is_a_non_mutating_core_preflight(self):
        command = build_resolver_command(self.target, self.candidate)

        self.assertIn("--dry-run", command)
        self.assertIn("--ignore-installed", command)
        self.assertIn("--index-url", command)
        self.assertNotIn("--report", command)
        self.assertIn("torch==2.12.0+rocm7.14.0", command)

    def test_runner_preserves_candidate_identity_and_success(self):
        completed = subprocess.CompletedProcess(
            ["python", "-m", "pip"],
            0,
            stdout="Would install torch",
            stderr="",
        )
        result = run_resolver(
            self.target,
            self.candidate,
            runner=lambda *args, **kwargs: completed,
        )

        self.assertEqual(result.status, "resolver_verified")
        self.assertEqual(result.candidate_id, self.candidate["id"])
        self.assertEqual(result.candidate_hash, "core-hash")
        self.assertFalse(result.as_dict()["installation_performed"])
        self.assertEqual(result.as_dict()["promotion"], "none")

    def test_runner_preserves_target_catalog_and_adapter_binding(self):
        completed = subprocess.CompletedProcess(
            ["python", "-m", "pip"],
            0,
            stdout="Would install torch",
            stderr="",
        )
        with patch("rocm_stack_manager.core.planning.host_platform", return_value="windows"):
            result = run_resolver(
                self.target,
                self.candidate,
                catalog_hash="catalog-hash",
                adapter_id="comfyui",
                target_gfx="gfx1201",
                runner=lambda *args, **kwargs: completed,
            )

        target_root = str(self.target.root.resolve())
        target_python = str(self.target.python_executable.resolve())
        self.assertEqual(
            result.binding,
            {
                "target_root": target_root,
                "target_python": target_python,
                "target_platform": "windows",
                "target_gfx": "gfx1201",
                "candidate_hash": candidate_hash(self.candidate),
                "catalog_hash": "catalog-hash",
                "adapter_id": "comfyui",
            },
        )

    def test_artifact_only_candidate_cannot_resolve(self):
        candidate = dict(self.candidate, candidate_kind="artifact_only", package_specs=[])

        result = run_resolver(self.target, candidate)

        self.assertEqual(result.status, "resolver_failed")
        self.assertEqual(result.command, ())
        self.assertIn("artifact evidence only", result.output)

    def test_runner_extracts_resolved_artifacts_url_filename_and_sha256(self):
        def runner(command, **_kwargs):
            report_path = Path(command[command.index("--report") + 1])
            report_path.write_text(
                json.dumps(
                    {
                        "install": [
                            {
                                "metadata": {"name": "torch", "version": "2.15.0+rocm10.2.0"},
                                "download_info": {
                                    "url": "https://repo.example/rocm/torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                                    "archive_info": {
                                        "hashes": {"sha256": "ABCDEF" + "0" * 58},
                                    },
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        result = run_resolver(self.target, self.candidate, runner=runner)

        self.assertEqual(result.status, "resolver_verified")
        self.assertEqual(result.resolved_packages, {"torch": "2.15.0+rocm10.2.0"})
        self.assertEqual(
            result.resolved_artifacts["torch"],
            {
                "version": "2.15.0+rocm10.2.0",
                "url": "https://repo.example/rocm/torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                "filename": "torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                "sha256": "abcdef" + "0" * 58,
            },
        )


if __name__ == "__main__":
    unittest.main()
