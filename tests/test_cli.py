import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rocm_stack_manager import cli
from rocm_stack_manager.core.hardware import HardwareObservation
from rocm_stack_manager.core.verify import RuntimeObservation


class CliTests(unittest.TestCase):
    def test_gfx_resolution_prefers_host_probe_before_target_python(self):
        observation = HardwareObservation(
            scope="host",
            host_platform="windows",
            status="detected",
            gfx_targets=("gfx1201",),
        )

        with patch("rocm_stack_manager.cli.probe_hardware", return_value=observation):
            self.assertEqual(cli._resolve_gfx(Path("target"), object(), None), ("gfx1201", True))

    def test_resolve_command_accepts_exact_candidate(self):
        args = cli.parse_args(
            [
                "resolve",
                "--target",
                "target",
                "--candidate",
                "candidate-id",
            ]
        )

        self.assertEqual(args.command, "resolve")
        self.assertEqual(args.candidate, "candidate-id")

    def test_extension_report_can_be_explicitly_offline(self):
        args = cli.parse_args(["extensions", "report", "--target", "target", "--offline"])

        self.assertTrue(args.offline)

    def test_operation_exit_code_reports_applied_failure(self):
        failed = type("Result", (), {"applied": True, "returncode": 1})()
        interrupted = type("Result", (), {"applied": True, "returncode": None})()
        dry_run = type("Result", (), {"applied": False, "returncode": None})()

        self.assertEqual(cli._operation_exit_code(failed), 1)
        self.assertEqual(cli._operation_exit_code(interrupted), 1)
        self.assertEqual(cli._operation_exit_code(dry_run), 0)

    def test_candidate_gfx_is_optional_for_target_probe(self):
        args = cli.parse_args(["candidates", "--target", "target"])

        self.assertIsNone(args.gfx)

    def test_unsupported_host_does_not_default_to_linux(self):
        with patch("rocm_stack_manager.cli._host_platform", return_value="unsupported_platform"):
            args = cli.parse_args(["candidates", "--target", "target"])
        self.assertIsNone(args.platform)

        with patch("rocm_stack_manager.cli._host_platform", return_value="unsupported_platform"):
            args = cli.parse_args(
                ["candidates", "--target", "target", "--platform", "windows"]
            )
        self.assertEqual(args.platform, "windows")

    def test_candidates_infer_single_target_gfx(self):
        class FakeAdapter:
            id = "fake"

            def detect(self, path):
                return type(
                    "Target",
                    (),
                    {
                        "root": Path(path),
                        "comfyui_dir": Path(path),
                        "python_executable": None,
                    },
                )()

            def python_tag(self, target):
                return "cp312"

            def verify(self, target):
                return RuntimeObservation(
                    target_root=target.root,
                    python_executable=None,
                    host_platform="windows",
                    runtime_status="detected",
                    hardware_status="detected",
                    devices=({"gfx": "gfx1201"},),
                )

        with patch("rocm_stack_manager.cli.get_adapter", return_value=FakeAdapter()), patch(
            "rocm_stack_manager.cli.ensure_catalog", return_value=Path("catalog.json")
        ), patch("rocm_stack_manager.cli.load_catalog", return_value={}), patch(
            "rocm_stack_manager.cli.iter_candidates", return_value=[]
        ) as iter_candidates:
            result = cli.main(["candidates", "--target", "target", "--json"])

        self.assertEqual(result, 0)
        self.assertEqual(iter_candidates.call_args.kwargs["gfx"], "gfx1201")

    def test_extension_report_works_without_matrix_catalog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            comfyui = root / "ComfyUI"
            comfyui.mkdir()
            (comfyui / "main.py").write_text("", encoding="utf-8")
            output = io.StringIO()
            error = io.StringIO()
            with patch(
                "rocm_stack_manager.adapters.comfyui.adapter.collect_inventory",
                return_value=type(
                    "Inventory",
                    (),
                    {
                        "target_root": root,
                        "status": "detected",
                        "error": None,
                        "packages": (),
                    },
                )(),
            ):
                with redirect_stdout(output), redirect_stderr(error):
                    result = cli.main(["extensions", "report", "--target", str(root), "--offline"])

            self.assertEqual(result, 0)
            self.assertEqual(error.getvalue(), "")
            self.assertIn("Mode: local inventory only", output.getvalue())
            self.assertIn("Matrix artifacts: not collected", output.getvalue())
            self.assertIn("not installed", output.getvalue())

    def test_extension_report_loads_public_catalog_by_default(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            comfyui = root / "ComfyUI"
            comfyui.mkdir()
            (comfyui / "main.py").write_text("", encoding="utf-8")
            output = io.StringIO()
            catalog_path = root / "catalog.json"
            with patch("rocm_stack_manager.cli.ensure_catalog", return_value=catalog_path) as ensure:
                with patch(
                    "rocm_stack_manager.cli.load_catalog",
                    return_value={"_comfyui_extension_profiles": {}, "_extension_catalog": {}},
                ):
                    with patch(
                        "rocm_stack_manager.adapters.comfyui.adapter.collect_inventory",
                        return_value=type(
                            "Inventory",
                            (),
                            {
                                "target_root": root,
                                "status": "detected",
                                "error": None,
                                "packages": (),
                            },
                        )(),
                    ):
                        with redirect_stdout(output):
                            result = cli.main(["extensions", "report", "--target", str(root)])

            self.assertEqual(result, 0)
            ensure.assert_called_once()
            self.assertIn("target inventory + Matrix catalog", output.getvalue())
            self.assertIn("Matrix artifacts: not collected", output.getvalue())

    def test_catalog_status_reports_freshness_and_failures(self):
        import json

        fixture = Path(__file__).parent / "fixtures" / "matrix-bundle-v2" / "data" / "catalog.json"
        output = io.StringIO()
        with redirect_stdout(output):
            result = cli.main(["catalog-status", "--catalog", str(fixture), "--json"])

        self.assertEqual(result, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["path"], str(fixture.resolve()))
        self.assertEqual(payload["source"], "local file")
        self.assertEqual(len(payload["catalog_sha256"]), 64)
        self.assertGreater(payload["artifact_count"], 0)
        self.assertEqual(payload["timestamp_source"], "generated_at")

    def test_candidates_cli_queries_v2_bundle_via_sqlite_index(self):
        import json

        fixture = Path(__file__).parent / "fixtures" / "matrix-bundle-v2"
        output = io.StringIO()
        error = io.StringIO()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            comfyui = root / "ComfyUI"
            comfyui.mkdir()
            (comfyui / "main.py").write_text("", encoding="utf-8")
            py_dir = root / "python_env"
            py_dir.mkdir()
            (py_dir / "python.exe").write_text("", encoding="utf-8")
            cache_dir = root / "cache"
            with (
                patch("rocm_stack_manager.core.catalog.default_catalog_cache_dir", return_value=cache_dir),
                patch("rocm_stack_manager.adapters.comfyui.adapter.ComfyUIAdapter.python_tag", return_value="cp312"),
                redirect_stdout(output),
                redirect_stderr(error),
            ):
                result = cli.main([
                    "candidates",
                    "--target",
                    str(root),
                    "--catalog-bundle",
                    str(fixture),
                    "--platform",
                    "windows",
                    "--gfx",
                    "gfx1100",
                    "--json",
                ])

        self.assertEqual(result, 0, error.getvalue())
        payload = json.loads(output.getvalue())
        self.assertEqual(len(payload), 1)
        self.assertEqual(payload[0]["torch_version"], "2.15.0+rocm10.2.0")
        self.assertEqual(payload[0]["candidate_kind"], "installable")

    def test_detect_and_plan_cli_commands_emit_json_and_handle_errors(self):
        import json

        fixture = Path(__file__).parent / "fixtures" / "matrix-bundle-v2"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            comfyui = root / "ComfyUI"
            comfyui.mkdir()
            (comfyui / "main.py").write_text("", encoding="utf-8")
            py_dir = root / "python_env"
            py_dir.mkdir()
            (py_dir / "python.exe").write_text("", encoding="utf-8")
            cache_dir = root / "cache"

            # detect --json
            detect_out = io.StringIO()
            with redirect_stdout(detect_out):
                rc = cli.main(["detect", "--target", str(root), "--json"])
            self.assertEqual(rc, 0)
            detected = json.loads(detect_out.getvalue())
            self.assertEqual(detected["root"], str(root.resolve()))

            # plan --json against real v2 bundle + SQLite index
            plan_out = io.StringIO()
            plan_err = io.StringIO()
            with (
                patch("rocm_stack_manager.core.catalog.default_catalog_cache_dir", return_value=cache_dir),
                patch("rocm_stack_manager.adapters.comfyui.adapter.ComfyUIAdapter.python_tag", return_value="cp312"),
                redirect_stdout(plan_out),
                redirect_stderr(plan_err),
            ):
                rc = cli.main([
                    "plan",
                    "--target",
                    str(root),
                    "--catalog-bundle",
                    str(fixture),
                    "--platform",
                    "windows",
                    "--gfx",
                    "gfx1100",
                    "--candidate",
                    "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100",
                    "--json",
                ])
            self.assertEqual(rc, 0, plan_err.getvalue())
            plan = json.loads(plan_out.getvalue())
            self.assertEqual(plan["candidate"]["torch_version"], "2.15.0+rocm10.2.0")
            self.assertEqual(plan["candidate"]["gfx"], "gfx1100")

            # catalog-status against missing file returns exit code 2 with error on stderr
            err_out = io.StringIO()
            with redirect_stderr(err_out):
                rc = cli.main(["catalog-status", "--catalog", str(root / "missing.json")])
            self.assertEqual(rc, 2)
            self.assertTrue(err_out.getvalue().strip())


if __name__ == "__main__":
    unittest.main()
