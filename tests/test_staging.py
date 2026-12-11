import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from rocm_stack_manager.core.staging import StagingError, stage_candidate, validate_staged_candidate


class StagingTests(unittest.TestCase):
    def _target(self, root):
        comfyui = root / "ComfyUI"
        comfyui.mkdir()
        python = root / "python_env" / "python.exe"
        python.parent.mkdir()
        python.write_text("", encoding="utf-8")
        return type(
            "Target",
            (),
            {"root": root, "comfyui_dir": comfyui, "python_executable": python},
        )()

    def test_stages_and_hashes_downloaded_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self._target(root)

            def runner(command, **_kwargs):
                destination = Path(command[command.index("--dest") + 1])
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "torch-2.12.0-cp312-cp312-win_amd64.whl").write_bytes(b"wheel")
                return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            staged = stage_candidate(
                target,
                {"id": "candidate", "package_specs": ["torch==2.12.0"]},
                runner=runner,
            )
            self.assertTrue(validate_staged_candidate(staged))
            self.assertIn("--require-hashes", staged.install_command)
            staged_artifact = staged.artifacts_path / "torch-2.12.0-cp312-cp312-win_amd64.whl"
            staged_artifact.write_bytes(b"corrupted")
            with self.assertRaisesRegex(StagingError, "hash mismatch"):
                validate_staged_candidate(staged)

    def test_staging_rejects_empty_download(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            completed = type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()
            with self.assertRaisesRegex(StagingError, "no installable artifacts"):
                stage_candidate(
                    target,
                    {"id": "candidate", "package_specs": ["torch==2.12.0"]},
                    runner=lambda *_args, **_kwargs: completed,
                )

    def test_staging_verifies_resolver_artifact_filename_and_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            payload = b"wheel-bytes"
            digest = hashlib.sha256(payload).hexdigest()

            def runner(command, **_kwargs):
                destination = Path(command[command.index("--dest") + 1])
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "torch-2.12.0-cp312-cp312-win_amd64.whl").write_bytes(payload)
                return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            expected_artifacts = {
                "torch": {
                    "version": "2.12.0",
                    "url": "https://repo.example/rocm/torch-2.12.0-cp312-cp312-win_amd64.whl",
                    "filename": "torch-2.12.0-cp312-cp312-win_amd64.whl",
                    "sha256": digest,
                }
            }
            staged = stage_candidate(
                target,
                {"id": "candidate", "package_specs": ["torch==2.12.0"], "index_url": "https://repo.example/rocm/"},
                runner=runner,
                expected_artifacts=expected_artifacts,
            )
            self.assertEqual(
                staged.files[0]["source"],
                "https://repo.example/rocm/torch-2.12.0-cp312-cp312-win_amd64.whl",
            )

            with self.assertRaisesRegex(StagingError, "sha256 drifted"):
                stage_candidate(
                    target,
                    {"id": "candidate", "package_specs": ["torch==2.12.0"], "index_url": "https://repo.example/rocm/"},
                    runner=runner,
                    expected_artifacts={
                        "torch": {**expected_artifacts["torch"], "sha256": "f" * 64}
                    },
                )

            with self.assertRaisesRegex(StagingError, "filename drifted"):
                stage_candidate(
                    target,
                    {"id": "candidate", "package_specs": ["torch==2.12.0"], "index_url": "https://repo.example/rocm/"},
                    runner=runner,
                    expected_artifacts={
                        "torch": {**expected_artifacts["torch"], "filename": "torch-2.12.0-cp311-cp311-win_amd64.whl"}
                    },
                )

    def test_incomplete_resolver_identity_stops_before_download(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._target(Path(directory))
            candidate = {"id": "candidate", "package_specs": ["torch==2.12.0"]}
            artifact = {
                "version": "2.12.0",
                "url": "https://repo.example/torch-2.12.0-cp312-cp312-win_amd64.whl",
                "filename": "torch-2.12.0-cp312-cp312-win_amd64.whl",
                "sha256": "a" * 64,
            }
            runner = Mock()
            for field in artifact:
                with self.subTest(field=field):
                    with self.assertRaisesRegex(StagingError, "resolver report omitted"):
                        stage_candidate(
                            target, candidate, runner=runner,
                            expected_artifacts={"torch": {**artifact, field: None}},
                        )
            with self.assertRaisesRegex(StagingError, "no artifact identities"):
                stage_candidate(target, candidate, runner=runner, expected_artifacts={})
            runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
