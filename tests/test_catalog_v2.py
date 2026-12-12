"""Tests for Manager consumption of Matrix Contract v2 bundles and observations."""

import unittest

from rocm_stack_manager.core.catalog import iter_candidates


def _v2_catalog(*, device_version="2.15.0+rocm10.2.0", device_availability="available", metadata_status="not_published"):
    return {
        "schema_version": 2,
        "generated_at": "2026-12-11T17:01:44Z",
        "sources": {},
        "targets": [],
        "_comfyui_profile": {
            "id": "comfyui",
            "profile_kind": "application",
            "constraints": [
                {"id": "supported-platform", "value": ["windows", "linux"]},
                {"id": "rocm-channel", "value": {"allowed": ["stable", "nightly"]}},
                {"id": "rocm-package-candidate", "value": {"distribution_families": ["therock"]}},
                {
                    "id": "torch-rocm",
                    "value": {
                        "min_torch_series": "2.10",
                        "documented_torch_series": ["2.13"],
                        "package_spec_templates": [
                            "torch[device-{gfx}]=={torch_version}",
                            "torchvision[device-{gfx}]",
                            "torchaudio",
                        ],
                    },
                },
            ],
        },
        "_package_observations": {
            "schema_version": 1,
            "generated_at": "2026-12-11T17:01:44Z",
            "sources": {
                "packages-stable": {
                    "id": "packages-stable",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "url": "https://stable.repo.amd.com/rocm/whl-next/",
                    "observed_at": "2026-12-11T17:01:44Z",
                    "collection_status": "passed",
                }
            },
            "packages": [
                {
                    "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "record_kind": "active",
                    "availability": "available",
                    "is_latest": True,
                    "package_name": "torch",
                    "version": "2.15.0+rocm10.2.0",
                    "rocm_version": "10.2.0",
                    "source_id": "packages-stable",
                    "first_observed_at": "2026-12-11T17:01:44Z",
                    "last_observed_at": "2026-12-11T17:01:44Z",
                    "observed_device_packages": {"gfx1100": ["amd-torch-device-gfx1100"]},
                    "artifacts": [
                        {
                            "filename": "torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                            "url": "https://stable.repo.amd.com/rocm/whl-next/torch/torch-2.15.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                            "sha256": None,
                            "python_tag": "cp312",
                            "abi_tag": "cp312",
                            "platform_tag": "win_amd64",
                            "availability": "available",
                            "metadata_status": metadata_status,
                            "metadata": None,
                        }
                    ],
                },
                {
                    "id": f"therock:windows:stable:amd-torch-device-gfx1100:{device_version}",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "record_kind": "active",
                    "availability": device_availability,
                    "is_latest": device_availability == "available",
                    "package_name": "amd-torch-device-gfx1100",
                    "version": device_version,
                    "rocm_version": "10.2.0",
                    "source_id": "packages-stable",
                    "first_observed_at": "2026-12-11T17:01:44Z",
                    "last_observed_at": "2026-12-11T17:01:44Z",
                    "observed_device_packages": {},
                    "artifacts": [
                        {
                            "filename": f"amd_torch_device_gfx1100-{device_version}-cp312-cp312-win_amd64.whl",
                            "url": "https://stable.repo.amd.com/rocm/whl-next/amd-torch-device-gfx1100/a.whl",
                            "sha256": None,
                            "python_tag": "cp312",
                            "abi_tag": "cp312",
                            "platform_tag": "win_amd64",
                            "availability": device_availability,
                            "metadata_status": "not_published",
                            "metadata": None,
                        }
                    ],
                },
            ],
        },
    }


class CatalogV2Tests(unittest.TestCase):
    def test_v2_observations_emit_installable_torch_candidate_delegating_companions_to_pip(self):
        candidates = iter_candidates(
            _v2_catalog(),
            platform="windows",
            gfx="gfx1100",
            channel="stable",
            python_tag="cp312",
        )
        self.assertEqual(len(candidates), 1)
        cand = candidates[0]
        self.assertEqual(cand["candidate_kind"], "installable")
        self.assertEqual(cand["profile_status"], "unverified")
        self.assertEqual(cand["index_url"], "https://stable.repo.amd.com/rocm/whl-next/")
        self.assertEqual(
            cand["package_specs"],
            [
                "torch[device-gfx1100]==2.15.0+rocm10.2.0",
                "torchvision[device-gfx1100]",
                "torchaudio",
            ],
        )

    def test_v2_device_matching_requires_exact_version_and_availability(self):
        # Mismatched device version must NOT match via OR fallback
        mismatched = iter_candidates(
            _v2_catalog(device_version="2.14.0+rocm10.2.0", device_availability="available"),
            platform="windows",
            gfx="gfx1100",
            channel="stable",
            python_tag="cp312",
        )
        self.assertEqual(mismatched, [])

        # Unavailable device package must NOT match
        unavailable = iter_candidates(
            _v2_catalog(device_version="2.15.0+rocm10.2.0", device_availability="unavailable"),
            platform="windows",
            gfx="gfx1100",
            channel="stable",
            python_tag="cp312",
        )
        self.assertEqual(unavailable, [])

    def test_v2_not_published_metadata_does_not_exclude_candidate(self):
        candidates = iter_candidates(
            _v2_catalog(metadata_status="not_published"),
            platform="windows",
            gfx="gfx1100",
            channel="stable",
            python_tag="cp312",
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["candidate_kind"], "installable")

    def test_staging_rejects_version_drift_against_resolver_report(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from rocm_stack_manager.core.detection import detect_target
        from rocm_stack_manager.core.staging import StagingError, stage_candidate

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ComfyUI").mkdir()
            (root / "ComfyUI" / "main.py").write_text("", encoding="utf-8")
            py = root / "python_env" / "python.exe"
            py.parent.mkdir()
            py.write_text("", encoding="utf-8")
            target = detect_target(root)
            candidate = {
                "id": "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100",
                "package_specs": ["torch[device-gfx1100]==2.15.0+rocm10.2.0"],
                "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
            }

            def fake_download(cmd, **_kwargs):
                dest = Path(cmd[cmd.index("--dest") + 1])
                (dest / "torch-2.14.0+rocm10.2.0-cp312-cp312-win_amd64.whl").write_bytes(b"wheel")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with self.assertRaisesRegex(StagingError, "drifted from resolver result"):
                stage_candidate(
                    target,
                    candidate,
                    runner=fake_download,
                    expected_packages={"torch": "2.15.0+rocm10.2.0"},
                )

    def test_v2_bundle_loads_bundled_comfyui_profile_and_verifies_contract_v2(self):
        import hashlib
        import json
        import tempfile
        import zipfile
        from pathlib import Path
        from rocm_stack_manager.core.catalog import ensure_catalog, inspect_catalog_state, load_catalog

        def _bytes(obj):
            return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")

        v2 = _v2_catalog()
        obs_bytes = _bytes(v2["_package_observations"])
        matrix_bytes = _bytes({"schema_version": 2, "generated_at": "2026-12-11T17:01:44Z", "sources": {}, "targets": []})
        doc_bytes = _bytes({"schema_version": 2, "last_observed_at": "2026-12-11T17:01:44Z", "sources": {}, "products": [], "platforms": {"windows": {"release_support": [], "therock_status": []}, "linux": {"release_support": [], "therock_status": []}}, "framework_compatibility": []})
        vh_bytes = _bytes({"schema_version": 2, "generated_at": "2026-12-11T17:01:44Z", "sources": {}, "releases": [], "therock_gpu_support": []})
        ext_bytes = _bytes({"schema_version": 1, "generated_at": "2026-12-11T17:01:44Z", "sources": {}, "extensions": []})
        schema_bytes = _bytes({"properties": {"contract_version": {"const": 2}}})

        def _entry(aid, path, schema, sv, data):
            return {"id": aid, "path": path, "schema": schema, "schema_version": sv, "sha256": hashlib.sha256(data).hexdigest()}

        catalog_doc = {
            "schema_version": 2,
            "generated_at": "2026-12-11T17:01:44Z",
            "dimensions": {"distribution_families": ["therock"], "platforms": ["windows"], "channels": ["stable"]},
            "artifacts": [
                _entry("package_observations", "data/v2/package-observations.json", "schemas/package-observations.schema.json", 1, obs_bytes),
                _entry("compatibility_matrix", "data/v2/matrix.json", "schemas/compatibility-matrix-v2.schema.json", 2, matrix_bytes),
                _entry("documentation", "data/v2/documentation.json", "schemas/documentation-snapshot-v2.schema.json", 2, doc_bytes),
                _entry("version_history", "data/v2/version-history.json", "schemas/version-history-v2.schema.json", 2, vh_bytes),
                _entry("extension_catalog", "data/extensions/catalog.json", "schemas/extension-catalog.schema.json", 1, ext_bytes),
            ],
        }
        cat_bytes = _bytes(catalog_doc)
        files = {
            "data/v2/catalog.json": cat_bytes,
            "data/v2/package-observations.json": obs_bytes,
            "data/v2/matrix.json": matrix_bytes,
            "data/v2/documentation.json": doc_bytes,
            "data/v2/version-history.json": vh_bytes,
            "data/extensions/catalog.json": ext_bytes,
            "schemas/catalog-bundle-v2.schema.json": schema_bytes,
        }
        manifest = {
            "bundle_version": "2026.12.11",
            "contract_version": 2,
            "matrix_commit": "a" * 40,
            "generated_at": "2026-12-11T17:01:44Z",
            "manager_compatibility": {"min": "0.2.0"},
            "artifacts": [
                {"id": "catalog", "path": "data/v2/catalog.json", "schema_version": 2, "sha256": hashlib.sha256(cat_bytes).hexdigest()},
                {"id": "package_observations", "path": "data/v2/package-observations.json", "schema_version": 1, "sha256": hashlib.sha256(obs_bytes).hexdigest()},
                {"id": "compatibility_matrix", "path": "data/v2/matrix.json", "schema_version": 2, "sha256": hashlib.sha256(matrix_bytes).hexdigest()},
                {"id": "documentation", "path": "data/v2/documentation.json", "schema_version": 2, "sha256": hashlib.sha256(doc_bytes).hexdigest()},
                {"id": "version_history", "path": "data/v2/version-history.json", "schema_version": 2, "sha256": hashlib.sha256(vh_bytes).hexdigest()},
                {"id": "extension_catalog", "path": "data/extensions/catalog.json", "schema_version": 1, "sha256": hashlib.sha256(ext_bytes).hexdigest()},
                {"id": "schema:catalog-bundle-v2", "path": "schemas/catalog-bundle-v2.schema.json", "schema_version": 1, "sha256": hashlib.sha256(schema_bytes).hexdigest()},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            zip_path = root / "bundle-v2.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("manifest.json", _bytes(manifest))
                for rel, data in files.items():
                    archive.writestr(rel, data)
            resolved_cat = ensure_catalog(bundle_path=zip_path, cache_dir=root / "cache")
            loaded = load_catalog(resolved_cat)
            state = inspect_catalog_state(resolved_cat, loaded, source=str(zip_path))
            cands = iter_candidates(loaded, platform="windows", gfx="gfx1100", channel="stable", python_tag="cp312")

        self.assertEqual(loaded["_comfyui_profile_path"], "bundled:comfyui/profile.json")
        self.assertEqual(state.artifact_count, 5)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["candidate_kind"], "installable")

    def test_older_currently_available_stable_version_remains_selectable(self):
        catalog = _v2_catalog()
        catalog["_package_observations"]["packages"].extend(
            [
                {
                    "id": "therock:windows:stable:torch:2.14.0+rocm10.2.0",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "record_kind": "active",
                    "availability": "available",
                    "is_latest": False,
                    "package_name": "torch",
                    "version": "2.14.0+rocm10.2.0",
                    "rocm_version": "10.2.0",
                    "source_id": "packages-stable",
                    "first_observed_at": "2026-12-11T17:01:44Z",
                    "last_observed_at": "2026-12-11T17:01:44Z",
                    "observed_device_packages": {"gfx1100": ["amd-torch-device-gfx1100"]},
                    "artifacts": [
                        {
                            "filename": "torch-2.14.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                            "url": "https://stable.repo.amd.com/rocm/whl-next/torch/torch-2.14.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                            "sha256": None,
                            "python_tag": "cp312",
                            "abi_tag": "cp312",
                            "platform_tag": "win_amd64",
                            "availability": "available",
                            "metadata_status": "not_published",
                            "metadata": None,
                        }
                    ],
                },
                {
                    "id": "therock:windows:stable:amd-torch-device-gfx1100:2.14.0+rocm10.2.0",
                    "distribution_family": "therock",
                    "platform": "windows",
                    "channel": "stable",
                    "record_kind": "active",
                    "availability": "available",
                    "is_latest": False,
                    "package_name": "amd-torch-device-gfx1100",
                    "version": "2.14.0+rocm10.2.0",
                    "rocm_version": "10.2.0",
                    "source_id": "packages-stable",
                    "first_observed_at": "2026-12-11T17:01:44Z",
                    "last_observed_at": "2026-12-11T17:01:44Z",
                    "observed_device_packages": {},
                    "artifacts": [
                        {
                            "filename": "amd_torch_device_gfx1100-2.14.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                            "url": "https://stable.repo.amd.com/rocm/whl-next/amd-torch-device-gfx1100/amd_torch_device_gfx1100-2.14.0%2Brocm10.2.0-cp312-cp312-win_amd64.whl",
                            "sha256": None,
                            "python_tag": "cp312",
                            "abi_tag": "cp312",
                            "platform_tag": "win_amd64",
                            "availability": "available",
                            "metadata_status": "not_published",
                            "metadata": None,
                        }
                    ],
                },
            ]
        )

        candidates = iter_candidates(
            catalog,
            platform="windows",
            gfx="gfx1100",
            channel="stable",
            python_tag="cp312",
            lifecycle="current",
        )
        by_ver = {c["torch_version"]: c for c in candidates}
        self.assertEqual(set(by_ver), {"2.15.0+rocm10.2.0", "2.14.0+rocm10.2.0"})
        self.assertTrue(by_ver["2.15.0+rocm10.2.0"]["is_latest"])
        self.assertFalse(by_ver["2.14.0+rocm10.2.0"]["is_latest"])
        self.assertEqual(by_ver["2.14.0+rocm10.2.0"]["candidate_kind"], "installable")


if __name__ == "__main__":
    unittest.main()
