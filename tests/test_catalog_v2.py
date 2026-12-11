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
                {"id": "torch-rocm", "value": {"min_torch_series": "2.10", "documented_torch_series": ["2.13"]}},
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


if __name__ == "__main__":
    unittest.main()
