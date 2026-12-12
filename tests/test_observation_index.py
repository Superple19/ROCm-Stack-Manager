"""Tests for streaming package-observations indexing and local SQLite lookup."""

from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from rocm_stack_manager.core.catalog import (
    CatalogError,
    ensure_catalog,
    find_candidate,
    iter_candidates,
    load_catalog,
)
from rocm_stack_manager.core.observation_index import (
    ObservationIndex,
    ObservationIndexError,
    _StreamingJsonReader,
    canonical_sha256_file,
    canonical_sha256_stream,
    open_or_build_observation_index,
)


def _sample_observations():
    return {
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
            },
            "packages-nightly-linux": {
                "id": "packages-nightly-linux",
                "distribution_family": "therock",
                "platform": "linux",
                "channel": "nightly",
                "url": "https://nightly.repo.amd.com/rocm/whl-next/",
                "observed_at": "2026-12-11T17:01:44Z",
                "collection_status": "passed",
            },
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
                "artifacts": [
                    {
                        "filename": "torch-2.15.0+rocm10.2.0-cp312-cp312-win_amd64.whl",
                        "python_tag": "cp312",
                        "availability": "available",
                    }
                ],
            },
            {
                "id": "therock:windows:stable:amd-torch-device-gfx1100:2.15.0+rocm10.2.0",
                "distribution_family": "therock",
                "platform": "windows",
                "channel": "stable",
                "record_kind": "active",
                "availability": "available",
                "is_latest": True,
                "package_name": "amd-torch-device-gfx1100",
                "version": "2.15.0+rocm10.2.0",
                "rocm_version": "10.2.0",
                "source_id": "packages-stable",
                "artifacts": [],
            },
            {
                "id": "therock:windows:stable:torch:2.14.0+rocm10.1.0",
                "distribution_family": "therock",
                "platform": "windows",
                "channel": "stable",
                "record_kind": "historical",
                "availability": "unknown",
                "is_latest": False,
                "package_name": "torch",
                "version": "2.14.0+rocm10.1.0",
                "rocm_version": "10.1.0",
                "source_id": "packages-stable",
                "observed_gfx_targets": ["gfx1100"],
                "observed_python_tags": ["cp311"],
                "artifacts": [],
            },
            {
                "id": "therock:linux:nightly:torch:2.16.0a0+rocm10.4.0a20261211",
                "distribution_family": "therock",
                "platform": "linux",
                "channel": "nightly",
                "record_kind": "active",
                "availability": "available",
                "is_latest": True,
                "package_name": "torch",
                "version": "2.16.0a0+rocm10.4.0a20261211",
                "rocm_version": "10.4.0a20261211",
                "source_id": "packages-nightly-linux",
                "artifacts": [
                    {
                        "filename": "torch-2.16.0a0-py3-none-linux_x86_64.whl",
                        "python_tag": "py3",
                        "availability": "available",
                    }
                ],
            },
            {
                "id": "therock:linux:nightly:amd-torch-device-gfx1151:2.16.0a0+rocm10.4.0a20261211",
                "distribution_family": "therock",
                "platform": "linux",
                "channel": "nightly",
                "record_kind": "active",
                "availability": "available",
                "is_latest": True,
                "package_name": "amd-torch-device-gfx1151",
                "version": "2.16.0a0+rocm10.4.0a20261211",
                "rocm_version": "10.4.0a20261211",
                "source_id": "packages-nightly-linux",
                "artifacts": [],
            },
            {
                "id": "therock:windows:stable:torchvision:0.25.0+rocm10.2.0",
                "distribution_family": "therock",
                "platform": "windows",
                "channel": "stable",
                "record_kind": "active",
                "availability": "available",
                "is_latest": True,
                "package_name": "torchvision",
                "version": "0.25.0+rocm10.2.0",
                "rocm_version": "10.2.0",
                "source_id": "packages-stable",
                "artifacts": [],
            },
        ],
    }


def _json_bytes(obj, *, sort_keys=True, crlf=False):
    text = json.dumps(obj, sort_keys=sort_keys, indent=2) + "\n"
    if crlf:
        text = text.replace("\n", "\r\n")
    return text.encode("utf-8")


class ObservationIndexTests(unittest.TestCase):
    def test_canonical_sha256_normalizes_crlf_across_chunk_boundaries(self):
        payload = b"abc\r\ndef\r\nghi\rjkl\r\n"
        expected = hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()
        for chunk_size in (1, 2, 3, 4, 5, 7, 16):
            with self.subTest(chunk_size=chunk_size):
                digest = canonical_sha256_stream(io.BytesIO(payload), chunk_size=chunk_size)
                self.assertEqual(digest, expected)

    def test_streaming_build_reuses_index_and_matches_in_memory_candidates(self):
        obs = _sample_observations()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obs_path = root / "package-observations.json"
            obs_path.write_bytes(_json_bytes(obs, sort_keys=True, crlf=True))
            expected_sha = canonical_sha256_file(obs_path)
            index_dir = root / "indexes"

            first = open_or_build_observation_index(
                obs_path,
                index_dir=index_dir,
                expected_sha256=expected_sha,
                expected_schema_version=1,
            )
            self.assertTrue(first.db_path.is_file())

            # Subsequent open must reuse SQLite without re-building from JSON.
            with patch("rocm_stack_manager.core.observation_index._build_index") as rebuild:
                second = open_or_build_observation_index(
                    obs_path,
                    index_dir=index_dir,
                    expected_sha256=expected_sha,
                    expected_schema_version=1,
                )
            rebuild.assert_not_called()
            self.assertEqual(first.db_path, second.db_path)

            base_catalog = {"schema_version": 2, "sources": {}, "targets": []}
            sql_catalog = {**base_catalog, "_package_observations": second}
            mem_catalog = {**base_catalog, "_package_observations": obs}

            for platform in ("windows", "linux"):
                for gfx in ("gfx1100", "gfx1151", None):
                    for channel in (None, "stable", "nightly"):
                        for py_tag in ("cp312", "cp311", None):
                            for inc_unavail in (False, True):
                                for inc_incompat in (False, True):
                                    sql_cands = iter_candidates(
                                        sql_catalog,
                                        platform=platform,
                                        gfx=gfx,
                                        channel=channel,
                                        python_tag=py_tag,
                                        include_unavailable=inc_unavail,
                                        include_incompatible=inc_incompat,
                                    )
                                    mem_cands = iter_candidates(
                                        mem_catalog,
                                        platform=platform,
                                        gfx=gfx,
                                        channel=channel,
                                        python_tag=py_tag,
                                        include_unavailable=inc_unavail,
                                        include_incompatible=inc_incompat,
                                    )
                                    self.assertEqual(sql_cands, mem_cands)

    def test_corrupted_sqlite_index_is_rebuilt_cleanly(self):
        obs = _sample_observations()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obs_path = root / "package-observations.json"
            obs_path.write_bytes(_json_bytes(obs, sort_keys=False))
            index_dir = root / "indexes"

            first = open_or_build_observation_index(obs_path, index_dir=index_dir, expected_schema_version=1)
            first.db_path.write_bytes(b"corrupted-not-sqlite")

            rebuilt = open_or_build_observation_index(obs_path, index_dir=index_dir, expected_schema_version=1)
            rows, devices = rebuilt.query_torch_observations(platform="windows", gfx="gfx1100", channel="stable")
            self.assertEqual(len(rows), 2)
            self.assertIn(("packages-stable", "2.15.0+rocm10.2.0"), devices)

    def test_index_with_missing_lookup_tables_or_columns_is_rebuilt(self):
        mutations = (
            "DROP TABLE torch_observations",
            "DROP TABLE available_torch_devices",
            "ALTER TABLE torch_observations RENAME COLUMN version TO old_version",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obs_path = root / "package-observations.json"
            obs_path.write_bytes(_json_bytes(_sample_observations()))
            index_dir = root / "indexes"
            index = open_or_build_observation_index(obs_path, index_dir=index_dir, expected_schema_version=1)
            for statement in mutations:
                with self.subTest(statement=statement):
                    with closing(sqlite3.connect(index.db_path)) as conn:
                        conn.execute(statement)
                        conn.commit()
                    index = open_or_build_observation_index(obs_path, index_dir=index_dir, expected_schema_version=1)
                    rows, devices = index.query_torch_observations(platform="windows", gfx="gfx1100", channel="stable")
                    self.assertEqual(len(rows), 2)
                    self.assertIn(("packages-stable", "2.15.0+rocm10.2.0"), devices)

    def test_rejects_invalid_observations_json_and_schema_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_dir = root / "indexes"

            bad_json = root / "bad.json"
            bad_json.write_text('{"schema_version": 1, "packages": [}', encoding="utf-8")
            with self.assertRaises(ObservationIndexError):
                open_or_build_observation_index(bad_json, index_dir=index_dir, expected_schema_version=1)

            wrong_ver = root / "wrong-ver.json"
            wrong_ver.write_bytes(_json_bytes({**_sample_observations(), "schema_version": 99}))
            with self.assertRaises(ObservationIndexError):
                open_or_build_observation_index(wrong_ver, index_dir=index_dir, expected_schema_version=1)

    def test_bundle_stores_sqlite_index_outside_bundle_dir_and_skips_unused_snapshots(self):
        obs_bytes = _json_bytes(_sample_observations())
        matrix_bytes = _json_bytes({"schema_version": 2, "generated_at": "2026-12-11T17:01:44Z", "sources": {}, "targets": []})
        doc_bytes = _json_bytes({"schema_version": 2, "last_observed_at": "2026-12-11T17:01:44Z", "sources": {}, "products": [], "platforms": {"windows": {}, "linux": {}}, "framework_compatibility": []})
        vh_bytes = _json_bytes({"schema_version": 2, "generated_at": "2026-12-11T17:01:44Z", "sources": {}, "releases": [], "therock_gpu_support": []})
        ext_bytes = _json_bytes({"schema_version": 1, "generated_at": "2026-12-11T17:01:44Z", "sources": {}, "extensions": []})
        snap_bytes = _json_bytes({"schema_version": 1, "packages": {}})
        schema_bytes = _json_bytes({"properties": {"contract_version": {"const": 2}}})

        def _entry(aid, path, schema, sv, data):
            return {"id": aid, "path": path, "schema": schema, "schema_version": sv, "sha256": hashlib.sha256(data).hexdigest()}

        catalog_doc = {
            "schema_version": 2,
            "generated_at": "2026-12-11T17:01:44Z",
            "dimensions": {"distribution_families": ["therock"], "platforms": ["windows", "linux"], "channels": ["stable", "nightly"]},
            "artifacts": [
                _entry("package_observations", "data/package-observations.json", "schemas/package-observations.schema.json", 1, obs_bytes),
                _entry("compatibility_matrix", "data/matrix.json", "schemas/compatibility-matrix-v2.schema.json", 2, matrix_bytes),
                _entry("documentation", "data/documentation.json", "schemas/documentation-snapshot-v2.schema.json", 2, doc_bytes),
                _entry("version_history", "data/version-history.json", "schemas/version-history-v2.schema.json", 2, vh_bytes),
                _entry("extension_catalog", "data/extensions/catalog.json", "schemas/extension-catalog.schema.json", 1, ext_bytes),
                _entry("package_snapshots:nightly-linux", "data/therock/snapshots/nightly-linux.json", "schemas/package-snapshot.schema.json", 1, snap_bytes),
            ],
        }
        cat_bytes = _json_bytes(catalog_doc)
        files = {
            "data/catalog.json": cat_bytes,
            "data/package-observations.json": obs_bytes,
            "data/matrix.json": matrix_bytes,
            "data/documentation.json": doc_bytes,
            "data/version-history.json": vh_bytes,
            "data/extensions/catalog.json": ext_bytes,
            "data/therock/snapshots/nightly-linux.json": snap_bytes,
            "schemas/catalog-bundle-v2.schema.json": schema_bytes,
        }
        manifest = {
            "bundle_version": "2026.12.11",
            "contract_version": 2,
            "matrix_commit": "a" * 40,
            "generated_at": "2026-12-11T17:01:44Z",
            "manager_compatibility": {"min": "0.2.0"},
            "artifacts": [
                {"id": "catalog", "path": "data/catalog.json", "schema_version": 2, "sha256": hashlib.sha256(cat_bytes).hexdigest()},
                {"id": "package_observations", "path": "data/package-observations.json", "schema_version": 1, "sha256": hashlib.sha256(obs_bytes).hexdigest()},
                {"id": "compatibility_matrix", "path": "data/matrix.json", "schema_version": 2, "sha256": hashlib.sha256(matrix_bytes).hexdigest()},
                {"id": "documentation", "path": "data/documentation.json", "schema_version": 2, "sha256": hashlib.sha256(doc_bytes).hexdigest()},
                {"id": "version_history", "path": "data/version-history.json", "schema_version": 2, "sha256": hashlib.sha256(vh_bytes).hexdigest()},
                {"id": "extension_catalog", "path": "data/extensions/catalog.json", "schema_version": 1, "sha256": hashlib.sha256(ext_bytes).hexdigest()},
                {"id": "package_snapshots:nightly-linux", "path": "data/therock/snapshots/nightly-linux.json", "schema_version": 1, "sha256": hashlib.sha256(snap_bytes).hexdigest()},
                {"id": "schema:catalog-bundle-v2", "path": "schemas/catalog-bundle-v2.schema.json", "schema_version": 1, "sha256": hashlib.sha256(schema_bytes).hexdigest()},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            zip_path = root / "bundle-v2.zip"
            cache_dir = root / "cache"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("manifest.json", _json_bytes(manifest))
                for rel, data in files.items():
                    archive.writestr(rel, data)

            first_cat = ensure_catalog(bundle_path=zip_path, cache_dir=cache_dir)
            second_cat = ensure_catalog(bundle_path=zip_path, cache_dir=cache_dir)
            self.assertEqual(first_cat, second_cat)

            loaded = load_catalog(second_cat)
            obs_index = loaded["_package_observations"]
            self.assertIsInstance(obs_index, ObservationIndex)
            self.assertEqual(obs_index.db_path.parent, (cache_dir / "indexes").resolve())
            self.assertEqual(loaded["_package_snapshots"], {})

            cands = iter_candidates(loaded, platform="windows", gfx="gfx1100", channel="stable", python_tag="cp312")
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0]["torch_version"], "2.15.0+rocm10.2.0")

            # Tampering with snapshot still fails SHA-256 verification even when not JSON-loaded.
            (first_cat.parent / "therock" / "snapshots" / "nightly-linux.json").write_bytes(b"tampered")
            with self.assertRaises(CatalogError):
                load_catalog(first_cat)

    def test_streaming_reader_handles_small_chunk_boundaries_and_escapes(self):
        payload = {
            "generated_at": "2026-12-12T00:00:00Z",
            "packages": [
                {
                    "id": 'therock:windows:stable:torch:2.15.0+"escaped"\nline',
                    "notes": "unicode-\u2713-nested-[1,2,{\"k\":\"v\"}]",
                    "artifacts": [{"filename": "a\"b\\c.whl", "availability": "available"}],
                },
                {
                    "id": "therock:linux:nightly:torch:2.16.0",
                    "artifacts": [],
                },
            ],
            "schema_version": 1,
            "sources": {"packages-stable-windows": {"url": "https://example.test/whl/"}},
        }
        raw = json.dumps(payload, indent=2) + "\n"
        for chunk_size in (7, 13, 31, 64):
            with self.subTest(chunk_size=chunk_size):
                collected = []
                reader = _StreamingJsonReader(io.StringIO(raw), chunk_size=chunk_size)
                metadata, saw_packages = reader.read_observations(collected.append)
                self.assertTrue(saw_packages)
                self.assertEqual(metadata["schema_version"], 1)
                self.assertEqual(metadata["sources"], payload["sources"])
                self.assertEqual(collected, payload["packages"])

    def test_find_candidate_resolves_v2_candidate_id_from_sqlite_index(self):
        obs = _sample_observations()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obs_path = root / "package-observations.json"
            obs_path.write_bytes(_json_bytes(obs))
            index = open_or_build_observation_index(obs_path, index_dir=root / "indexes", expected_schema_version=1)
            catalog = {"schema_version": 2, "sources": {}, "targets": [], "_package_observations": index}
            target_id = "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100"
            found = find_candidate(catalog, target_id)
            self.assertEqual(found["id"], target_id)
            self.assertEqual(found["gfx"], "gfx1100")
            with self.assertRaises(CatalogError):
                find_candidate(catalog, "therock:windows:stable:torch:9.9.9:gfx1100")


if __name__ == "__main__":
    unittest.main()
