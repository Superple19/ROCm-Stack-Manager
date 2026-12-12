"""Read and filter local ROCm Evidence Matrix catalog snapshots."""

import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen
from urllib.parse import unquote

from .. import __version__
from .profile import (
    ProfileError,
    build_profile_package_specs,
    evaluate_candidate,
    load_bundled_comfyui_extension_profiles,
    load_bundled_comfyui_profile,
    load_profile,
)
from .identity import candidate_hash
from .observation_index import (
    ObservationIndex,
    ObservationIndexError,
    canonical_sha256_file,
    canonical_sha256_stream,
    open_or_build_observation_index,
    sha256_file,
)
from .platforms import SUPPORTED_PLATFORMS
from packaging.version import InvalidVersion, Version


class CatalogError(ValueError):
    """Raised when a Matrix catalog cannot be loaded or interpreted."""


MATRIX_CATALOG_URL_ENV = "ROCM_MATRIX_CATALOG_URL"
_SHA256_LENGTH = 64
BUNDLE_CONTRACT_VERSION = 2
SUPPORTED_BUNDLE_CONTRACT_VERSIONS = frozenset({2})
BUNDLE_MANIFEST_PATH = "manifest.json"
BUNDLE_MANIFEST_SCHEMA_PATH = "schemas/catalog-bundle-v2.schema.json"
BUNDLE_MANIFEST_SCHEMA_PATHS = {
    2: "schemas/catalog-bundle-v2.schema.json",
}
BUNDLE_CACHE_POINTER = "bundle-current.json"
REQUIRED_BUNDLE_ARTIFACT_IDS = {
    "catalog",
    "package_observations",
    "compatibility_matrix",
    "documentation",
    "version_history",
    "extension_catalog",
}
REQUIRED_BUNDLE_ARTIFACT_IDS_BY_CONTRACT = {
    2: REQUIRED_BUNDLE_ARTIFACT_IDS,
}


def _is_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _catalog_root(catalog_path):
    if catalog_path.parent.name == "v2" and catalog_path.parent.parent.name == "data":
        return catalog_path.parent.parent.parent
    if catalog_path.parent.name == "data":
        return catalog_path.parent.parent
    return catalog_path.parent


def _observation_index_dir(catalog_path):
    root = _catalog_root(catalog_path)
    if root.parent.name == "bundles" and _is_sha256(root.name):
        return root.parent.parent / "indexes"
    return default_catalog_cache_dir() / "indexes"


def _validate_catalog_index(document):
    if not isinstance(document, dict) or document.get("schema_version") not in {1, 2}:
        raise CatalogError("Matrix catalog has an unsupported schema version")
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, list):
        raise CatalogError("Matrix catalog has no artifact list")
    seen = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict) or not all(
            isinstance(artifact.get(field), str)
            for field in ("id", "path", "schema")
        ) or not isinstance(artifact.get("schema_version"), int):
            raise CatalogError("Matrix catalog contains an invalid artifact entry")
        if artifact["id"] in seen:
            raise CatalogError(f"Matrix catalog contains duplicate artifact: {artifact['id']}")
        seen.add(artifact["id"])
        digest = artifact.get("sha256")
        if not _is_sha256(digest):
            raise CatalogError(f"Matrix catalog artifact has no valid SHA-256: {artifact['id']}")
        _safe_relative_path(artifact["path"])


def _validate_matrix_document(document):
    if not isinstance(document, dict) or document.get("schema_version") not in {1, 2}:
        raise CatalogError("compatibility matrix has an unsupported schema version")
    if not isinstance(document.get("targets"), list):
        raise CatalogError("compatibility matrix has no targets")
    for target in document["targets"]:
        if not isinstance(target, dict) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", str(target.get("gfx", ""))):
            raise CatalogError("compatibility matrix contains an invalid GFX target")
        platforms = target.get("platforms")
        if not isinstance(platforms, dict):
            raise CatalogError(f"compatibility matrix has invalid platforms for {target['gfx']}")
        for platform_record in platforms.values():
            if not isinstance(platform_record, dict):
                raise CatalogError(f"compatibility matrix has an invalid platform record for {target['gfx']}")
            channels = platform_record.get("package_channels", {})
            if not isinstance(channels, dict):
                raise CatalogError(f"compatibility matrix has invalid package channels for {target['gfx']}")
            for channel, details in channels.items():
                if not isinstance(details, dict) or not isinstance(details.get("source_id"), str):
                    raise CatalogError(f"compatibility matrix has invalid {channel} package evidence for {target['gfx']}")
                if "torchaudio_version" not in details:
                    raise CatalogError(f"compatibility matrix lacks TorchAudio evidence for {target['gfx']} / {channel}")
                for field in ("rocm_device_version", "torch_device_version", "torchvision_device_version", "torchaudio_version"):
                    if details[field] is not None and not isinstance(details[field], str):
                        raise CatalogError(f"compatibility matrix has invalid {field} for {target['gfx']} / {channel}")
                if "all_device_packages_available" in details and not isinstance(details["all_device_packages_available"], bool):
                    raise CatalogError(f"compatibility matrix has invalid availability for {target['gfx']} / {channel}")


def _cached_bundle_path(cache_root):
    pointer_path = cache_root / BUNDLE_CACHE_POINTER
    if not pointer_path.is_file():
        return None
    try:
        pointer = _read_json(pointer_path)
        if not isinstance(pointer, dict):
            raise CatalogError("Matrix bundle cache pointer must be an object")
        if pointer.get("schema_version") != 1:
            raise CatalogError("unsupported Matrix bundle cache pointer")
        bundle_hash = pointer.get("bundle_sha256")
        if not _is_sha256(bundle_hash):
            raise CatalogError("Matrix bundle cache pointer has no bundle hash")
        relative = _safe_relative_path(pointer.get("path"))
        if relative.parts[:1] != ("bundles",) or relative.name != bundle_hash:
            raise CatalogError("Matrix bundle cache pointer has an invalid path")
        root = (cache_root / relative).resolve()
        root.relative_to((cache_root / "bundles").resolve())
        manifest = _read_json(root / BUNDLE_MANIFEST_PATH)
        if not isinstance(manifest, dict):
            raise CatalogError("Matrix bundle manifest must be an object")
        if manifest.get("bundle_version") != pointer.get("bundle_version"):
            raise CatalogError("Matrix bundle cache pointer version mismatch")
        return _verify_bundle_directory(root)
    except (CatalogError, OSError, ValueError):
        return None


def _validate_cached_bundle(catalog_path, *, verified_digests=None):
    document = _read_json(catalog_path)
    if "targets" in document:
        _validate_matrix_document(document)
        return
    _validate_catalog_index(document)
    root = _catalog_root(catalog_path)
    has_observations = any(item["id"] == "package_observations" for item in document["artifacts"])
    index_dir = _observation_index_dir(catalog_path) if has_observations else None
    digests = verified_digests or {}
    for artifact in document["artifacts"]:
        artifact_path = (root / _safe_relative_path(artifact["path"])).resolve()
        try:
            artifact_path.relative_to(root.resolve())
        except ValueError as error:
            raise CatalogError(f"Matrix artifact escapes cache root: {artifact['path']}") from error
        if not artifact_path.is_file():
            raise CatalogError(f"Matrix artifact is missing: {artifact['path']}")
        digest = digests.get(artifact_path) or canonical_sha256_file(artifact_path)
        if digest != artifact["sha256"]:
            raise CatalogError(f"Matrix artifact hash mismatch: {artifact['id']}")
        if artifact["id"] == "package_observations":
            try:
                open_or_build_observation_index(
                    artifact_path,
                    index_dir=index_dir,
                    expected_sha256=artifact["sha256"],
                    expected_schema_version=artifact["schema_version"],
                )
            except ObservationIndexError as error:
                raise CatalogError(f"invalid package observations catalog: {error}") from error
            continue
        if has_observations and artifact["id"].startswith("package_snapshots:"):
            continue
        artifact_document = _read_json(artifact_path)
        if not isinstance(artifact_document, dict):
            raise CatalogError(f"Matrix artifact is not a JSON object: {artifact['id']}")
        if artifact_document.get("schema_version") != artifact["schema_version"]:
            raise CatalogError(f"Matrix artifact schema version mismatch: {artifact['id']}")
        if artifact["id"].startswith("package_snapshots:") and not isinstance(artifact_document.get("packages"), dict):
            raise CatalogError(f"Matrix package snapshot has no package map: {artifact['id']}")
        if artifact["id"] == "extension_catalog" and not isinstance(artifact_document.get("extensions"), list):
            raise CatalogError("Matrix extension catalog has no extension list")
    matrix_artifact = next((item for item in document["artifacts"] if item["id"] == "compatibility_matrix"), None)
    if matrix_artifact is None:
        raise CatalogError("catalog does not reference a compatibility matrix")
    _validate_matrix_document(_read_json(root / _safe_relative_path(matrix_artifact["path"])))


def _validate_bundle_manifest(root, manifest, schema=None):
    if not isinstance(manifest, dict):
        raise CatalogError("Matrix bundle manifest must be a JSON object")
    required = {
        "bundle_version",
        "contract_version",
        "matrix_commit",
        "generated_at",
        "artifacts",
        "manager_compatibility",
    }
    if not required.issubset(manifest):
        raise CatalogError("Matrix bundle manifest is missing required fields")
    contract_version = manifest["contract_version"]
    if contract_version not in SUPPORTED_BUNDLE_CONTRACT_VERSIONS:
        raise CatalogError(f"unsupported Matrix bundle contract: {contract_version!r}")
    if not re.fullmatch(r"\d{4}\.\d{2}\.\d{2}", str(manifest["bundle_version"])):
        raise CatalogError("Matrix bundle version is invalid")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest["matrix_commit"])):
        raise CatalogError("Matrix bundle commit is not a full Git SHA")
    try:
        datetime.fromisoformat(str(manifest["generated_at"]).replace("Z", "+00:00"))
    except ValueError as error:
        raise CatalogError("Matrix bundle generated_at is not an ISO-8601 timestamp") from error
    compatibility = manifest["manager_compatibility"]
    minimum = compatibility.get("min") if isinstance(compatibility, dict) else None
    try:
        if Version(__version__) < Version(str(minimum)):
            raise CatalogError(f"Matrix bundle requires Manager {minimum} or newer")
    except InvalidVersion as error:
        raise CatalogError("Matrix bundle manager compatibility is invalid") from error
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, list):
        raise CatalogError("Matrix bundle manifest has no artifact list")
    ids = set()
    paths = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise CatalogError("Matrix bundle contains an invalid artifact entry")
        artifact_id = artifact.get("id")
        relative = _safe_relative_path(artifact.get("path"))
        digest = artifact.get("sha256")
        if not isinstance(artifact_id, str) or not artifact_id:
            raise CatalogError("Matrix bundle artifact has no ID")
        if not isinstance(artifact.get("schema_version"), int):
            raise CatalogError(f"Matrix bundle artifact has no schema version: {artifact_id}")
        if not _is_sha256(digest):
            raise CatalogError(f"Matrix bundle artifact has no valid SHA-256: {artifact_id}")
        relative_key = relative.as_posix()
        if artifact_id in ids or relative_key in paths:
            raise CatalogError("Matrix bundle contains duplicate artifact IDs or paths")
        ids.add(artifact_id)
        paths.add(relative_key)
    required_ids = REQUIRED_BUNDLE_ARTIFACT_IDS_BY_CONTRACT[contract_version]
    if not required_ids.issubset(ids):
        raise CatalogError("Matrix bundle is missing a required artifact")
    schema_path = BUNDLE_MANIFEST_SCHEMA_PATHS[contract_version]
    if schema is None:
        schema = _read_json(root / schema_path)
    if not isinstance(schema, dict):
        raise CatalogError("Matrix bundle manifest schema must be a JSON object")
    if schema.get("properties", {}).get("contract_version", {}).get("const") != contract_version:
        raise CatalogError(f"Matrix bundle manifest schema does not describe contract v{contract_version}")
    return artifacts


def _verify_bundle_directory(root):
    root = Path(root).expanduser().resolve()
    manifest = _read_json(root / BUNDLE_MANIFEST_PATH)
    artifacts = _validate_bundle_manifest(root, manifest)
    schema_path = BUNDLE_MANIFEST_SCHEMA_PATHS[manifest["contract_version"]]
    expected = {BUNDLE_MANIFEST_PATH, schema_path}
    expected.update(artifact["path"] for artifact in artifacts)
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual != expected:
        raise CatalogError("Matrix bundle files do not match its manifest")
    verified_digests = {}
    for artifact in artifacts:
        path = (root / _safe_relative_path(artifact["path"])).resolve()
        digest = canonical_sha256_file(path)
        if digest != artifact["sha256"]:
            raise CatalogError(f"Matrix bundle artifact hash mismatch: {artifact['id']}")
        verified_digests[path] = digest
    catalog_entry = next((item for item in artifacts if item["id"] == "catalog"), None)
    if catalog_entry is None:
        raise CatalogError("Matrix bundle has no catalog artifact")
    catalog_path = root / _safe_relative_path(catalog_entry["path"])
    _validate_cached_bundle(catalog_path, verified_digests=verified_digests)
    return catalog_path


def _verify_bundle_archive(path, cache_dir=None):
    path = Path(path).expanduser().resolve()
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise CatalogError("Matrix bundle contains duplicate ZIP entries")
            safe_names = {_safe_relative_path(name).as_posix() for name in names}
            manifest = json.loads(archive.read(BUNDLE_MANIFEST_PATH).decode("utf-8"))
            contract_version = manifest.get("contract_version") if isinstance(manifest, dict) else None
            if contract_version not in BUNDLE_MANIFEST_SCHEMA_PATHS:
                raise CatalogError(f"unsupported Matrix bundle contract: {contract_version!r}")
            schema_path = BUNDLE_MANIFEST_SCHEMA_PATHS[contract_version]
            schema = json.loads(archive.read(schema_path).decode("utf-8"))
            artifacts = _validate_bundle_manifest(None, manifest, schema=schema)
            expected = {BUNDLE_MANIFEST_PATH, schema_path}
            expected.update(artifact["path"] for artifact in artifacts)
            if safe_names != expected:
                raise CatalogError("Matrix bundle ZIP files do not match its manifest")
            for artifact in artifacts:
                with archive.open(artifact["path"]) as stream:
                    if canonical_sha256_stream(stream) != artifact["sha256"]:
                        raise CatalogError(f"Matrix bundle artifact hash mismatch: {artifact['id']}")
            bundle_hash = sha256_file(path)
            cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else default_catalog_cache_dir()
            destination = cache_root / "bundles" / bundle_hash
            if destination.is_dir():
                try:
                    return _verify_bundle_directory(destination)
                except CatalogError:
                    shutil.rmtree(destination, ignore_errors=True)
            staging_parent = cache_root / "bundles"
            staging_parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".bundle-", dir=str(staging_parent)))
            try:
                for name in sorted(expected):
                    target = staging / _safe_relative_path(name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as source_stream, target.open("wb") as target_stream:
                        shutil.copyfileobj(source_stream, target_stream, 1024 * 1024)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging, destination)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            return _verify_bundle_directory(destination)
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CatalogError(f"cannot read Matrix catalog bundle: {path}") from error


def _ensure_local_bundle(path, cache_dir=None):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        return _verify_bundle_directory(path)
    if path.is_file():
        return _verify_bundle_archive(path, cache_dir=cache_dir)
    raise CatalogError(f"Matrix catalog bundle does not exist: {path}")


def default_catalog_cache_dir():
    """Return the per-user cache directory for validated Matrix data."""

    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
    else:
        root = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(root) / "rocm-stack-manager" / "matrix"


def _download_bytes(url, timeout=30):
    headers = {"User-Agent": "rocm-stack-manager/catalog"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.lower().startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except (OSError, HTTPError, URLError) as error:
        raise CatalogError(
            f"cannot fetch Matrix catalog source {url}: {error}; "
            "use --catalog/--catalog-bundle for an offline source or set "
            "ROCM_MATRIX_CATALOG_URL to a versioned Matrix Release asset"
        ) from error


def _write_bytes_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise CatalogError("Matrix catalog contains an invalid artifact path")
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or any(part in {".", ".."} for part in relative.parts):
        raise CatalogError(f"Matrix catalog contains an unsafe artifact path: {value}")
    return relative


def _download_bundle(url, cache_root):
    if not url.lower().startswith("https://"):
        raise CatalogError("Matrix catalog URL must use HTTPS")
    cache_root.mkdir(parents=True, exist_ok=True)
    download_dir = cache_root / ".downloads"
    download_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".matrix-bundle-",
        suffix=".zip",
        dir=str(download_dir),
    )
    temporary = Path(temporary_name)
    try:
        content = _download_bytes(url)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        catalog_path = _ensure_local_bundle(temporary, cache_dir=cache_root)
        bundle_root = _catalog_root(catalog_path)
        manifest = _read_json(bundle_root / BUNDLE_MANIFEST_PATH)
        bundle_hash = hashlib.sha256(content).hexdigest()
        relative_root = bundle_root.relative_to(cache_root).as_posix()
        pointer = {
            "schema_version": 1,
            "source": url,
            "bundle_version": manifest["bundle_version"],
            "bundle_sha256": bundle_hash,
            "path": relative_root,
            "cached_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        _write_bytes_atomic(
            cache_root / BUNDLE_CACHE_POINTER,
            (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        return catalog_path
    except CatalogError:
        raise
    except (OSError, KeyError) as error:
        raise CatalogError(f"cannot cache Matrix catalog bundle from {url}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def ensure_catalog(
    path=None,
    *,
    bundle_path=None,
    cache_dir=None,
    base_url=None,
    refresh=False,
):
    """Resolve an explicit catalog or a versioned Matrix release bundle.

    Explicit paths never perform network access. A configured release URL is
    downloaded only when no verified bundle cache exists or refresh is set.
    """

    if path is not None and bundle_path is not None:
        raise CatalogError("--catalog and --catalog-bundle cannot be used together")
    if bundle_path is not None:
        return _ensure_local_bundle(bundle_path, cache_dir=cache_dir)
    if path is not None:
        return Path(path).expanduser().resolve()

    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else default_catalog_cache_dir()
    source = str(base_url or os.environ.get(MATRIX_CATALOG_URL_ENV) or "").strip()
    if not refresh:
        cached_bundle = _cached_bundle_path(cache_root)
        if cached_bundle is not None:
            return cached_bundle
    if not source:
        raise CatalogError(
            "no Matrix Release bundle URL configured; use --catalog, "
            "--catalog-bundle, or --catalog-url"
        )
    return _download_bundle(source, cache_root)


def _read_json(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as error:
        raise CatalogError(f"cannot read catalog: {path}") from error
    except json.JSONDecodeError as error:
        raise CatalogError(f"invalid JSON catalog: {path}") from error


def load_catalog(path):
    """Load a Matrix index or matrix snapshot from a local path.

    A Matrix ``data/catalog.json`` is an index of generated artifacts. The
    manager consumes its ``compatibility_matrix`` artifact automatically, so
    callers may also pass ``data/matrix.json`` directly.
    """

    catalog_path = Path(path).expanduser().resolve()
    document = _read_json(catalog_path)
    if "targets" in document:
        _validate_matrix_document(document)
        document.setdefault("_package_snapshots", {})
        document.setdefault("_historical_candidates", [])
        document.setdefault("_collection_statuses", None)
        document["_catalog_generated_at"] = document.get("generated_at")
        _attach_profile(document, catalog_path)
        return document

    _validate_cached_bundle(catalog_path)
    artifacts = document.get("artifacts", [])
    matrix_artifact = next(
        (item for item in artifacts if item.get("id") == "compatibility_matrix"),
        None,
    )
    if not matrix_artifact or not matrix_artifact.get("path"):
        raise CatalogError("catalog does not reference a compatibility matrix")

    relative_path = Path(matrix_artifact["path"])
    root = _catalog_root(catalog_path)
    path_candidates = [root / relative_path, catalog_path.parent / relative_path]
    matrix_path = next((candidate.resolve() for candidate in path_candidates if candidate.is_file()), None)
    if matrix_path is None:
        raise CatalogError(f"compatibility matrix is missing: {path_candidates[0].resolve()}")
    matrix = _read_json(matrix_path)
    if not isinstance(matrix.get("targets"), list):
        raise CatalogError(f"compatibility matrix has no targets: {matrix_path}")
    matrix["_package_snapshots"] = {}
    matrix["_historical_candidates"] = []
    matrix["_package_observations"] = None
    matrix["_collection_statuses"] = None
    matrix["_catalog_generated_at"] = document.get("generated_at")
    matrix["_extension_catalog"] = {
        "schema_version": 1,
        "generated_at": matrix.get("generated_at"),
        "sources": {},
        "extensions": [],
    }
    _attach_profile(matrix, catalog_path)
    has_observations = any(item.get("id") == "package_observations" for item in artifacts)
    index_dir = _observation_index_dir(catalog_path) if has_observations else None
    for artifact in artifacts:
        artifact_id = artifact.get("id", "")
        if not artifact.get("path"):
            continue
        if artifact_id == "package_observations":
            pass
        elif artifact_id.startswith("package_snapshots:"):
            if has_observations:
                continue
        elif artifact_id == "extension_catalog" or artifact_id.startswith("collection_status:"):
            pass
        else:
            continue
        artifact_path_candidates = [root / Path(artifact["path"]), catalog_path.parent / Path(artifact["path"])]
        artifact_path = next(
            (candidate.resolve() for candidate in artifact_path_candidates if candidate.is_file()),
            None,
        )
        if not artifact_path:
            continue
        if artifact_id == "package_observations":
            try:
                matrix["_package_observations"] = open_or_build_observation_index(
                    artifact_path,
                    index_dir=index_dir,
                    expected_sha256=artifact.get("sha256"),
                    expected_schema_version=artifact.get("schema_version"),
                )
            except ObservationIndexError as error:
                raise CatalogError(f"invalid package observations catalog: {error}") from error
        elif artifact_id.startswith("package_snapshots:"):
            matrix["_package_snapshots"][artifact_id] = _read_json(artifact_path)
        elif artifact_id == "extension_catalog":
            matrix["_extension_catalog"] = _read_json(artifact_path)
        elif artifact_id.startswith("collection_status:"):
            if matrix["_collection_statuses"] is None:
                matrix["_collection_statuses"] = {}
            matrix["_collection_statuses"][artifact_id] = _read_json(artifact_path)
    return matrix


def _attach_profile(catalog, catalog_path):
    roots = []
    if catalog_path.parent.name == "data":
        roots.append(catalog_path.parent.parent)
    roots.append(catalog_path.parent)
    for root in roots:
        profile_path = root / "profiles" / "comfyui" / "profile.json"
        if not profile_path.is_file():
            continue
        try:
            catalog["_comfyui_profile"] = load_profile(profile_path)
        except ProfileError as error:
            raise CatalogError(str(error)) from error
        catalog["_comfyui_profile_path"] = str(profile_path)
        extension_profiles = {}
        extension_root = profile_path.parent / "extensions"
        for extension_path in sorted(extension_root.glob("*.json")):
            document = _read_json(extension_path)
            if document.get("id", "").startswith("comfyui."):
                extension_profiles[document["id"].removeprefix("comfyui.")] = document
        catalog["_comfyui_extension_profiles"] = extension_profiles
        return
    try:
        catalog["_comfyui_profile"] = load_bundled_comfyui_profile()
        catalog["_comfyui_profile_path"] = "bundled:comfyui/profile.json"
        catalog["_comfyui_extension_profiles"] = load_bundled_comfyui_extension_profiles()
    except ProfileError as error:
        raise CatalogError(str(error)) from error


def _candidate_id(platform, channel, gfx, rocm_version, torch_version, torchvision_version, torchaudio_version):
    values = (
        platform,
        channel,
        gfx,
        rocm_version or "unknown",
        torch_version or "unknown",
        torchvision_version or "unknown",
        torchaudio_version or "unknown",
    )
    return "therock:" + ":".join(str(value).replace(":", "_") for value in values)


def _python_compatibility(catalog, platform, channel, gfx, python_tag, expected_versions):
    if platform not in SUPPORTED_PLATFORMS:
        return "unknown"
    if not python_tag:
        return "unknown"
    snapshots = catalog.get("_package_snapshots", {})
    snapshot = snapshots.get(f"package_snapshots:{channel}-{platform}")
    if not snapshot and platform == "windows":
        snapshot = snapshots.get(f"package_snapshots:{channel}")
    if not snapshot:
        return "unknown"
    if not expected_versions or any(not version for version in expected_versions.values()):
        return "incompatible"
    platform_tag = "win_amd64" if platform == "windows" else "linux_x86_64"
    for package_name, expected_version in expected_versions.items():
        artifacts = snapshot.get("packages", {}).get(package_name)
        if not isinstance(artifacts, list) or not artifacts:
            return "incompatible"
        if not any(
            isinstance(item, dict)
            and item.get("version") == expected_version
            and item.get("python_tag") in {python_tag, "py3", "source"}
            and item.get("platform_tag") in {platform_tag, "any", "source"}
            for item in artifacts
        ):
            return "incompatible"
    return "compatible"


def _candidate_from_channel(target, platform, channel, details, catalog, python_tag):
    rocm_version = details.get("rocm_device_version")
    torch_version = details.get("torch_device_version")
    torchvision_version = details.get("torchvision_device_version")
    torchaudio_version = details.get("torchaudio_version")
    available = bool(details.get("all_device_packages_available"))
    source_id = details.get("source_id")
    source = (catalog.get("sources") or {}).get(source_id, {})
    package_specs = []
    if target["gfx"] and torch_version:
        package_specs.append(f"torch[device-{target['gfx']}]=={torch_version}")
    elif torch_version:
        package_specs.append(f"torch=={torch_version}")
    if target["gfx"] and torchvision_version:
        package_specs.append(f"torchvision[device-{target['gfx']}]=={torchvision_version}")
    elif torchvision_version:
        package_specs.append(f"torchvision=={torchvision_version}")
    if torchaudio_version:
        package_specs.append(f"torchaudio=={torchaudio_version}")
    expected_versions = {
        "rocm": rocm_version,
        "rocm-sdk-core": rocm_version,
        "rocm-sdk-libraries": rocm_version,
        f"rocm-sdk-device-{target['gfx']}": rocm_version,
        "torch": torch_version,
        f"amd-torch-device-{target['gfx']}": torch_version,
        "torchvision": torchvision_version,
        f"amd-torchvision-device-{target['gfx']}": torchvision_version,
        "torchaudio": torchaudio_version,
    }
    candidate = {
        "id": _candidate_id(
            platform,
            channel,
            target["gfx"],
            rocm_version,
            torch_version,
            torchvision_version,
            torchaudio_version,
        ),
        "distribution_family": "therock",
        "platform": platform,
        "channel": channel,
        "gfx": target["gfx"],
        "rocm_version": rocm_version,
        "torch_version": torch_version,
        "torchvision_version": torchvision_version,
        "torchaudio_version": torchaudio_version,
        "source_id": source_id,
        "index_url": source.get("url"),
        "package_specs": package_specs,
        "candidate_kind": (
            "installable"
            if available and package_specs
            else "artifact_only"
            if available
            else "unavailable"
        ),
        "artifact_available": available,
        "status": "artifact_available" if available else "artifact_unavailable",
        "lifecycle": "current",
        "python_tag": python_tag,
        "python_compatibility": _python_compatibility(
            catalog, platform, channel, target["gfx"], python_tag, expected_versions
        ),
        "resolver_status": "not_collected",
    }
    if available:
        candidate["candidate_kind"] = "artifact_only"
    profile_status, profile_warnings, profile_id = evaluate_candidate(
        candidate, catalog.get("_comfyui_profile")
    )
    candidate.update(
        {
            "profile_id": profile_id,
            "profile_status": profile_status,
            "profile_warnings": list(profile_warnings),
        }
    )
    candidate["candidate_hash"] = candidate_hash(candidate)
    return candidate


def _historical_candidate(candidate, gfx, python_tag, catalog):
    gfx_targets = set(candidate.get("available_gfx_targets") or candidate.get("gfx_targets") or [])
    if gfx not in gfx_targets:
        return None
    python_tags = set(candidate.get("python_tags") or [])
    if not python_tag:
        python_compatibility = "unknown"
    elif not python_tags:
        python_compatibility = "unknown"
    else:
        python_compatibility = "compatible" if python_tag in python_tags else "incompatible"
    artifact_available = bool(candidate.get("artifact_available"))
    evidence_status = candidate.get("evidence_status") or {}
    wheel_urls = list(candidate.get("wheel_urls") or [])
    rocm_version = candidate.get("rocm_version")
    distribution_family = candidate.get("distribution_family", "legacy")
    package_specs = []
    index_url = None
    if distribution_family == "legacy" and rocm_version:
        marker = f"/rocm-rel-{rocm_version}/"
        source_url = next(
            (
                url.rsplit("/", 1)[0] + f"/rocm-{rocm_version}.tar.gz"
                for url in wheel_urls
                if marker in unquote(url)
            ),
            None,
        )
        if source_url and source_url not in wheel_urls:
            wheel_urls.insert(0, source_url)
    elif distribution_family == "therock":
        torch_version = candidate.get("torch_version")
        torchvision_version = candidate.get("torchvision_version")
        torchaudio_version = candidate.get("torchaudio_version")
        source = (catalog.get("sources") or {}).get(candidate.get("source_id"), {})
        index_url = source.get("url")
        if all((torch_version, torchvision_version, torchaudio_version, gfx)):
            package_specs = [
                f"torch[device-{gfx}]=={torch_version}",
                f"torchvision[device-{gfx}]=={torchvision_version}",
                f"torchaudio=={torchaudio_version}",
            ]
    install_source_available = bool(
        wheel_urls or (distribution_family == "therock" and package_specs and index_url)
    )
    therock_installable = bool(
        distribution_family == "therock"
        and install_source_available
        and candidate.get("platform") in SUPPORTED_PLATFORMS
        and candidate.get("channel")
        and gfx
        and python_tag
        and python_compatibility == "compatible"
    )
    candidate_result = {
        "id": candidate.get("id"),
        "distribution_family": distribution_family,
        "platform": candidate.get("platform"),
        "channel": candidate.get("channel"),
        "gfx": gfx,
        "rocm_version": rocm_version,
        "torch_version": candidate.get("torch_version"),
        "torchvision_version": candidate.get("torchvision_version"),
        "torchaudio_version": candidate.get("torchaudio_version"),
        "source_id": candidate.get("source_id"),
        "artifact_available": artifact_available,
        "status": "artifact_available" if artifact_available else "artifact_unavailable",
        "lifecycle": "historical" if distribution_family == "legacy" else candidate.get("lifecycle", "historical"),
        "python_tag": python_tag,
        "python_compatibility": python_compatibility,
        "resolver_status": evidence_status.get("resolver", "not_collected"),
        "wheel_urls": wheel_urls,
        "package_specs": package_specs,
        "index_url": index_url,
        "candidate_kind": (
            "installable"
            if artifact_available
            and (
                therock_installable
                if distribution_family == "therock"
                else install_source_available
            )
            else "artifact_only"
            if artifact_available
            else "unavailable"
        ),
    }
    profile_status, profile_warnings, profile_id = evaluate_candidate(
        candidate_result, catalog.get("_comfyui_profile")
    )
    candidate_result.update(
        {
            "profile_id": profile_id,
            "profile_status": profile_status,
            "profile_warnings": list(profile_warnings),
        }
    )
    candidate_result["candidate_hash"] = candidate_hash(candidate_result)
    return candidate_result


def _candidate_package_key(candidate):
    return (
        candidate.get("distribution_family"),
        candidate.get("platform"),
        candidate.get("channel"),
        candidate.get("gfx"),
        candidate.get("rocm_version"),
        candidate.get("torch_version"),
        candidate.get("torchvision_version"),
        candidate.get("torchaudio_version"),
    )


def _build_v2_candidate(
    catalog,
    sources,
    *,
    rec_id,
    platform,
    channel_value,
    gfx,
    rocm_version_value,
    torch_version,
    source_id,
    record_kind,
    availability,
    is_latest,
    has_available_artifacts,
    available_py_tags,
    observed_py_tags,
    device_observed,
    python_tag,
):
    if not python_tag:
        python_compatibility = "unknown"
    elif available_py_tags:
        python_compatibility = (
            "compatible" if (python_tag in available_py_tags or "py3" in available_py_tags) else "incompatible"
        )
    else:
        hist_tags = set(observed_py_tags)
        if not hist_tags:
            python_compatibility = "unknown"
        else:
            python_compatibility = "compatible" if python_tag in hist_tags else "incompatible"

    source = sources.get(source_id) or (catalog.get("sources") or {}).get(source_id) or {}
    index_url = source.get("url")
    artifact_available = availability == "available" and bool(has_available_artifacts) and device_observed
    package_specs = (
        build_profile_package_specs(
            catalog.get("_comfyui_profile"),
            gfx=gfx,
            torch_version=torch_version,
        )
        if torch_version and gfx and index_url and record_kind == "active"
        else []
    )
    installable = bool(
        artifact_available
        and record_kind == "active"
        and package_specs
        and index_url
        and platform in SUPPORTED_PLATFORMS
        and python_tag
        and python_compatibility == "compatible"
    )
    candidate = {
        "id": f"{rec_id}:{gfx}",
        "distribution_family": "therock",
        "platform": platform,
        "channel": channel_value,
        "gfx": gfx,
        "rocm_version": rocm_version_value,
        "torch_version": torch_version,
        "torchvision_version": None,
        "torchaudio_version": None,
        "source_id": source_id,
        "index_url": index_url,
        "package_specs": package_specs,
        "wheel_urls": [],
        "artifact_available": artifact_available,
        "availability": availability,
        "is_latest": bool(is_latest),
        "record_kind": record_kind,
        "status": "artifact_available" if artifact_available else "artifact_unavailable",
        "lifecycle": "current" if artifact_available else "historical",
        "python_tag": python_tag,
        "python_compatibility": python_compatibility,
        "resolver_status": "not_collected",
        "candidate_kind": (
            "installable"
            if installable
            else "artifact_only"
            if artifact_available
            else "unavailable"
        ),
    }
    profile_status, profile_warnings, profile_id = evaluate_candidate(
        candidate, catalog.get("_comfyui_profile")
    )
    candidate.update(
        {
            "profile_id": profile_id,
            "profile_status": profile_status,
            "profile_warnings": list(profile_warnings),
        }
    )
    candidate["candidate_hash"] = candidate_hash(candidate)
    return candidate


def _v2_observation_index_candidates(
    catalog,
    observation_index,
    *,
    platform,
    gfx,
    channel,
    rocm_version,
    python_tag,
    include_unavailable,
    include_incompatible,
    include_fn,
):
    if not gfx:
        return []
    torch_rows, available_devices = observation_index.query_torch_observations(
        platform=platform,
        gfx=gfx,
        channel=channel,
        rocm_version=rocm_version,
    )
    results = []
    for row in torch_rows:
        record_kind = row["record_kind"] or "active"
        torch_version = row["version"]
        source_id = row["source_id"]
        device_observed = (source_id, torch_version) in available_devices
        if record_kind == "historical":
            observed_gfx_targets = set(json.loads(row["observed_gfx_targets_json"]))
            if gfx not in observed_gfx_targets:
                continue
        elif not device_observed:
            continue

        candidate = _build_v2_candidate(
            catalog,
            observation_index.sources,
            rec_id=row["id"],
            platform=platform,
            channel_value=row["channel"],
            gfx=gfx,
            rocm_version_value=row["rocm_version"],
            torch_version=torch_version,
            source_id=source_id,
            record_kind=record_kind,
            availability=row["availability"] or "unknown",
            is_latest=bool(row["is_latest"]),
            has_available_artifacts=bool(row["has_available_artifacts"]),
            available_py_tags=set(json.loads(row["available_python_tags_json"])),
            observed_py_tags=json.loads(row["observed_python_tags_json"]),
            device_observed=device_observed,
            python_tag=python_tag,
        )
        if (
            (include_unavailable or candidate["artifact_available"])
            and (include_incompatible or candidate["python_compatibility"] != "incompatible")
            and include_fn(candidate)
        ):
            results.append(candidate)
    return results


def _v2_observation_candidates(
    catalog,
    observations,
    *,
    platform,
    gfx,
    channel,
    rocm_version,
    python_tag,
    include_unavailable,
    include_incompatible,
    include_fn,
):
    sources = observations.get("sources") or {}
    packages = observations.get("packages") or ()
    # Exact (source_id, gfx, version) availability map for amd-torch-device-<gfx> — NO OR fallback.
    available_device_versions = set()
    for rec in packages:
        pkg_name = rec.get("package_name", "")
        if not pkg_name.startswith("amd-torch-device-"):
            continue
        if rec.get("record_kind") != "active" or rec.get("availability") != "available":
            continue
        rec_gfx = pkg_name.removeprefix("amd-torch-device-")
        available_device_versions.add((rec.get("source_id"), rec_gfx, rec.get("version")))

    results = []
    for rec in packages:
        if rec.get("distribution_family") != "therock" or rec.get("package_name") != "torch":
            continue
        if rec.get("platform") != platform:
            continue
        if channel and rec.get("channel") != channel:
            continue
        if rocm_version and rec.get("rocm_version") != rocm_version:
            continue
        if not gfx:
            continue

        record_kind = rec.get("record_kind", "active")
        availability = rec.get("availability", "unknown")
        torch_version = rec.get("version")
        source_id = rec.get("source_id")
        device_observed = (source_id, gfx, torch_version) in available_device_versions
        if record_kind == "historical":
            if gfx not in set(rec.get("observed_gfx_targets") or ()):
                continue
        elif not device_observed:
            continue

        available_artifacts = [
            art for art in (rec.get("artifacts") or ()) if art.get("availability") == "available"
        ]
        available_py_tags = {art.get("python_tag") for art in available_artifacts if art.get("python_tag")}
        candidate = _build_v2_candidate(
            catalog,
            sources,
            rec_id=rec["id"],
            platform=platform,
            channel_value=rec.get("channel"),
            gfx=gfx,
            rocm_version_value=rec.get("rocm_version"),
            torch_version=torch_version,
            source_id=source_id,
            record_kind=record_kind,
            availability=availability,
            is_latest=bool(rec.get("is_latest")),
            has_available_artifacts=bool(available_artifacts),
            available_py_tags=available_py_tags,
            observed_py_tags=rec.get("observed_python_tags") or (),
            device_observed=device_observed,
            python_tag=python_tag,
        )
        if (
            (include_unavailable or candidate["artifact_available"])
            and (include_incompatible or candidate["python_compatibility"] != "incompatible")
            and include_fn(candidate)
        ):
            results.append(candidate)
    return results


def iter_candidates(
    catalog,
    *,
    platform,
    gfx=None,
    channel=None,
    rocm_version=None,
    python_tag=None,
    include_unavailable=False,
    include_incompatible=False,
    distribution_family=None,
    lifecycle=None,
    candidate_kind=None,
):
    """Return install candidates for one platform and optional filters.

    The Matrix records package channels either under a platform or, in older
    snapshots, directly on a target. Both shapes are accepted. This function
    only reports artifact evidence; it never promotes a candidate to runtime or
    hardware compatibility.
    """

    if platform not in SUPPORTED_PLATFORMS:
        raise CatalogError(
            f"unsupported candidate platform: {platform}; choose windows or linux"
        )

    candidates = []

    def include(candidate):
        if candidate.get("distribution_family") == "legacy":
            return False
        if distribution_family and candidate.get("distribution_family") != distribution_family:
            return False
        if lifecycle and candidate.get("lifecycle") != lifecycle:
            return False
        if candidate_kind and candidate.get("candidate_kind") != candidate_kind:
            return False
        return True

    v2_observations = catalog.get("_package_observations")
    if isinstance(v2_observations, ObservationIndex):
        candidates = _v2_observation_index_candidates(
            catalog,
            v2_observations,
            platform=platform,
            gfx=gfx,
            channel=channel,
            rocm_version=rocm_version,
            python_tag=python_tag,
            include_unavailable=include_unavailable,
            include_incompatible=include_incompatible,
            include_fn=include,
        )
    elif isinstance(v2_observations, dict) and isinstance(v2_observations.get("packages"), list):
        candidates = _v2_observation_candidates(
            catalog,
            v2_observations,
            platform=platform,
            gfx=gfx,
            channel=channel,
            rocm_version=rocm_version,
            python_tag=python_tag,
            include_unavailable=include_unavailable,
            include_incompatible=include_incompatible,
            include_fn=include,
        )
    else:
        history_keys = set()
        history_candidates = []
        for historical in catalog.get("_historical_candidates", []):
            if historical.get("platform") != platform:
                continue
            if channel and historical.get("channel") != channel:
                continue
            if rocm_version and historical.get("rocm_version") != rocm_version:
                continue
            if not gfx:
                continue
            candidate = _historical_candidate(historical, gfx, python_tag, catalog)
            if not candidate:
                continue
            history_keys.add(_candidate_package_key(candidate))
            if (
                (include_unavailable or candidate["artifact_available"])
                and (include_incompatible or candidate["python_compatibility"] != "incompatible")
                and include(candidate)
            ):
                history_candidates.append(candidate)

        candidates.extend(history_candidates)
        for target in catalog.get("targets", []):
            target_gfx = target.get("gfx")
            if gfx and target_gfx != gfx:
                continue
            platform_record = (target.get("platforms") or {}).get(platform)
            channels = (platform_record or {}).get("package_channels")
            if channels is None:
                channels = target.get("package_channels", {}) if platform == "windows" else {}
            for channel_name, details in channels.items():
                if channel and channel_name != channel:
                    continue
                if rocm_version and (details or {}).get("rocm_device_version") != rocm_version:
                    continue
                candidate = _candidate_from_channel(
                    target, platform, channel_name, details or {}, catalog, python_tag
                )
                if _candidate_package_key(candidate) in history_keys:
                    continue
                if (
                    (include_unavailable or candidate["artifact_available"])
                    and (include_incompatible or candidate["python_compatibility"] != "incompatible")
                    and include(candidate)
                ):
                    candidates.append(candidate)
    def version_key(value):
        text = str(value or "").strip()
        if not text:
            return (1, 0, 0, 0, 0, 0, "")
        match = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(.*)$", text)
        if not match:
            return (0, 0, 0, 0, 0, 0, text)
        major, minor, patch, suffix = match.groups()
        date_match = re.search(r"(\d{8})", suffix)
        date = int(date_match.group(1)) if date_match else 0
        release = 1 if not suffix or suffix.startswith("+") else 0
        return (
            0,
            -int(major),
            -int(minor or 0),
            -int(patch or 0),
            -release,
            -date,
            suffix,
        )

    return sorted(
        candidates,
        key=lambda item: (
            item["gfx"],
            0 if item.get("lifecycle") == "current" else 1,
            {"stable": 0, "nightly": 1, "staging": 2}.get(item["channel"], 9),
            version_key(item.get("rocm_version")),
            version_key(item.get("torch_version")),
            item.get("id") or "",
        ),
    )


@dataclass(frozen=True)
class CatalogState:
    """Freshness and collection-health summary for one resolved Matrix catalog."""

    path: Path
    source: str
    refreshed: bool
    catalog_sha256: str
    fetched_at: str | None = None
    artifact_count: int | None = None
    cache_age_seconds: float | None = None
    source_failure_count: int | None = None
    source_failures: tuple[str, ...] = ()
    timestamp_source: str = "unknown"

    def as_dict(self):
        return {
            "path": str(self.path),
            "source": self.source,
            "refreshed": self.refreshed,
            "catalog_sha256": self.catalog_sha256,
            "fetched_at": self.fetched_at,
            "artifact_count": self.artifact_count,
            "cache_age_seconds": self.cache_age_seconds,
            "source_failure_count": self.source_failure_count,
            "source_failures": list(self.source_failures),
            "timestamp_source": self.timestamp_source,
        }


def inspect_catalog_state(catalog_path, catalog=None, *, source=None, refreshed=False):
    """Return freshness and collection failure metadata for a loaded catalog."""

    catalog_path = Path(catalog_path).expanduser().resolve()
    if catalog is None:
        catalog = load_catalog(catalog_path)
    catalog_bytes = catalog_path.read_bytes()
    catalog_sha256 = hashlib.sha256(catalog_bytes).hexdigest()
    try:
        catalog_index = json.loads(catalog_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CatalogError(f"invalid JSON catalog: {catalog_path}") from error
    manifest = {}
    manifest_paths = []
    is_catalog_index = isinstance(catalog_index.get("artifacts"), list)
    if is_catalog_index:
        manifest_paths.append(catalog_path.parent / "source-manifest.json")
        if catalog_path.parent.name == "data":
            manifest_paths.insert(0, catalog_path.parent.parent / "source-manifest.json")
    for manifest_path in manifest_paths:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        break
    manifest_hash = manifest.get("catalog_sha256")
    if manifest_hash is not None and manifest_hash != catalog_sha256:
        raise CatalogError(f"catalog hash does not match source manifest: {catalog_path}")
    fetched_at = manifest.get("fetched_at") or catalog.get("_catalog_generated_at")
    timestamp_source = (
        "fetched_at"
        if manifest.get("fetched_at")
        else ("generated_at" if fetched_at else "unknown")
    )
    age = None
    if isinstance(fetched_at, str):
        try:
            observed = datetime.fromisoformat(fetched_at.replace("Z", "+00:00"))
            age = max(0.0, (datetime.now(timezone.utc) - observed).total_seconds())
        except ValueError:
            age = None
    statuses = catalog.get("_collection_statuses")
    source_failures = []
    if isinstance(statuses, dict):
        for status in statuses.values():
            for result in status.get("results", ()) if isinstance(status, dict) else ():
                if isinstance(result, dict) and result.get("status") == "failed":
                    source_failures.append(str(result.get("source_id") or "unknown"))
        failure_count = len(source_failures)
    else:
        failure_count = None
    return CatalogState(
        path=catalog_path,
        source=source or "local file",
        refreshed=refreshed,
        catalog_sha256=catalog_sha256,
        fetched_at=fetched_at,
        artifact_count=(
            manifest.get("artifact_count")
            if manifest.get("artifact_count") is not None
            else len(catalog_index.get("artifacts", ()))
            if is_catalog_index
            else None
        ),
        cache_age_seconds=age,
        source_failure_count=failure_count,
        source_failures=tuple(sorted(source_failures)),
        timestamp_source=timestamp_source,
    )


def find_candidate(catalog, candidate_id):
    """Find an exact candidate ID, including unavailable artifact records."""

    v2_observations = catalog.get("_package_observations")
    if isinstance(v2_observations, (ObservationIndex, dict)) and isinstance(candidate_id, str) and ":" in candidate_id:
        inferred_gfx = candidate_id.rsplit(":", 1)[1]
        if inferred_gfx:
            for platform in ("windows", "linux"):
                for candidate in iter_candidates(
                    catalog,
                    platform=platform,
                    gfx=inferred_gfx,
                    include_unavailable=True,
                    include_incompatible=True,
                ):
                    if candidate["id"] == candidate_id:
                        return candidate

    for platform in ("windows", "linux"):
        for candidate in iter_candidates(catalog, platform=platform, include_unavailable=True):
            if candidate["id"] == candidate_id:
                return candidate
    raise CatalogError(f"candidate not found: {candidate_id}")
