"""Stage exact candidate artifacts before a mutating installation."""

from dataclasses import dataclass
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from urllib.parse import unquote, urlparse

from packaging.utils import parse_sdist_filename, parse_wheel_filename

from .identity import candidate_hash
from .env import clean_environment


class StagingError(RuntimeError):
    """Raised when candidate artifacts cannot be staged safely."""


@dataclass(frozen=True)
class StagedCandidate:
    root: Path
    artifacts_path: Path
    requirements_path: Path
    manifest_path: Path
    files: tuple[dict, ...]

    @property
    def install_command(self):
        return (
            "--no-index",
            "--find-links",
            str(self.artifacts_path),
            "--require-hashes",
            "--requirement",
            str(self.requirements_path),
        )


def _atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _artifact_identity(path):
    name = path.name
    try:
        package, version, build, tags = parse_wheel_filename(name)
        return str(package), str(version), {"kind": "wheel", "build": list(build), "tags": sorted(str(tag) for tag in tags)}
    except (ValueError, TypeError):
        try:
            package, version = parse_sdist_filename(name)
        except (ValueError, TypeError) as error:
            raise StagingError(f"downloaded artifact has no supported package filename: {name}") from error
        return str(package), str(version), {"kind": "sdist"}


def _requirements(files):
    grouped = {}
    for item in files:
        key = (item["package"], item["version"])
        grouped.setdefault(key, set()).add(item["sha256"])
    lines = []
    for (package, version), hashes in sorted(grouped.items()):
        lines.append(f"{package}=={version} " + " ".join(f"--hash=sha256:{digest}" for digest in sorted(hashes)))
    return "\n".join(lines) + ("\n" if lines else "")


def stage_candidate(
    target,
    candidate,
    destination=None,
    *,
    timeout=1800,
    runner=subprocess.run,
    expected_packages: dict[str, str] | None = None,
    expected_artifacts: dict[str, dict] | None = None,
):
    """Download a candidate and its resolved dependencies into a hash manifest."""

    if target.python_executable is None:
        raise StagingError("target Python executable was not found")
    if expected_artifacts is not None:
        if not expected_artifacts:
            raise StagingError("resolver report has no artifact identities")
        for name, info in sorted(expected_artifacts.items()):
            if not isinstance(info, dict):
                raise StagingError(f"resolver report has invalid artifact identity for {name}")
            for field in ("version", "filename", "url", "sha256"):
                if not isinstance(info.get(field), str) or not info[field]:
                    raise StagingError(f"resolver report omitted {field.upper()} for {name}")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", info["sha256"]):
                raise StagingError(f"resolver report has invalid SHA256 for {name}")
            url = urlparse(info["url"])
            if url.scheme not in {"http", "https"} or not url.netloc:
                raise StagingError(f"resolver report has invalid artifact URL for {name}")
        sources = tuple(info["url"] for _, info in sorted(expected_artifacts.items()))
        if expected_packages is None:
            expected_packages = {name: info["version"] for name, info in expected_artifacts.items()}
    elif expected_packages and not candidate.get("wheel_urls"):
        sources = tuple(f"{name}=={version}" for name, version in sorted(expected_packages.items()))
    else:
        source_values = candidate.get("wheel_urls") or candidate.get("package_specs") or ()
        sources = tuple(str(value) for value in source_values)
    if not sources:
        raise StagingError("candidate has no package sources to stage")
    digest = candidate_hash(candidate)
    root = Path(destination) if destination else target.root / ".rocm-stack-manager" / "staging" / digest
    artifacts_path = root / "wheelhouse"
    requirements_path = root / "requirements-hashed.txt"
    manifest_path = root / "manifest.json"
    artifacts_path.mkdir(parents=True, exist_ok=True)
    for existing in artifacts_path.iterdir():
        if existing.is_dir():
            shutil.rmtree(existing)
        else:
            existing.unlink()
    command = [
        str(target.python_executable),
        "-m",
        "pip",
        "download",
        "--dest",
        str(artifacts_path),
        "--no-input",
        "--disable-pip-version-check",
    ]
    if candidate.get("index_url") and not candidate.get("wheel_urls") and expected_artifacts is None:
        command.extend(("--index-url", candidate["index_url"]))
    if expected_artifacts is not None or (expected_packages and not candidate.get("wheel_urls")):
        command.append("--no-deps")
    command.extend(sources)
    try:
        completed = runner(
            command,
            cwd=str(target.comfyui_dir),
            env=clean_environment(target),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise StagingError(f"candidate staging failed: {type(error).__name__}: {error}") from error
    if completed.returncode != 0:
        output = ((completed.stdout or "") + (completed.stderr or "")).strip()
        raise StagingError(f"candidate staging failed: {output[-1000:]}")
    files = []
    for path in sorted(artifacts_path.iterdir()):
        if not path.is_file() or path.name.endswith(".metadata"):
            continue
        package, version, metadata = _artifact_identity(path)
        source = None
        for candidate_source in sources:
            if unquote(urlparse(candidate_source).path.rsplit("/", 1)[-1]) == path.name:
                source = candidate_source
                break
        files.append(
            {
                "filename": path.name,
                "package": package,
                "version": version,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source": source,
                **metadata,
            }
        )
    if not files:
        raise StagingError("candidate staging returned no installable artifacts")
    if expected_packages:
        actual = {
            str(item["package"]).casefold().replace("_", "-"): str(item["version"])
            for item in files
        }
        expected = {
            str(name).casefold().replace("_", "-"): str(version)
            for name, version in expected_packages.items()
        }
        if actual != expected:
            raise StagingError(
                f"staged artifacts drifted from resolver result: expected {sorted(expected.items())}, got {sorted(actual.items())}"
            )
    if expected_artifacts:
        expected_by_pkg = {
            str(name).casefold().replace("_", "-"): info
            for name, info in expected_artifacts.items()
            if isinstance(info, dict)
        }
        actual_pkgs = {str(item["package"]).casefold().replace("_", "-") for item in files}
        if actual_pkgs != set(expected_by_pkg) or len(files) != len(expected_by_pkg):
            raise StagingError(
                f"staged artifact set drifted from resolver result: expected {sorted(expected_by_pkg)}, got {sorted(actual_pkgs)}"
            )
        for item in files:
            pkg_key = str(item["package"]).casefold().replace("_", "-")
            expected_info = expected_by_pkg[pkg_key]
            expected_version = expected_info.get("version")
            if str(item["version"]) != expected_version:
                raise StagingError(
                    f"staged artifact version drifted from resolver result for {pkg_key}: "
                    f"expected {expected_version}, got {item['version']}"
                )
            expected_filename = expected_info.get("filename")
            if item["filename"] != expected_filename:
                raise StagingError(
                    f"staged artifact filename drifted from resolver result for {pkg_key}: "
                    f"expected {expected_filename}, got {item['filename']}"
                )
            if item["source"] != expected_info["url"]:
                raise StagingError(f"staged artifact URL drifted from resolver result for {pkg_key}")
            expected_sha256 = expected_info["sha256"]
            if item["sha256"].lower() != expected_sha256.lower():
                raise StagingError(
                    f"staged artifact sha256 drifted from resolver result for {pkg_key}: "
                    f"expected {expected_sha256}, got {item['sha256']}"
                )
    requirements_path.write_text(_requirements(files), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "candidate_hash": digest,
        "candidate_id": candidate.get("id"),
        "target_root": str(target.root),
        "target_python": str(target.python_executable),
        "sources": list(sources),
        "requirements_sha256": hashlib.sha256(requirements_path.read_bytes()).hexdigest(),
        "files": files,
    }
    _atomic_write(manifest_path, manifest)
    return StagedCandidate(root, artifacts_path, requirements_path, manifest_path, tuple(files))


def validate_staged_candidate(staged):
    """Validate every staged file against its manifest before installation."""

    try:
        document = json.loads(staged.manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StagingError(f"cannot read staging manifest: {staged.manifest_path}") from error
    items = document.get("files")
    if document.get("schema_version") != 1 or not isinstance(items, list):
        raise StagingError(f"staging manifest is invalid: {staged.manifest_path}")
    if not staged.requirements_path.is_file():
        raise StagingError(f"staging requirements file is missing: {staged.requirements_path}")
    requirements_hash = document.get("requirements_sha256")
    if not isinstance(requirements_hash, str) or hashlib.sha256(staged.requirements_path.read_bytes()).hexdigest() != requirements_hash:
        raise StagingError(f"staging requirements hash mismatch: {staged.requirements_path}")
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("filename"), str):
            raise StagingError(f"staging manifest contains an invalid artifact: {staged.manifest_path}")
        path = staged.artifacts_path / item["filename"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise StagingError(f"staged artifact hash mismatch: {path.name}")
    return True
