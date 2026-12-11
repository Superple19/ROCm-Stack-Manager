"""Targeted, non-mutating dependency checks for one core candidate."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import unquote, urlparse

from .env import clean_environment
from .planning import build_install_plan, build_plan_binding, normalize_package_name


@dataclass(frozen=True)
class ResolverResult:
    """Result of resolving one candidate without changing the target."""

    candidate_id: str
    candidate_hash: str | None
    status: str
    command: tuple[str, ...]
    returncode: int | None = None
    output: str = ""
    observed_at: str = ""
    binding: dict = field(default_factory=dict)
    resolved_packages: dict[str, str] = field(default_factory=dict)
    resolved_artifacts: dict[str, dict] = field(default_factory=dict)

    def as_dict(self):
        return {
            "candidate_id": self.candidate_id,
            "candidate_hash": self.candidate_hash,
            "status": self.status,
            "command": list(self.command),
            "returncode": self.returncode,
            "output": self.output,
            "observed_at": self.observed_at,
            "verification_scope": "resolver",
            "promotion": "none",
            "network_access": True,
            "installation_performed": False,
            "binding": dict(self.binding or {}),
            "resolved_packages": dict(self.resolved_packages or {}),
            "resolved_artifacts": {k: dict(v) for k, v in (self.resolved_artifacts or {}).items()},
        }


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _extract_sha256(archive_info: object) -> str | None:
    if not isinstance(archive_info, dict):
        return None
    hashes = archive_info.get("hashes")
    if isinstance(hashes, dict) and isinstance(hashes.get("sha256"), str) and hashes["sha256"].strip():
        return hashes["sha256"].strip().lower()
    raw_hash = archive_info.get("hash")
    if isinstance(raw_hash, str) and raw_hash.lower().startswith("sha256="):
        digest = raw_hash.split("=", 1)[1].strip().lower()
        return digest or None
    return None


def _parse_pip_report(report_path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    if not report_path.is_file():
        return {}, {}
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, {}
    resolved: dict[str, str] = {}
    artifacts: dict[str, dict] = {}
    for entry in payload.get("install", ()) if isinstance(payload, dict) else ():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata")
        if not isinstance(metadata, dict):
            continue
        name = metadata.get("name")
        version = metadata.get("version")
        if not (name and version):
            continue
        key = normalize_package_name(name)
        resolved[key] = str(version)
        download_info = entry.get("download_info")
        url = download_info.get("url") if isinstance(download_info, dict) and isinstance(download_info.get("url"), str) else None
        filename = (unquote(Path(urlparse(url).path).name) or None) if url else None
        sha256 = _extract_sha256(download_info.get("archive_info")) if isinstance(download_info, dict) else None
        artifacts[key] = {
            "version": str(version),
            "url": url,
            "filename": filename,
            "sha256": sha256,
        }
    return (
        {k: resolved[k] for k in sorted(resolved)},
        {k: artifacts[k] for k in sorted(artifacts)},
    )


def build_resolver_command(target, candidate, *, report_path: Path | None = None):
    """Build a pip dry-run command from the normal core install plan."""

    plan = build_install_plan(target, candidate)
    command = list(plan.command)
    install_index = command.index("install")
    flags = [
        "--dry-run",
        "--ignore-installed",
        "--disable-pip-version-check",
    ]
    if report_path is not None:
        flags.extend(("--report", str(report_path)))
    command[install_index + 1:install_index + 1] = flags
    return tuple(command)


def run_resolver(
    target,
    candidate,
    *,
    catalog_hash=None,
    adapter_id=None,
    target_gfx=None,
    timeout=900,
    runner=subprocess.run,
):
    """Resolve one selected candidate without installing it."""

    observed_at = _utc_now()
    binding = build_plan_binding(
        target,
        candidate,
        catalog_hash=catalog_hash,
        adapter_id=adapter_id,
        target_gfx=target_gfx,
    )
    with tempfile.TemporaryDirectory(prefix="rocm-resolver-") as report_dir:
        report_path = Path(report_dir) / "pip-report.json"
        try:
            command = build_resolver_command(target, candidate, report_path=report_path)
        except (OSError, ValueError) as error:
            return ResolverResult(
                candidate_id=candidate.get("id", "unknown"),
                candidate_hash=candidate.get("candidate_hash"),
                status="resolver_failed",
                command=(),
                output=str(error),
                observed_at=observed_at,
                binding=binding,
            )
        try:
            completed = runner(
                list(command),
                cwd=str(target.comfyui_dir),
                env=clean_environment(target),
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return ResolverResult(
                candidate_id=candidate.get("id", "unknown"),
                candidate_hash=candidate.get("candidate_hash"),
                status="resolver_failed",
                command=command,
                output=f"{type(error).__name__}: {error}",
                observed_at=observed_at,
                binding=binding,
            )
        if completed.returncode == 0:
            resolved_packages, resolved_artifacts = _parse_pip_report(report_path)
        else:
            resolved_packages, resolved_artifacts = {}, {}
    output = ((completed.stdout or "") + (completed.stderr or ""))[-12000:]
    return ResolverResult(
        candidate_id=candidate.get("id", "unknown"),
        candidate_hash=candidate.get("candidate_hash"),
        status="resolver_verified" if completed.returncode == 0 else "resolver_failed",
        command=command,
        returncode=completed.returncode,
        output=output,
        observed_at=observed_at,
        binding=binding,
        resolved_packages=resolved_packages,
        resolved_artifacts=resolved_artifacts,
    )


def resolver_matches_target(result, target, candidate, *, catalog_hash=None, adapter_id=None, target_gfx=None):
    """Return whether resolver evidence belongs to this exact target and candidate."""

    if result is None or result.status != "resolver_verified":
        return False
    expected = build_plan_binding(
        target,
        candidate,
        catalog_hash=catalog_hash,
        adapter_id=adapter_id,
        target_gfx=target_gfx,
    )
    return result.binding == expected
