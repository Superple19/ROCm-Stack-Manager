"""Create and optionally apply safe, target-scoped install plans."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from .backup import (
    BackupError,
    BackupSnapshot,
    ExtensionBackupSnapshot,
    attach_wheelhouse,
    create_backup,
    stage_backup_wheelhouse,
)
from .env import clean_environment
from .inventory import collect_inventory
from .planning import (
    InstallPlan,
    InstallationError,
    build_install_plan,
    candidate_managed_packages,
    is_managed_package,
    normalize_package_name,
    package_name_from_requirement,
    validate_plan_binding,
)
from .platforms import UnsupportedPlatformError, require_supported_host_platform
from .resolver import resolver_matches_target, run_resolver
from .staging import StagingError, stage_candidate, validate_staged_candidate


def ownership_manifest_path(target) -> Path:
    return Path(target.root) / ".rocm-stack-manager" / "managed-ownership.json"


def read_owned_packages(target) -> set[str]:
    """Return normalized package names previously installed and owned by Manager."""

    path = ownership_manifest_path(target)
    if not path.is_file():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return set()
    items = payload.get("packages")
    if not isinstance(items, list):
        return set()
    return {normalize_package_name(name) for name in items if isinstance(name, str) and name}


def write_owned_packages(target, packages, *, candidate_id=None) -> Path:
    """Atomically persist the set of managed packages owned by Manager for this target."""

    path = ownership_manifest_path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = sorted({normalize_package_name(name) for name in packages if name and is_managed_package(name)})
    payload = {
        "schema_version": 1,
        "target_root": str(Path(target.root).expanduser().resolve()),
        "candidate_id": candidate_id,
        "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "packages": normalized,
    }
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def _staged_managed_packages(staged) -> set[str]:
    names = set()
    for item in getattr(staged, "files", ()) or ():
        if isinstance(item, dict) and item.get("package") and is_managed_package(item["package"]):
            names.add(normalize_package_name(item["package"]))
    return names


def _stale_managed_packages(target, candidate, staged=None):
    owned = read_owned_packages(target)
    if not owned:
        return ()
    inventory = collect_inventory(target, candidate)
    if inventory.status != "detected":
        return ()
    desired = candidate_managed_packages(candidate) | _staged_managed_packages(staged)
    stale = {
        package["name"]
        for package in inventory.packages
        if is_managed_package(package.get("name", ""))
        and normalize_package_name(package["name"]) in owned
        and normalize_package_name(package["name"]) not in desired
    }
    return tuple(sorted(stale, key=str.casefold))


@dataclass(frozen=True)
class InstallResult:
    """Result of a dry-run or explicitly applied package operation."""

    plan: InstallPlan
    applied: bool = False
    returncode: int | None = None
    backup_path: str | None = None
    staging_path: str | None = None
    staged_command: tuple[str, ...] = ()
    output: str = ""

    def as_dict(self):
        values = self.plan.as_dict()
        values.update(
            {
                "applied": self.applied,
                "returncode": self.returncode,
                "backup_path": self.backup_path,
                "staging_path": self.staging_path,
                "staged_command": list(self.staged_command),
                "output": self.output,
            }
        )
        return values


def dry_run_install(target, candidate, *, allow_unverified=False, **binding):
    """Return an install command without invoking pip."""

    return InstallResult(
        plan=build_install_plan(
            target,
            candidate,
            allow_unverified=allow_unverified,
            **binding,
        )
    )


def apply_install(
    target,
    candidate,
    backup=None,
    *,
    allow_unverified=False,
    timeout=3600,
    plan=None,
    backup_dir=None,
    resolver_result=None,
    resolver_runner=None,
    staging_runner=None,
    backup_runner=None,
    staging_dir=None,
    **binding,
):
    """Run the planned pip command after an explicit backup and approval."""

    try:
        current_platform = require_supported_host_platform()
    except UnsupportedPlatformError as error:
        raise InstallationError(str(error)) from error
    candidate_platform = candidate.get("platform")
    if candidate_platform and candidate_platform != current_platform:
        raise InstallationError(
            f"cross-platform apply is not allowed: candidate={candidate_platform}, target={current_platform}"
        )
    if plan is None:
        plan = build_install_plan(
            target,
            candidate,
            allow_unverified=allow_unverified,
            **binding,
        )
    else:
        validate_plan_binding(plan, target, candidate, **binding)
    if not allow_unverified:
        if resolver_result is None:
            resolver_result = run_resolver(
                target,
                candidate,
                catalog_hash=binding.get("catalog_hash"),
                adapter_id=binding.get("adapter_id"),
                target_gfx=binding.get("target_gfx"),
                runner=resolver_runner or subprocess.run,
                timeout=min(timeout, 900),
            )
        if not resolver_matches_target(
            resolver_result,
            target,
            candidate,
            catalog_hash=binding.get("catalog_hash"),
            adapter_id=binding.get("adapter_id"),
            target_gfx=binding.get("target_gfx"),
        ):
            status = getattr(resolver_result, "status", "not_collected")
            raise InstallationError(f"fresh target-bound resolver preflight required; status={status}")
    try:
        expected_packages = getattr(resolver_result, "resolved_packages", None) or None
        expected_artifacts = getattr(resolver_result, "resolved_artifacts", None) or None
        staged = stage_candidate(
            target,
            candidate,
            staging_dir,
            timeout=min(timeout, 1800),
            runner=staging_runner or subprocess.run,
            expected_packages=expected_packages,
            expected_artifacts=expected_artifacts,
        )
        validate_staged_candidate(staged)
    except StagingError as error:
        raise InstallationError(str(error)) from error
    if backup is None:
        backup = create_backup(target, backup_dir)
    if not backup.path.is_file():
        raise InstallationError(f"package backup is missing: {backup.path}")
    archived = None
    try:
        archived = stage_backup_wheelhouse(
            target,
            backup,
            timeout=min(timeout, 1800),
            runner=backup_runner or subprocess.run,
        )
        backup = attach_wheelhouse(backup, archived)
    except (BackupError, OSError, ValueError) as error:
        raise InstallationError(f"cannot archive the pre-change environment: {error}") from error
    finally:
        if archived is not None:
            import shutil

            shutil.rmtree(archived.root, ignore_errors=True)
    staged_command = (
        str(target.python_executable),
        "-m",
        "pip",
        "install",
        "--no-input",
        *staged.install_command,
    )
    pre_owned = read_owned_packages(target)
    stale_packages = _stale_managed_packages(target, candidate, staged)
    output_prefix = ""
    if stale_packages:
        cleanup_command = [str(target.python_executable), "-m", "pip", "uninstall", "--yes", *stale_packages]
        try:
            cleanup = subprocess.run(
                cleanup_command,
                cwd=str(target.comfyui_dir),
                env=clean_environment(target),
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return InstallResult(
                plan=plan,
                applied=True,
                returncode=1,
                backup_path=str(backup.path),
                staging_path=str(staged.root),
                staged_command=staged_command,
                output=f"stale package cleanup failed: {type(error).__name__}: {error}",
            )
        cleanup_output = (cleanup.stdout or "") + (cleanup.stderr or "")
        if cleanup.returncode != 0:
            return InstallResult(
                plan=plan,
                applied=True,
                returncode=cleanup.returncode,
                backup_path=str(backup.path),
                staging_path=str(staged.root),
                staged_command=staged_command,
                output=f"stale package cleanup failed:\n{cleanup_output}",
            )
        output_prefix = f"Removed stale packages: {', '.join(stale_packages)}\n"
    try:
        completed = subprocess.run(
            list(staged_command),
            cwd=str(target.comfyui_dir),
            env=clean_environment(target),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        rollback_note = ""
        if stale_packages:
            rollback = apply_restore(target, backup, timeout=timeout)
            write_owned_packages(target, pre_owned, candidate_id=f"rollback:{backup.path.name}")
            rollback_note = f"\nAutomatic rollback status: returncode={rollback.returncode}\n"
        return InstallResult(
            plan=plan,
            applied=True,
            returncode=1,
            backup_path=str(backup.path),
            staging_path=str(staged.root),
            staged_command=staged_command,
            output=output_prefix + f"{type(error).__name__}: {error}" + rollback_note,
        )
    output = output_prefix + (completed.stdout or "") + (completed.stderr or "")
    if completed.returncode == 0:
        write_owned_packages(
            target,
            candidate_managed_packages(candidate) | _staged_managed_packages(staged),
            candidate_id=candidate.get("id"),
        )
    elif stale_packages:
        rollback = apply_restore(target, backup, timeout=timeout)
        write_owned_packages(target, pre_owned, candidate_id=f"rollback:{backup.path.name}")
        output += f"\nAutomatic rollback status: returncode={rollback.returncode}\n{rollback.output}"
    return InstallResult(
        plan=plan,
        applied=True,
        returncode=completed.returncode,
        backup_path=str(backup.path),
        staging_path=str(staged.root),
        staged_command=staged_command,
        output=output,
    )


def build_restore_plan(target, backup):
    """Build a version-restore command without running pip."""

    if not isinstance(backup, BackupSnapshot):
        raise InstallationError("invalid package backup")
    if target.python_executable is None:
        raise InstallationError("target Python executable was not found")
    if backup.target_root:
        try:
            backup_root = Path(backup.target_root).expanduser().resolve()
            target_root = Path(target.root).expanduser().resolve()
        except OSError as error:
            raise InstallationError(f"cannot resolve restore target identity: {error}") from error
        if backup_root != target_root:
            raise InstallationError(
                f"backup belongs to a different target: {backup_root}"
            )
    if not backup.requirements_path.is_file():
        raise InstallationError(f"backup requirements file is missing: {backup.requirements_path}")
    if backup.restore_mode not in {"offline_hash_verified", "network_version_pinned"}:
        raise InstallationError(f"backup has an unsupported restore mode: {backup.restore_mode}")
    requirements_source = backup.wheelhouse_requirements_path or backup.requirements_path
    command = (
        str(target.python_executable),
        "-m",
        "pip",
        "install",
        "--no-input",
        "--force-reinstall",
        "--requirement",
        str(requirements_source),
    )
    if backup.wheelhouse_path:
        command = (
            str(target.python_executable),
            "-m",
            "pip",
            "install",
            "--no-input",
            "--force-reinstall",
            "--no-index",
            "--find-links",
            str(backup.wheelhouse_path),
            "--require-hashes",
            "--requirement",
            str(requirements_source),
        )
    return InstallPlan(
        target_root=target.root,
        candidate={"id": f"backup:{backup.path.name}"},
        command=command,
        warnings=(
            "restore reinstalls recorded versions but does not prune extra packages",
            (
                "restore uses hash-verified pre-change package artifacts"
                if backup.wheelhouse_path
                else "network restore explicitly allowed; package versions are pinned but artifact bytes are not archived"
            ),
            *(
                (f"offline wheelhouse was rejected: {backup.wheelhouse_error}",)
                if backup.wheelhouse_error
                else ()
            ),
        ),
    )


def build_extension_restore_plan(target, backup: ExtensionBackupSnapshot):
    """Build a restore plan for an extension-only backup."""

    if not isinstance(backup, ExtensionBackupSnapshot):
        raise InstallationError("invalid extension package backup")
    if target.python_executable is None:
        raise InstallationError("target Python executable was not found")
    if backup.target_root:
        if Path(backup.target_root).expanduser().resolve() != Path(target.root).expanduser().resolve():
            raise InstallationError(f"backup belongs to a different target: {backup.target_root}")
    if not backup.requirements:
        return InstallPlan(
            target_root=target.root,
            candidate={"id": f"backup:{backup.path.name}"},
            command=(),
            warnings=(
                "no extension packages were recorded; nothing to restore",
                "restore is version-pinned; package artifact bytes are not archived",
            ),
        )
    if not backup.requirements_path.is_file():
        raise InstallationError(f"extension backup requirements file is missing: {backup.requirements_path}")
    return InstallPlan(
        target_root=target.root,
        candidate={"id": f"backup:{backup.path.name}"},
        command=(
            str(target.python_executable),
            "-m",
            "pip",
            "install",
            "--no-input",
            "--force-reinstall",
            "--requirement",
            str(backup.requirements_path),
        ),
        warnings=(
            "restore reinstalls recorded extensions but does not prune extra packages",
            "restore is version-pinned; package artifact bytes are not archived",
        ),
    )


def apply_restore(target, backup, timeout=3600):
    """Run a restore command after explicit user approval."""

    try:
        require_supported_host_platform()
    except UnsupportedPlatformError as error:
        raise InstallationError(str(error)) from error
    plan = build_restore_plan(target, backup)
    try:
        completed = subprocess.run(
            list(plan.command),
            cwd=str(target.comfyui_dir),
            env=clean_environment(target),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return InstallResult(plan=plan, applied=True, returncode=1, output=f"{type(error).__name__}: {error}")
    if completed.returncode == 0:
        restored_managed = {
            package_name_from_requirement(req)
            for req in (getattr(backup, "requirements", ()) or ())
            if is_managed_package(package_name_from_requirement(req))
        }
        write_owned_packages(target, restored_managed, candidate_id=f"backup:{backup.path.name}")
    return InstallResult(
        plan=plan,
        applied=True,
        returncode=completed.returncode,
        backup_path=str(backup.path),
        output=(completed.stdout or "") + (completed.stderr or ""),
    )


def apply_extension_restore(target, backup: ExtensionBackupSnapshot, timeout=3600):
    """Apply an extension-only restore after explicit approval."""

    try:
        require_supported_host_platform()
    except UnsupportedPlatformError as error:
        raise InstallationError(str(error)) from error
    plan = build_extension_restore_plan(target, backup)
    if not plan.command:
        return InstallResult(
            plan=plan,
            applied=True,
            returncode=0,
            backup_path=str(backup.path),
        )
    try:
        completed = subprocess.run(
            list(plan.command),
            cwd=str(target.comfyui_dir),
            env=clean_environment(target),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return InstallResult(
            plan=plan,
            applied=True,
            returncode=1,
            backup_path=str(backup.path),
            output=f"{type(error).__name__}: {error}",
        )
    if completed.returncode == 0:
        restored_managed = {
            package_name_from_requirement(req)
            for req in (getattr(backup, "requirements", ()) or ())
            if is_managed_package(package_name_from_requirement(req))
        }
        write_owned_packages(target, restored_managed, candidate_id=f"backup:{backup.path.name}")
    return InstallResult(
        plan=plan,
        applied=True,
        returncode=completed.returncode,
        backup_path=str(backup.path),
        output=(completed.stdout or "") + (completed.stderr or ""),
    )
