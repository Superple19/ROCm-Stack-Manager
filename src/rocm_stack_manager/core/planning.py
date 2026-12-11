"""Build non-mutating installation plans from catalog candidates."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from urllib.parse import unquote, urlparse

from .identity import candidate_hash
from .platforms import host_platform


def build_plan_binding(
    target,
    candidate,
    *,
    catalog_hash=None,
    adapter_id=None,
    target_platform=None,
    target_gfx=None,
):
    return {
        "target_root": str(Path(target.root).expanduser().resolve()),
        "target_python": (
            str(Path(target.python_executable).expanduser().resolve())
            if target.python_executable
            else None
        ),
        "target_platform": target_platform or host_platform(),
        "target_gfx": target_gfx if target_gfx is not None else candidate.get("gfx"),
        "candidate_hash": candidate_hash(candidate),
        "catalog_hash": catalog_hash,
        "adapter_id": adapter_id or "unknown",
    }


def validate_plan_binding(
    plan,
    target,
    candidate=None,
    *,
    catalog_hash=None,
    adapter_id=None,
    target_platform=None,
    target_gfx=None,
):
    expected = build_plan_binding(
        target,
        candidate or plan.candidate,
        catalog_hash=catalog_hash,
        adapter_id=adapter_id,
        target_platform=target_platform,
        target_gfx=target_gfx,
    )
    actual = plan.binding
    candidate_platform = (candidate or plan.candidate).get("platform")
    if candidate_platform and candidate_platform != expected.get("target_platform"):
        raise PlanningError(
            f"cross-platform apply is not allowed: candidate={candidate_platform}, target={expected.get('target_platform')}"
        )
    for binding_field in ("target_root", "target_python", "target_platform", "target_gfx", "candidate_hash"):
        if actual.get(binding_field) != expected.get(binding_field):
            raise PlanningError(f"installation plan binding changed: {binding_field}")
    if catalog_hash is not None and actual.get("catalog_hash") != expected.get("catalog_hash"):
        raise PlanningError("installation plan binding changed: catalog_hash")
    if adapter_id is not None and actual.get("adapter_id") != expected.get("adapter_id"):
        raise PlanningError("installation plan binding changed: adapter_id")


@dataclass(frozen=True)
class InstallPlan:
    """A user-approved candidate and optional extension selection."""

    target_root: Path
    candidate: dict
    extensions: tuple[str, ...] = field(default_factory=tuple)
    command: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    binding: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "target_root": str(self.target_root),
            "candidate": self.candidate,
            "extensions": list(self.extensions),
            "command": list(self.command),
            "warnings": list(self.warnings),
            "binding": dict(self.binding),
        }


class PlanningError(ValueError):
    """Raised when a candidate cannot produce an installation plan."""


class InstallationError(PlanningError):
    """Raised when a candidate cannot produce a safe install plan."""


MANAGED_EXACT_NAMES = frozenset(
    {
        "rocm",
        "rocm-bootstrap",
        "rocm-sdk-core",
        "rocm-sdk-devel",
        "rocm-sdk-libraries",
        "rocm-sdk-libraries-custom",
        "torch",
        "torchvision",
        "torchaudio",
    }
)


def normalize_package_name(name):
    return str(name).casefold().replace("_", "-")


def is_managed_package(name):
    normalized = normalize_package_name(name)
    return (
        normalized in MANAGED_EXACT_NAMES
        or normalized.startswith("rocm-sdk-device-")
        or normalized.startswith("amd-torch-device-")
        or normalized.startswith("amd-torchvision-device-")
    )


def package_name_from_requirement(requirement):
    value = unquote(str(requirement)).split("#", 1)[0]
    if "://" in value:
        value = urlparse(value).path.rsplit("/", 1)[-1]
    value = re.sub(r"\.(?:whl|tar\.gz|zip)$", "", value, flags=re.IGNORECASE)
    base = value.split("==", 1)[0].split("[", 1)[0]
    match = re.match(r"^(.+?)-\d", base)
    return normalize_package_name(match.group(1) if match else base)


def candidate_managed_packages(candidate):
    requirements = tuple(candidate.get("wheel_urls") or ()) + tuple(candidate.get("package_specs") or ())
    return {
        package_name_from_requirement(requirement)
        for requirement in requirements
        if is_managed_package(package_name_from_requirement(requirement))
    }


def build_install_plan(
    target,
    candidate,
    *,
    allow_unverified=False,
    catalog_hash=None,
    adapter_id=None,
    target_platform=None,
    target_gfx=None,
):
    """Build a pip command without modifying the target environment."""

    if not candidate.get("artifact_available"):
        raise InstallationError(f"candidate is not artifact-available: {candidate.get('id', 'unknown')}")
    if candidate.get("candidate_kind") == "artifact_only":
        raise InstallationError(
            f"candidate has artifact evidence only and no install source: {candidate.get('id', 'unknown')}"
        )
    if candidate.get("python_compatibility") == "incompatible":
        raise InstallationError(f"candidate is incompatible with target Python: {candidate.get('id', 'unknown')}")

    warnings = []
    resolver_status = candidate.get("resolver_status")
    if resolver_status == "resolver_failed":
        warnings.append(
            "recorded resolver evidence is failed; apply requires a fresh target-bound resolver preflight"
        )
    elif resolver_status in {"not_collected", "unknown"}:
        warnings.append("resolver evidence is not available")
    if candidate.get("python_compatibility") == "unknown":
        warnings.append("Python ABI compatibility is unknown")
    if resolver_status == "resolver_failed" and not allow_unverified:
        warnings.append(
            "apply will continue only if the fresh resolver preflight succeeds"
        )
    if "torchaudio" not in candidate_managed_packages(candidate):
        warnings.append("torchaudio is not included; audio workflows may be unavailable")
    warnings.extend(f"ComfyUI profile: {warning}" for warning in candidate.get("profile_warnings", ()))
    warnings.append("apply removes stale managed ROCm/Torch packages before install")

    python = target.python_executable
    if python is None:
        raise InstallationError("target Python executable was not found")

    wheel_urls = tuple(candidate.get("wheel_urls") or ())
    package_specs = tuple(candidate.get("package_specs") or ())
    if wheel_urls:
        requirements = wheel_urls
    elif package_specs:
        requirements = package_specs
    else:
        raise InstallationError("candidate has no package URLs or exact package specifications")

    command = [str(python), "-m", "pip", "install", "--no-input"]
    if candidate.get("index_url") and not wheel_urls:
        command.extend(("--index-url", candidate["index_url"]))
    command.extend(requirements)
    return InstallPlan(
        target_root=target.root,
        candidate=candidate,
        command=tuple(command),
        warnings=tuple(warnings),
        binding=build_plan_binding(
            target,
            candidate,
            catalog_hash=catalog_hash,
            adapter_id=adapter_id,
            target_platform=target_platform,
            target_gfx=target_gfx,
        ),
    )


def build_plan(target, candidate, extensions=()):
    """Create a plan without installing or modifying the target."""

    if not candidate.get("artifact_available"):
        raise PlanningError(
            f"candidate is not artifact-available: {candidate.get('id', 'unknown')}"
        )
    if candidate.get("candidate_kind") == "artifact_only":
        raise PlanningError(
            f"candidate has artifact evidence only and no install source: {candidate.get('id', 'unknown')}"
        )
    if candidate.get("python_compatibility") == "incompatible":
        raise PlanningError(
            f"candidate is incompatible with target Python: {candidate.get('id', 'unknown')}"
        )
    return InstallPlan(
        target_root=target.root,
        candidate=candidate,
        extensions=tuple(extensions),
        binding=build_plan_binding(target, candidate),
    )
