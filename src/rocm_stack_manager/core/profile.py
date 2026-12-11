"""Load and apply machine-readable application profile constraints."""

from importlib import resources
import json
from pathlib import Path

from packaging.version import InvalidVersion, Version


class ProfileError(ValueError):
    """Raised when an application profile cannot be loaded."""


def _validate_comfyui_profile(profile, source):
    if not isinstance(profile, dict) or profile.get("id") != "comfyui" or profile.get("profile_kind") != "application":
        raise ProfileError(f"unsupported ComfyUI profile: {source}")
    if not isinstance(profile.get("constraints"), list):
        raise ProfileError(f"ComfyUI profile has no constraints: {source}")
    return profile


def load_profile(path):
    profile_path = Path(path).expanduser().resolve()
    try:
        with profile_path.open(encoding="utf-8") as handle:
            profile = json.load(handle)
    except OSError as error:
        raise ProfileError(f"cannot read profile: {profile_path}") from error
    except json.JSONDecodeError as error:
        raise ProfileError(f"invalid profile: {profile_path}") from error
    return _validate_comfyui_profile(profile, profile_path)


def load_bundled_comfyui_profile():
    """Load Manager's bundled ComfyUI application policy profile."""

    try:
        resource = resources.files("rocm_stack_manager").joinpath("data", "profiles", "comfyui", "profile.json")
        profile = json.loads(resource.read_text(encoding="utf-8"))
    except (FileNotFoundError, ModuleNotFoundError, OSError, json.JSONDecodeError) as error:
        raise ProfileError(f"cannot read bundled ComfyUI profile: {error}") from error
    return _validate_comfyui_profile(profile, "bundled:comfyui/profile.json")


def load_bundled_comfyui_extension_profiles():
    """Load Manager's bundled ComfyUI extension policy profiles."""

    profiles = {}
    try:
        extension_dir = resources.files("rocm_stack_manager").joinpath("data", "profiles", "comfyui", "extensions")
        entries = sorted(extension_dir.iterdir(), key=lambda item: item.name)
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return profiles
    for entry in entries:
        if not entry.name.endswith(".json"):
            continue
        try:
            document = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProfileError(f"invalid bundled extension profile {entry.name}: {error}") from error
        profile_id = document.get("id", "")
        if isinstance(profile_id, str) and profile_id.startswith("comfyui."):
            profiles[profile_id.removeprefix("comfyui.")] = document
    return profiles


def _constraints(profile):
    return {constraint.get("id"): constraint for constraint in profile.get("constraints", ())}


def _parse_series(value):
    try:
        return Version(str(value))
    except InvalidVersion:
        return None


def build_profile_package_specs(profile, *, gfx, torch_version):
    """Build core package specifications declared by the application profile."""

    if not (gfx and torch_version):
        return []
    constraints = _constraints(profile) if isinstance(profile, dict) else {}
    torch_value = constraints.get("torch-rocm", {}).get("value", {})
    templates = torch_value.get("package_spec_templates") if isinstance(torch_value, dict) else None
    if isinstance(templates, list) and templates:
        return [
            str(template).format(gfx=gfx, torch_version=torch_version)
            for template in templates
            if isinstance(template, str) and template.strip()
        ]
    return [f"torch[device-{gfx}]=={torch_version}"]


def evaluate_candidate(candidate, profile):
    """Evaluate documented profile scope without claiming runtime success."""

    if not profile:
        return "unknown", (), None
    constraints = _constraints(profile)
    incompatible_warnings = []
    unverified_warnings = []

    supported_platforms = constraints.get("supported-platform", {}).get("value")
    if isinstance(supported_platforms, list) and candidate.get("platform") not in supported_platforms:
        incompatible_warnings.append(f"platform {candidate.get('platform')} is outside the ComfyUI profile")

    channel_value = constraints.get("rocm-channel", {}).get("value", {})
    allowed_channels = channel_value.get("allowed") if isinstance(channel_value, dict) else None
    if isinstance(allowed_channels, list) and candidate.get("channel") not in allowed_channels:
        incompatible_warnings.append(f"channel {candidate.get('channel')} is outside the ComfyUI profile")

    package_value = constraints.get("rocm-package-candidate", {}).get("value", {})
    if isinstance(package_value, dict):
        families = package_value.get("distribution_families")
        if isinstance(families, list) and candidate.get("distribution_family") not in families:
            incompatible_warnings.append(f"distribution family {candidate.get('distribution_family')} is outside the ComfyUI profile")

    torch_value = constraints.get("torch-rocm", {}).get("value", {})
    torch_version = str(candidate.get("torch_version") or "")
    torch_parts = torch_version.split("+", 1)[0].split(".")
    torch_series = ".".join(torch_parts[:2]) if len(torch_parts) >= 2 else ""
    if isinstance(torch_value, dict) and torch_series:
        min_series = torch_value.get("min_torch_series")
        documented_series = torch_value.get("documented_torch_series")
        allowed_series = torch_value.get("torch_series")
        parsed_torch = _parse_series(torch_series)
        parsed_min = _parse_series(min_series) if min_series else None
        if parsed_torch is not None and parsed_min is not None and parsed_torch < parsed_min:
            incompatible_warnings.append(
                f"Torch series {torch_series} is below the minimum ComfyUI profile baseline ({min_series})"
            )
        elif isinstance(documented_series, list) and torch_series not in documented_series:
            unverified_warnings.append(
                f"Torch series {torch_series} is unverified against the documented ComfyUI baseline"
            )
        elif isinstance(allowed_series, list) and torch_series not in allowed_series:
            incompatible_warnings.append(f"Torch series {torch_series} is outside the documented ComfyUI profile")

    if incompatible_warnings:
        status = "out_of_profile"
    elif unverified_warnings:
        status = "unverified"
    else:
        status = "documented"
    return status, tuple(incompatible_warnings + unverified_warnings), profile.get("id")
