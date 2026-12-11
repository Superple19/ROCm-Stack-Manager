"""Reproducible Contract v2 full-stack isolated-venv E2E verification script.

Verifies all 5 Stage 3A/3C real-world gates against a canonical Matrix Contract v2 bundle:
1. Full PyTorch + ROCm stack (22 packages) isolated venv install & restore.
2. Resolver -> Staging artifact URL, filename, version, and SHA-256 identity parity.
3. Pre-existing installed packages backup & offline hash-verified restore (including version rollback).
4. Post-mutation install failure automatic rollback of package state and managed-ownership.json.
5. Unowned package preservation during stale cleanup in a real isolated venv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from rocm_stack_manager.core.backup import load_backup
from rocm_stack_manager.core.catalog import ensure_catalog, iter_candidates, load_catalog
from rocm_stack_manager.core.detection import detect_target
from rocm_stack_manager.core.install import (
    apply_install,
    apply_restore,
    read_owned_packages,
    write_owned_packages,
)
from rocm_stack_manager.core.planning import normalize_package_name
from rocm_stack_manager.core.resolver import run_resolver

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = REPO_ROOT.parent / "rocm-evidence-matrix" / "dist" / "rocm-matrix-catalog-2026.12.11.zip"
TARGET_CANDIDATE_ID = "therock:windows:stable:torch:2.15.0+rocm10.2.0:gfx1100"


def _resolve_base_python(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    base = Path(getattr(sys, "_base_executable", sys.executable))
    if base.is_file():
        return base
    return Path(sys.executable)


def _run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _create_isolated_target(root: Path, base_python: Path):
    (root / "ComfyUI").mkdir(parents=True, exist_ok=True)
    (root / "ComfyUI" / "main.py").write_text("# isolated e2e comfyui target\n", encoding="utf-8")
    venv_dir = root / "python_env"
    _run([str(base_python), "-m", "venv", str(venv_dir)])
    target = detect_target(root)
    if target.python_executable is None:
        raise RuntimeError(f"detect_target did not find python executable under {root}")
    return target


def _installed_packages(target) -> dict[str, str]:
    proc = _run([str(target.python_executable), "-m", "pip", "list", "--format=json"])
    items = json.loads(proc.stdout)
    return {normalize_package_name(item["name"]): str(item["version"]) for item in items}


def run_checks_1_2_3(work_root: Path, bundle_path: Path, base_python: Path) -> dict:
    print("=== [Checks 1, 2, 3] Full PyTorch+ROCm stack install, URL/hash parity, & pre-existing restore ===")
    target = _create_isolated_target(work_root / "target_full_stack", base_python)

    _run([str(target.python_executable), "-m", "pip", "install", "--no-input", "filelock==3.16.0", "packaging==24.2"])
    pre_packages = _installed_packages(target)
    assert pre_packages["filelock"] == "3.16.0", pre_packages
    assert pre_packages["packaging"] == "24.2", pre_packages
    print(f"Pre-existing packages installed: filelock={pre_packages['filelock']}, packaging={pre_packages['packaging']}")

    catalog_path = ensure_catalog(bundle_path=bundle_path, cache_dir=work_root / "catalog_cache")
    catalog = load_catalog(catalog_path)
    assert catalog.get("schema_version") == 2, catalog.get("schema_version")
    catalog_hash = catalog.get("_catalog_sha256") or catalog.get("_bundle", {}).get("catalog_sha256")
    candidates = iter_candidates(catalog, platform="windows", gfx="gfx1100", python_tag="cp312")
    selected = next((c for c in candidates if c.get("id") == TARGET_CANDIDATE_ID), None)
    assert selected is not None, f"Candidate {TARGET_CANDIDATE_ID} not found in v2 bundle"

    resolver_result = run_resolver(
        target,
        selected,
        catalog_hash=catalog_hash,
        adapter_id="comfyui",
        target_gfx="gfx1100",
        timeout=900,
    )
    assert resolver_result.status == "resolver_verified", resolver_result.output
    assert len(resolver_result.resolved_packages) >= 20, resolver_result.resolved_packages
    assert set(resolver_result.resolved_artifacts) == set(resolver_result.resolved_packages)
    print(f"Resolver verified {len(resolver_result.resolved_packages)} packages.")

    install_result = apply_install(
        target,
        selected,
        resolver_result=resolver_result,
        catalog_hash=catalog_hash,
        adapter_id="comfyui",
        target_gfx="gfx1100",
        timeout=3600,
    )
    assert install_result.returncode == 0, f"apply_install failed:\n{install_result.output[-2000:]}"
    assert install_result.staging_path is not None
    assert install_result.backup_path is not None
    print("Full-stack apply_install succeeded (returncode=0).")

    manifest_path = Path(install_result.staging_path) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    staged_by_pkg = {normalize_package_name(item["package"]): item for item in manifest["files"]}
    assert set(staged_by_pkg) == set(resolver_result.resolved_artifacts)
    url_matched = 0
    sha_matched = 0
    for pkg, expected in resolver_result.resolved_artifacts.items():
        actual = staged_by_pkg[pkg]
        assert actual["version"] == expected["version"]
        if expected.get("filename"):
            assert actual["filename"] == expected["filename"]
        if expected.get("url"):
            assert actual["source"] == expected["url"]
            url_matched += 1
        if expected.get("sha256"):
            assert actual["sha256"].lower() == expected["sha256"].lower()
            sha_matched += 1
    print(
        f"Resolver <-> Staging parity verified: {len(staged_by_pkg)}/{len(staged_by_pkg)} versions & filenames, "
        f"{url_matched} URLs, {sha_matched} SHA-256 hashes matched."
    )

    post_packages = _installed_packages(target)
    for pkg, expected_ver in resolver_result.resolved_packages.items():
        assert post_packages.get(pkg) == expected_ver, f"Installed mismatch for {pkg}"
    assert post_packages["packaging"] == "24.2"
    import_check = _run(
        [
            str(target.python_executable),
            "-c",
            (
                "import json, torch, torchvision, torchaudio, rocm_bootstrap; "
                "print(json.dumps({"
                "'torch': torch.__version__, "
                "'torchvision': torchvision.__version__, "
                "'torchaudio': torchaudio.__version__, "
                "'rocm_bootstrap': getattr(rocm_bootstrap, '__version__', 'imported')"
                "}))"
            ),
        ]
    )
    imported_versions = json.loads(import_check.stdout.strip().splitlines()[-1])
    print(f"Isolated venv import check passed: {imported_versions}")

    owned_after_install = read_owned_packages(target)
    for required_pkg in (
        "torch",
        "torchvision",
        "torchaudio",
        "rocm",
        "rocm-bootstrap",
        "amd-torch-device-gfx1100",
        "rocm-sdk-device-gfx1100",
    ):
        assert required_pkg in owned_after_install, owned_after_install
    assert "packaging" not in owned_after_install
    assert "filelock" not in owned_after_install

    backup = load_backup(Path(install_result.backup_path))
    assert backup.restore_mode == "offline_hash_verified", backup.restore_mode
    filelock_during = post_packages["filelock"]
    restore_result = apply_restore(target, backup, timeout=900)
    assert restore_result.returncode == 0, f"apply_restore failed:\n{restore_result.output[-2000:]}"
    restored_packages = _installed_packages(target)
    assert restored_packages["filelock"] == "3.16.0"
    assert restored_packages["packaging"] == "24.2"
    owned_after_restore = read_owned_packages(target)
    assert owned_after_restore == set()
    print(
        f"Offline hash-verified restore passed: filelock rolled back {filelock_during} -> {restored_packages['filelock']}, "
        f"packaging={restored_packages['packaging']}, owned={sorted(owned_after_restore)}."
    )

    return {
        "candidate_id": TARGET_CANDIDATE_ID,
        "resolved_count": len(resolver_result.resolved_packages),
        "staged_count": len(staged_by_pkg),
        "url_matched": url_matched,
        "sha256_matched": sha_matched,
        "imported_versions": imported_versions,
        "owned_after_install": sorted(owned_after_install),
        "filelock_pre": "3.16.0",
        "filelock_installed": filelock_during,
        "filelock_restored": restored_packages["filelock"],
        "backup_restore_mode": backup.restore_mode,
        "owned_after_restore": sorted(owned_after_restore),
    }


def run_check_4_post_mutation_failure_rollback(work_root: Path, base_python: Path) -> dict:
    print("\n=== [Check 4] Post-mutation install failure automatic rollback ===")
    target = _create_isolated_target(work_root / "target_post_mutation_rollback", base_python)

    _run([str(target.python_executable), "-m", "pip", "install", "--no-input", "packaging==24.2"])
    c_initial = {
        "id": "therock:windows:stable:rocm-bootstrap:0.3.0",
        "platform": "windows",
        "artifact_available": True,
        "python_compatibility": "compatible",
        "package_specs": ["rocm-bootstrap==0.3.0"],
        "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
    }
    res1 = apply_install(target, c_initial, timeout=300)
    assert res1.returncode == 0, res1.output
    assert _installed_packages(target).get("rocm-bootstrap") == "0.3.0"
    assert read_owned_packages(target) == {"rocm-bootstrap"}

    # Candidate does NOT include rocm-bootstrap -> stale cleanup ACTUALLY uninstalls rocm-bootstrap first,
    # then pip install fails on a corrupted wheel -> automatic rollback MUST reinstall rocm-bootstrap==0.3.0
    # from the pre-change offline_hash_verified backup and preserve managed-ownership.json!
    c_fail = {
        "id": "therock:windows:stable:torch:corrupted-after-stale-uninstall",
        "platform": "windows",
        "artifact_available": True,
        "python_compatibility": "compatible",
        "package_specs": ["torch==2.15.0"],
        "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
    }
    broken_dir = work_root / "broken_wheels"
    broken_dir.mkdir(parents=True, exist_ok=True)
    broken_whl = broken_dir / "torch-2.15.0-cp312-cp312-win_amd64.whl"
    broken_whl.write_bytes(b"NOT-A-VALID-WHEEL-ZIP-PAYLOAD")

    def fake_stage_download(command, **_kwargs):
        dest = Path(command[command.index("--dest") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(broken_whl, dest / broken_whl.name)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    res_fail = apply_install(
        target,
        c_fail,
        allow_unverified=True,
        staging_runner=fake_stage_download,
        timeout=300,
    )
    assert res_fail.returncode != 0, "Expected pip install of corrupted wheel to fail!"
    assert "Removed stale packages: rocm-bootstrap" in res_fail.output, res_fail.output
    assert "Automatic rollback status: returncode=0" in res_fail.output, res_fail.output
    pkgs_after_fail = _installed_packages(target)
    owned_after_fail = read_owned_packages(target)
    assert pkgs_after_fail.get("rocm-bootstrap") == "0.3.0", pkgs_after_fail
    assert pkgs_after_fail.get("packaging") == "24.2", pkgs_after_fail
    assert owned_after_fail == {"rocm-bootstrap"}, owned_after_fail
    print(
        f"Post-mutation failure rollback verified: stale rocm-bootstrap uninstalled then failed (rc={res_fail.returncode}), "
        f"auto-rolled back to rocm-bootstrap={pkgs_after_fail['rocm-bootstrap']}, "
        f"packaging={pkgs_after_fail['packaging']}, owned={sorted(owned_after_fail)}."
    )
    return {
        "failed_returncode": res_fail.returncode,
        "stale_uninstalled_before_failure": True,
        "auto_rollback_succeeded": True,
        "rocm_bootstrap_after_rollback": pkgs_after_fail.get("rocm-bootstrap"),
        "packaging_after_rollback": pkgs_after_fail.get("packaging"),
        "owned_after_rollback": sorted(owned_after_fail),
    }


def run_check_5_unowned_preservation(work_root: Path, base_python: Path) -> dict:
    print("\n=== [Check 5] Unowned package preservation during stale cleanup ===")
    target = _create_isolated_target(work_root / "target_unowned_preservation", base_python)

    _run(
        [
            str(target.python_executable),
            "-m",
            "pip",
            "install",
            "--no-input",
            "--index-url",
            "https://stable.repo.amd.com/rocm/whl-next/",
            "rocm-bootstrap==0.3.0",
        ]
    )
    _run([str(target.python_executable), "-m", "pip", "install", "--no-input", "packaging==24.2"])
    write_owned_packages(target, ["amd-torch-device-gfx1201"], candidate_id="prev")

    c_other = {
        "id": "therock:windows:stable:filelock-only",
        "platform": "windows",
        "artifact_available": True,
        "python_compatibility": "compatible",
        "package_specs": ["filelock"],
        "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
    }
    res = apply_install(target, c_other, timeout=300)
    assert res.returncode == 0, res.output
    pkgs_after = _installed_packages(target)
    assert pkgs_after.get("rocm-bootstrap") == "0.3.0", pkgs_after
    assert pkgs_after.get("packaging") == "24.2", pkgs_after
    assert "filelock" in pkgs_after
    print(
        f"Unowned preservation verified: rocm-bootstrap={pkgs_after['rocm-bootstrap']} (preserved), "
        f"packaging={pkgs_after['packaging']} (preserved), filelock={pkgs_after['filelock']} (installed)."
    )
    return {
        "rocm_bootstrap_preserved": pkgs_after.get("rocm-bootstrap"),
        "packaging_preserved": pkgs_after.get("packaging"),
        "filelock_installed": pkgs_after.get("filelock"),
        "removed_stale_in_output": "Removed stale packages" in res.output,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Contract v2 isolated-venv E2E verification.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Path to Matrix Contract v2 bundle ZIP.")
    parser.add_argument("--python", default=None, help="Base Python 3.12 executable for isolated venv creation.")
    args = parser.parse_args(argv)

    bundle_path = args.bundle.expanduser().resolve()
    if not bundle_path.is_file():
        raise SystemExit(f"Contract v2 bundle not found: {bundle_path}")
    base_python = _resolve_base_python(args.python)

    with tempfile.TemporaryDirectory(prefix="rocm-v2-e2e-") as tmp:
        work_root = Path(tmp)
        results = {
            "bundle": str(bundle_path),
            "checks_1_2_3": run_checks_1_2_3(work_root, bundle_path, base_python),
            "check_4": run_check_4_post_mutation_failure_rollback(work_root, base_python),
            "check_5": run_check_5_unowned_preservation(work_root, base_python),
        }
        print("\n=== ALL 5 CONTRACT V2 E2E CHECKS PASSED ===")
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
