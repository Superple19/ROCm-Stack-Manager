"""Version-agnostic Contract v2 isolated-venv E2E verification script.

Verifies all Manager Acceptance Criteria against a canonical Matrix Contract v2 bundle:
1. Dynamic selection of an older available Stable stack (V_old) and newest Stable stack (V_new).
2. V_old full-stack install -> V_new upgrade (reusing Manager verified local wheelhouse, zero --extra-index-url)
   -> V_old Verified Rollback, with 100% Resolver <-> Staging URL/filename/version/SHA-256 parity.
3. Externally installed unarchivable +rocm package aborts BEFORE mutation (InstallationError) without --backup-wheelhouse.
4. Same-version external reinstall (mutating .dist-info/RECORD) revokes Manager ownership and protects the package.
5. Post-mutation install failure triggers automatic Verified Rollback + exact owned_packages_snapshot restoration.
6. Manual apply_restore preserves exact owned_packages_snapshot without claiming unowned managed-named packages.
"""

from __future__ import annotations

import argparse
import hashlib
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
    InstallationError,
    apply_install,
    apply_restore,
    read_owned_packages,
    revalidate_owned_document,
)
from rocm_stack_manager.core.planning import normalize_package_name
from rocm_stack_manager.core.resolver import run_resolver

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = REPO_ROOT.parent / "rocm-evidence-matrix" / "dist" / "rocm-matrix-catalog-2026.12.11.zip"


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


def _assert_staging_parity(resolver_result, staging_path: str) -> dict:
    manifest = json.loads((Path(staging_path) / "manifest.json").read_text(encoding="utf-8"))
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
    return {"packages": len(staged_by_pkg), "urls": url_matched, "sha256s": sha_matched}


def run_upgrade_and_rollback_gate(work_root: Path, bundle_path: Path, base_python: Path) -> dict:
    print("=== [Gate 1] Dynamic V_old -> V_new Upgrade & Verified Rollback ===")
    target = _create_isolated_target(work_root / "target_upgrade_rollback", base_python)
    _run([str(target.python_executable), "-m", "pip", "install", "--no-input", "packaging==24.2"])

    catalog_path = ensure_catalog(bundle_path=bundle_path, cache_dir=work_root / "catalog_cache")
    catalog = load_catalog(catalog_path)
    assert catalog.get("schema_version") == 2
    catalog_hash = catalog.get("_catalog_sha256") or catalog.get("_bundle", {}).get("catalog_sha256")
    candidates = iter_candidates(
        catalog,
        platform="windows",
        gfx="gfx1100",
        channel="stable",
        python_tag="cp312",
        lifecycle="current",
    )
    installable = [c for c in candidates if c.get("candidate_kind") == "installable"]
    assert len(installable) >= 2, f"Expected >=2 installable Stable candidates, got {len(installable)}"
    v_new = installable[0]
    v_old = installable[1]
    print(f"Dynamically selected V_old={v_old['torch_version']} and V_new={v_new['torch_version']}")

    # 1. Install V_old
    res_old_plan = run_resolver(target, v_old, catalog_hash=catalog_hash, adapter_id="comfyui", target_gfx="gfx1100", timeout=900)
    assert res_old_plan.status == "resolver_verified", res_old_plan.output
    inst_old = apply_install(
        target,
        v_old,
        resolver_result=res_old_plan,
        catalog_hash=catalog_hash,
        adapter_id="comfyui",
        target_gfx="gfx1100",
        timeout=3600,
    )
    assert inst_old.returncode == 0, inst_old.output[-2000:]
    parity_old = _assert_staging_parity(res_old_plan, inst_old.staging_path)
    assert _installed_packages(target).get("torch") == v_old["torch_version"]
    print(f"V_old installed: torch={v_old['torch_version']} ({parity_old})")

    # 2. Upgrade V_old -> V_new (backs up existing V_old TheRock stack from Manager's verified local wheelhouse!)
    res_new_plan = run_resolver(target, v_new, catalog_hash=catalog_hash, adapter_id="comfyui", target_gfx="gfx1100", timeout=900)
    assert res_new_plan.status == "resolver_verified", res_new_plan.output
    inst_new = apply_install(
        target,
        v_new,
        resolver_result=res_new_plan,
        catalog_hash=catalog_hash,
        adapter_id="comfyui",
        target_gfx="gfx1100",
        timeout=3600,
    )
    assert inst_new.returncode == 0, f"Upgrade V_old->V_new failed:\n{inst_new.output[-2000:]}"
    parity_new = _assert_staging_parity(res_new_plan, inst_new.staging_path)
    assert _installed_packages(target).get("torch") == v_new["torch_version"]
    assert _installed_packages(target).get("packaging") == "24.2"
    print(f"Upgraded V_old -> V_new: torch={v_new['torch_version']} ({parity_new})")

    # 3. Verified Rollback from V_new back to V_old using the offline_hash_verified backup created before upgrade!
    upgrade_backup = load_backup(Path(inst_new.backup_path))
    assert upgrade_backup.restore_mode == "offline_hash_verified"
    assert isinstance(upgrade_backup.owned_packages_snapshot, dict)
    restore_res = apply_restore(target, upgrade_backup, timeout=1800)
    assert restore_res.returncode == 0, restore_res.output[-2000:]
    restored_pkgs = _installed_packages(target)
    assert restored_pkgs.get("torch") == v_old["torch_version"], restored_pkgs.get("torch")
    assert restored_pkgs.get("packaging") == "24.2"
    assert "torch" in read_owned_packages(target)
    assert "packaging" not in read_owned_packages(target)
    print(f"Verified Rollback V_new -> V_old passed: torch={restored_pkgs['torch']}, packaging=24.2")

    return {
        "v_old": v_old["torch_version"],
        "v_new": v_new["torch_version"],
        "parity_old": parity_old,
        "parity_new": parity_new,
        "upgrade_backup_mode": upgrade_backup.restore_mode,
        "rolled_back_torch": restored_pkgs.get("torch"),
    }


def run_external_origin_and_ownership_gates(work_root: Path, base_python: Path) -> dict:
    print("\n=== [Gate 2] Unarchivable External Origin Abort, RECORD Ownership Revocation, & Post-Mutation Rollback ===")

    # 2a. External unarchivable +rocm package aborts BEFORE mutation when no --backup-wheelhouse is supplied
    target_ext = _create_isolated_target(work_root / "target_ext_abort", base_python)
    _run(
        [
            str(target_ext.python_executable),
            "-m",
            "pip",
            "install",
            "--no-input",
            "--no-deps",
            "--index-url",
            "https://stable.repo.amd.com/rocm/whl-next/",
            "rocm==10.2.0",
        ]
    )
    c_bootstrap = {
        "id": "therock:windows:stable:rocm-bootstrap:0.3.0",
        "platform": "windows",
        "artifact_available": True,
        "python_compatibility": "compatible",
        "package_specs": ["rocm-bootstrap==0.3.0"],
        "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
    }
    aborted_cleanly = False
    try:
        apply_install(target_ext, c_bootstrap, timeout=300)
    except InstallationError as err:
        assert "cannot archive the pre-change environment" in str(err)
        aborted_cleanly = True
    assert aborted_cleanly, "Expected InstallationError for externally installed unarchivable rocm==10.2.0!"
    assert "rocm-bootstrap" not in _installed_packages(target_ext)
    print("External unarchivable package aborted cleanly before environment mutation.")

    # 2b. Same-version external reinstall revokes Manager ownership via PEP 376 RECORD SHA-256
    target_own = _create_isolated_target(work_root / "target_record_reval", base_python)
    _run([str(target_own.python_executable), "-m", "pip", "install", "--no-input", "packaging==24.2"])
    res_init = apply_install(target_own, c_bootstrap, timeout=300)
    assert res_init.returncode == 0, res_init.output
    assert read_owned_packages(target_own) == {"rocm-bootstrap"}

    # Mutate .dist-info/RECORD of rocm-bootstrap (simulating same-version external reinstall/modification)
    site_pkgs = Path(target_own.python_executable).parents[1] / "Lib" / "site-packages"
    rec_files = list(site_pkgs.glob("rocm_bootstrap-*.dist-info/RECORD"))
    assert rec_files, f"Expected RECORD file under {site_pkgs}"
    rec_files[0].write_text(rec_files[0].read_text(encoding="utf-8") + "# externally modified\n", encoding="utf-8")
    revalidated = revalidate_owned_document(target_own)
    assert "rocm-bootstrap" not in revalidated["packages"], "Expected RECORD mismatch to revoke ownership!"

    # Installing another candidate MUST NOT uninstall externally-modified rocm-bootstrap
    c_filelock = {
        "id": "therock:windows:stable:filelock",
        "platform": "windows",
        "artifact_available": True,
        "python_compatibility": "compatible",
        "package_specs": ["filelock"],
        "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
    }
    res_fl = apply_install(target_own, c_filelock, timeout=300)
    assert res_fl.returncode == 0, res_fl.output
    assert _installed_packages(target_own).get("rocm-bootstrap") == "0.3.0"
    assert "Removed stale packages" not in res_fl.output

    # Manual apply_restore MUST keep rocm-bootstrap UNOWNED (matching owned_packages_snapshot)
    fl_backup = load_backup(Path(res_fl.backup_path))
    restore_fl = apply_restore(target_own, fl_backup, timeout=300)
    assert restore_fl.returncode == 0, restore_fl.output
    assert "rocm-bootstrap" not in read_owned_packages(target_own)
    print("PEP 376 RECORD ownership revocation & manual restore ownership preservation passed.")

    # 2c. Post-mutation install failure automatic Verified Rollback
    target_rb = _create_isolated_target(work_root / "target_post_mutation_rb", base_python)
    _run([str(target_rb.python_executable), "-m", "pip", "install", "--no-input", "packaging==24.2"])
    res_rb_init = apply_install(target_rb, c_bootstrap, timeout=300)
    assert res_rb_init.returncode == 0, res_rb_init.output
    broken_dir = work_root / "broken_wheels"
    broken_dir.mkdir(parents=True, exist_ok=True)
    broken_whl = broken_dir / "torch-2.15.0-cp312-cp312-win_amd64.whl"
    broken_whl.write_bytes(b"NOT-A-VALID-WHEEL-ZIP")

    def fake_stage(command, **_kwargs):
        dest = Path(command[command.index("--dest") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(broken_whl, dest / broken_whl.name)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    c_fail = {
        "id": "therock:windows:stable:torch:broken",
        "platform": "windows",
        "artifact_available": True,
        "python_compatibility": "compatible",
        "package_specs": ["torch==2.15.0"],
        "index_url": "https://stable.repo.amd.com/rocm/whl-next/",
    }
    def fake_resolver(command, **_kwargs):
        report = Path(command[command.index("--report") + 1])
        report.write_text(json.dumps({"install": [{
            "metadata": {"name": "torch", "version": "2.15.0"},
            "download_info": {
                "url": f"https://example.invalid/{broken_whl.name}",
                "archive_info": {"hashes": {"sha256": hashlib.sha256(broken_whl.read_bytes()).hexdigest()}},
            },
        }]}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    res_fail = apply_install(
        target_rb, c_fail, resolver_runner=fake_resolver, staging_runner=fake_stage, timeout=300
    )
    assert res_fail.returncode != 0
    assert "Removed stale packages: rocm-bootstrap" in res_fail.output
    assert "Automatic rollback status: returncode=0" in res_fail.output
    assert _installed_packages(target_rb).get("rocm-bootstrap") == "0.3.0"
    assert read_owned_packages(target_rb) == {"rocm-bootstrap"}
    print("Post-mutation install failure automatic Verified Rollback passed.")

    return {
        "external_unarchivable_aborted": aborted_cleanly,
        "record_mismatch_revoked_ownership": True,
        "manual_restore_kept_unowned": True,
        "post_mutation_auto_rollback": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run version-agnostic Contract v2 E2E verification.")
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
            "gate_1_upgrade_rollback": run_upgrade_and_rollback_gate(work_root, bundle_path, base_python),
            "gate_2_origin_ownership_rollback": run_external_origin_and_ownership_gates(work_root, base_python),
        }
        print("\n=== ALL VERSION-AGNOSTIC CONTRACT V2 E2E GATES PASSED ===")
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
