# ROCm Stack Manager — Data Contract & Safety Invariants

## 1. Matrix Bundle Consumption Contract
- Manager verifies bundle `manifest.json`, declared `contract_version`, `manager_compatibility.min`, member path safety, and every artifact SHA-256 before loading.
- Breaking Matrix schema changes increment `contract_version` so incompatible Manager versions fail closed.

## 2. Policy vs Observation Separation
- `catalog.py` exposes Matrix observation facts without fabricating package combinations.
- Application requirements (e.g., ComfyUI's `torch[device-{gfx}]=={version}`, companion `torchvision`/`torchaudio` specs, minimum Torch series) are declared in `data/profiles/comfyui/profile.json` and evaluated by `profile.py`, with final dependency resolution delegated to `pip`.

## 3. Ownership Revalidation Contract (`managed-ownership.json` v2)
- After a successful install (`returncode == 0`), Manager records per owned package:
  - `version`, `artifact_sha256`, `filename`, `source_url`, `wheelhouse_path`, `installed_at`, and **`record_sha256`** (the SHA-256 of the installed distribution's `.dist-info/RECORD` file per PEP 376).
- **Revalidation Guarantee & Scope**:
  - Before treating any installed package as Manager-owned (for stale cleanup or backup wheelhouse reuse), Manager verifies **both** installed `version == recorded version` **and** current `.dist-info/RECORD` SHA-256 == `recorded record_sha256`.
  - If a user externally reinstalled even the **exact same version** from another source or modified its installation record, `.dist-info/RECORD` diverges (or is absent) and Manager **revokes ownership**, treating the package as user-managed.
  - Note: This detects package-level reinstalls and RECORD mutations; it does not hash every unpacked binary file on disk on every run.

## 4. Provenance-Verified Backup & Verified Rollback Contract
- Per PEP 610, standard index-based `pip install` does not write `direct_url.json`. Manager therefore separates backup sources strictly:
  1. **Revalidated Manager-owned packages**: copied directly from Manager's verified local `wheelhouse_path` after verifying `artifact_sha256` (offline, zero network).
  2. **User-supplied `--backup-wheelhouse <dir>`**: verified local wheel/sdist matching exact `(package, version)` for externally installed packages.
  3. **PEP 610 `direct_url.json` single-origin archive** or **standard PyPI package**: downloaded from that single origin (`--no-deps`). A direct archive must provide an original SHA-256 that matches its downloaded bytes.
  4. **Unarchivable / unknown-origin packages**: **ABORT before mutating the environment** (`InstallationError`). Manager never guesses `--extra-index-url` or silently degrades to `network_version_pinned`.
- Every pre-change backup records `owned_packages_snapshot` (the revalidated ownership manifest at backup time). Automatic and manual restore preserve the recorded ownership scope. The restore function writes the restored distributions' current RECORD hashes after a successful restore.
- Because `pip`-based restoration can itself fail on OS/filesystem errors, recovery is defined strictly as **Verified Rollback** (not atomic transactional recovery).

## 5. Supply-Chain Isolation
- Core resolver, core staging, backup archiving, and extension resolution prohibit unverified `--extra-index-url` mixing.
- Extension source commit SHA pinning (40-character SHA-1) is preserved.
