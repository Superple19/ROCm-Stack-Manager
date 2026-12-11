# ROCm Stack Manager — Product Specification

> **Status**: Authoritative Specification (Source of Truth)  
> **Scope**: `rocm-stack-manager` (CLI Local Environment Manager for ComfyUI on TheRock ROCm)

## 1. Purpose
`rocm-stack-manager` consumes immutable catalog bundles from `rocm-evidence-matrix` and applies ComfyUI application policy to manage isolated local Python environments with:
1. Evidence-separated candidate selection (observation vs documentation vs profile vs resolver vs runtime).
2. Non-mutating `pip --dry-run --report` preflight resolution.
3. Artifact-identity-verified staging (version, filename, URL, SHA-256 parity) and offline `--require-hashes` installation.
4. Cryptographically revalidated Manager ownership (`managed-ownership.json` with `.dist-info/RECORD` SHA-256).
5. Provenance-verified pre-change backup and **Verified Rollback** (aborting before mutation when rollback cannot be guaranteed).
6. Isolated runtime/hardware verification without evidence promotion.

## 2. Non-Goals
- No GUI (PySide6 removed; archived at `archive/gui-last`).
- No Legacy ROCm / HIP SDK support (archived at `archive/v1-legacy-last`).
- No custom dependency solver.
- No unverified `--extra-index-url` mixing (PyPI + AMD index dependency confusion).
- No unimplemented third-party app adapters (Ollama removed).

## 3. Acceptance Criteria (Maintenance Transition Gate)
1. Version-agnostic E2E (`scripts/verify_e2e_v2.py`) dynamically selects an older available Stable version `V_old` and newer version `V_new` from the final bundle and verifies:
   - `V_old` full-stack install → `V_new` upgrade (using Manager's verified local wheelhouse, zero `--extra-index-url`) → `V_old` Verified Rollback.
   - Externally installed unarchivable `+rocm` package aborts before mutation (`InstallationError`) unless user supplies a verified `--backup-wheelhouse`.
   - Externally replaced package (including same-version reinstall with changed `.dist-info/RECORD`) has Manager ownership revoked and is protected from stale cleanup.
   - Post-mutation install failure triggers automatic Verified Rollback and restores exact `owned_packages_snapshot`.
   - Manual `apply_restore` restores exact `owned_packages_snapshot` without claiming previously unowned packages.
2. All unit tests, `test_architecture.py` (0 cycles, 0 layer violations, 0 private imports), `ruff` (0), and `pyright` (0 errors / 0 warnings) pass.
3. GPU runtime verification remains explicitly `not_collected` when no AMD GPU hardware is present on the host.
