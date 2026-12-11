# Contract v2 bundle E2E

Run the Windows smoke test from the Manager checkout with Python 3.12 and a
verified, pinned Matrix Contract v2 ZIP. Use a locally built or published v2
bundle as the input. The test creates its own disposable ComfyUI-shaped
targets and virtual environments.

```powershell
uv sync --locked
$bundle = "C:\path\to\rocm-matrix-catalog-YYYY.MM.DD.zip"
uv run --locked python scripts/verify_e2e_v2.py --bundle $bundle
```

The script selects two available Stable candidates from the bundle. It checks
artifact version, filename, URL, and SHA-256 parity after staging, installs the
older candidate, upgrades using the verified wheelhouse, and restores the
older version. It also exercises unarchivable external packages, ownership
revocation after a RECORD change, manual restore, and automatic rollback.

This gate covers installation and recovery. Runtime and physical GPU checks
are separate. Run target-local `verify` for the actual hardware and retain
`not_collected` for checks that have not run.

The committed `tests/fixtures/matrix-bundle-v2/` directory supports offline unit
tests. Use a real Contract v2 ZIP and upstream package access for the E2E gate.
