# ROCm Stack Manager — Architecture & Data Flow

## 1. Responsibility Boundary
- **Matrix**: Observes upstream indexes/docs and publishes verified catalog bundles.
- **Manager**: Consumes bundles, detects target environment (OS, Python ABI, GFX, installed packages), owns ComfyUI application policy (`data/profiles/comfyui/`), invokes `pip` for dependency resolution, stages with URL/filename/SHA-256 parity, verifies backup & ownership, executes install/rollback, and probes runtime.
- **`pip`**: Resolves dependencies from a single `--index-url` and installs from hash-verified local wheelhouses.

## 2. Execution Flow
```
Matrix Bundle (Contract v2)
  └─> catalog.py: verify manifest, SHA-256, schema, freshness
  └─> profile.py + data/profiles/comfyui/profile.json: declare required package specs & evaluate policy
  └─> planning.py: bind target root, python, platform, gfx, candidate_hash, catalog_hash
  └─> resolver.py: pip install --dry-run --ignore-installed --report --index-url <single-index>
  └─> staging.py: download exact resolver URLs with --no-deps -> verify version, filename, URL, SHA-256
  └─> backup.py: pip freeze --all + owned_packages_snapshot -> archive wheelhouse from verified provenance
        (Manager wheelhouse -> user --backup-wheelhouse -> verified PEP 610 archive or PyPI)
  └─> install.py: revalidate ownership (version + .dist-info/RECORD SHA-256)
        -> remove stale owned packages -> pip install --no-index --find-links --require-hashes
        -> on success: write managed-ownership.json (with RECORD SHA-256 & wheelhouse path)
        -> on post-mutation failure: automatic Verified Rollback
        -> only restore writes restored ownership and the installed RECORD hashes after rollback
  └─> verify.py + hardware.py: isolated runtime probe (no evidence promotion)
```

## 3. Layering Guardrails
Enforced by `tests/test_architecture.py`:
- `core` never imports `adapters` or `cli`.
- Zero circular dependencies and zero cross-module private (`_name`) imports.
