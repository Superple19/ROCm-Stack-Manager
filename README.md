# ROCm Stack Manager

An unofficial command-line ROCm environment manager for ComfyUI installations.
See the [product specification](docs/SPECIFICATION.md), [data and safety contract](docs/CONTRACT.md),
and [architecture](docs/architecture.md). The historical PySide6 interface is
preserved at the Git tag `archive/gui-last`.

The manager never assumes a machine-specific installation path. A target is
provided explicitly or resolved relative to the current working directory.

## Privacy and evidence boundary

All target detection, package inventory, resolver preflight, runtime probes,
and tensor checks run locally on the selected machine. The manager has no
telemetry, background reporting, crash upload, or automatic evidence upload.
Network access is limited to an explicitly invoked catalog refresh and the
package commands the user requests, such as a resolver dry-run or install.

`verify` and `extensions verify` write evidence only to the user-selected
local output path. They never transmit that file. The manager does not operate
a community intake or maintainer review workflow. No local path, token,
hostname, driver detail, GPU result, or environment value is sent automatically.

## Install from a clone

The repository uses a standard `src` package layout. `uv` manages the local
environment and lockfile; do not set `PYTHONPATH` manually.

Pinned official upstream identities for the supported ComfyUI extension
packages are bundled in
`src/rocm_stack_manager/data/extension-sources.json`. Each entry records an
HTTPS GitHub repository, a tag or full commit revision, package names, and
available install methods. This manifest identifies upstream provenance only;
it does not claim ROCm, Torch, GFX, runtime, or performance compatibility.

```powershell
git clone <repository-url>
cd rocm-stack-manager
uv sync --locked
uv run --locked rocm-stack-manager --help
```

## Select and inspect a target

Use a verified Matrix Contract v2 ZIP and select the target and GFX explicitly
when hardware detection cannot identify a single target. Copy the exact
candidate ID from the `candidates` output after reviewing the list.

```powershell
$target = "C:\path\to\ComfyUI"
$bundle = "C:\path\to\rocm-matrix-catalog-YYYY.MM.DD.zip"
$selection = @("--target", $target, "--catalog-bundle", $bundle, "--gfx", "gfx1201")
uv run --locked rocm-stack-manager detect --target $target
uv run --locked rocm-stack-manager candidates @selection --channel stable
$candidate = "candidate-id-from-the-list"
uv run --locked rocm-stack-manager plan @selection --candidate $candidate
uv run --locked rocm-stack-manager resolve @selection --candidate $candidate
uv run --locked rocm-stack-manager verify --target $target --json
```

Use the GFX identifier for the target GPU in place of the example
`gfx1201`. The same Manager commands work on Linux with the target and
bundle paths for that host.

The selected target is expected to contain a `ComfyUI` directory with
`main.py`, or to be the ComfyUI source directory itself. Python executables
are discovered from common portable and virtual-environment locations.

This repository is independent of the ComfyUI source tree. It does not bundle
ComfyUI, ROCm, PyTorch, or third-party wheels. The `candidates` and `plan`
commands are read-only: they consume a local Matrix catalog and produce a
dry-run plan without changing the target environment.
Candidate listing reads the selected interpreter's CPython tag and excludes
artifact candidates whose recorded wheel tags do not support it. Missing ABI
evidence remains explicitly marked as `unknown`.
Candidate output distinguishes `installable` records, which have exact
package specifications or direct wheel URLs, from `artifact_only` records,
which preserve availability evidence but cannot produce an install command.
Manager derives TheRock candidates from Matrix `package_observations` and
its bundled ComfyUI profile. It uses observations for the selected platform,
Python tag, GFX, and source. Every candidate reports a resolver status
separately from local runtime and hardware verification.
The `candidates` command shows `installable` records by default. Use
`--candidate-kind artifact_only` or `--candidate-kind all` to inspect other
records. The included profile and its warnings are application policy.
The `--rocm` filter includes historical candidates when the Matrix catalog has
preserved their complete artifact evidence. A historical version is not shown
as installable merely because a release name exists in documentation.
When `--catalog` and `--catalog-bundle` are omitted, Matrix data is read from
a verified per-user cache. On Windows the default cache is
`%LOCALAPPDATA%\rocm-stack-manager\matrix`; on Linux it is
`~/.cache/rocm-stack-manager/matrix` (or `$XDG_CACHE_HOME`). To populate or
refresh that cache, pass `--catalog-url` with a version-pinned Matrix Release
bundle asset, or set `ROCM_MATRIX_CATALOG_URL`. The URL must point to a
versioned ZIP, not `main` or `latest`. A failed download or validation never
replaces an existing verified bundle. Use `--catalog` for a fully offline JSON
file. When `--gfx` is omitted, a single GFX target reported by the selected
target Python is used automatically; multiple or undetected targets require an
explicit `--gfx` value.
For a pinned Matrix release bundle, pass `--catalog-bundle` with either the
ZIP asset or an extracted bundle directory. The Manager verifies its manifest,
contract version, artifact paths, compatibility, and SHA-256 digests before
loading `data/catalog.json`.
Use a verified local Contract v2 bundle while the published Matrix asset is
still on Contract v1. The
[`catalog-2026.12.11` release](https://github.com/Superple19/ROCm-Evidence-Matrix/releases/tag/catalog-2026.12.11)
is a v1 asset.

Remote bundle loading requires the configured Release asset or trusted HTTPS
mirror to be reachable and publicly readable. If it is unavailable, use
`--catalog` or `--catalog-bundle` with a local source. Every local or cached
catalog is bound to plans by the SHA-256 of the selected catalog file.
Use `catalog-status` to inspect the catalog source, freshness, and recorded
collection status.

The `inventory` command reads installed distributions from the selected target
Python and classifies them against one candidate. Compiled extensions without
matching evidence remain `unknown`; they are never assumed compatible.
The `extensions` command reports known ComfyUI extensions from local inventory
and Matrix-observed artifact versions and target wheel-tag matches. It uses a
configured or cached verified Matrix bundle unless `--offline` is provided. It
does not contact package hosts for extension artifacts, install extensions, or
treat an installed extension as compatible without ABI/runtime evidence.
`not_collected`, `artifact_available`, and compatibility evidence remain
separate states.
`extensions plan` adds the selected core candidate and produces a read-only
extension installation plan. It emits commands only when the Matrix profile
contains an exact source, evidence reference, artifact claim, and matching
platform/Python/GFX/ABI constraints. The current extension profiles are
unverified and therefore remain blocked from installation.
`extensions resolve` runs a targeted `pip --dry-run` for only the selected
core candidate and extension artifacts. It records the exact core candidate
hash and extension candidate ID, never installs packages, and does not test
all historical combinations. An artifact-matched but `unverified` profile may
run this preflight; the result keeps `claim_status: unverified` and is never an
automatic install approval. `extensions verify` runs selected extension
imports and a small target-local GPU tensor smoke test when the target runtime
and hardware are detected. It writes a user-reviewable evidence JSON with
runtime and hardware details; the export is explicitly not promoted to Matrix
compatibility evidence automatically.
`extensions apply` requires both the `apply` action and `--apply`; it creates
an extension-only backup before running any command. If any selected
extension is blocked, unverified, conflicting, or missing evidence, the whole
operation is rejected. An artifact-matched `unverified` extension can be
explicitly approved with `--allow-unverified` after reviewing a successful
targeted `extensions resolve` preflight; this does not promote the profile to
verified. `extensions restore` is dry-run by default and never prunes unrelated
packages.
The `install` command emits a target-local pip command by default. It never
executes pip unless `--apply` is explicitly provided. An apply first runs a
fresh target-bound resolver preflight, stages exact artifacts into a local
wheelhouse, records the current environment, and downloads a separate
hash-verified wheelhouse for that pre-change environment. No uninstall or
install runs unless the pre-change archive is complete and its normalized
package versions match the recorded requirements.
All applies require a successful target-bound resolver preflight and an exact
URL, filename, version, and SHA-256 for every resolved artifact.
`--allow-unverified` can relax the plan's evidence policy.
Before cleanup, Manager revalidates recorded package ownership using the
installed version and RECORD SHA-256. A failed mutation triggers automatic
rollback from the verified backup. On success, restore preserves the recorded
ownership scope and records the restored distributions' current RECORD hashes.
Plans warn when the selected package set does not include `torchaudio`; this is
safe for image-only ComfyUI use but may affect audio workflows.
The `restore` command (also available as `rollback`) accepts a current backup
JSON path and is dry-run by default. Backups created by an apply include a
target-local pre-change wheelhouse and SHA-256 manifest; restore uses `--no-index`,
`--find-links`, and `--require-hashes` against those local artifacts. Older
core v1 backups are accepted only when their wheelhouse matches the recorded
requirements. A missing, damaged, or mismatched v1 wheelhouse is rejected by
default; `--allow-network-restore` explicitly opts into a version-pinned
network restore using the original requirements sidecar after its SHA-256 and
content have been validated.
Restore does not remove extra packages. The backup schema, requirements
sidecar, wheelhouse role, package-version equivalence, manifest, and hashes are validated before a plan is
produced. A dry-run never creates or repairs backup files. Backups created
without a hashed requirements sidecar must first be converted with
`migrate-backup`, which never overwrites the source. Hash verification applies
to archived package bytes; restore does not claim byte-identical Python state
because extra packages are not pruned.
The `verify` command executes only the selected target's Python interpreter. It
does not call a globally installed ROCm executable; host GPU state is reported
separately from target-local Torch, HIP, and ROCm package metadata.
The `resolve` command runs one selected core candidate through
`pip --dry-run --ignore-installed`. It never modifies the target, does not
write Matrix evidence, and returns `resolver_verified` or `resolver_failed`
for that candidate only. Use `--output` to save an explicit local result.

See the [Contract v2 E2E procedure](docs/bundle-e2e-smoke.md) for an
isolated install, upgrade, and rollback exercise. The
[older ComfyUI smoke test](docs/existing-comfyui-e2e.md) records historical
results with Contract v1.

## Repository layout

```text
rocm-stack-manager/
├─ src/
│  └─ rocm_stack_manager/
│     ├─ core/
│     │  ├─ catalog.py
│     │  ├─ hardware.py
│     │  ├─ detection.py
│     │  ├─ planning.py
│     │  ├─ install.py
│     │  ├─ backup.py
│     │  ├─ verify.py
│     │  └─ launch.py
│     ├─ adapters/comfyui/
│     ├─ data/profiles/comfyui/
│     └─ cli.py
├─ tests/
├─ docs/
├─ LICENSE
├─ NOTICE
├─ THIRD_PARTY_NOTICES.md
└─ pyproject.toml
```

Compatibility observations come from ROCm Evidence Matrix. The Manager ships
the ComfyUI profile and keeps application-specific behavior in its adapter.

## Development

```powershell
uv run --locked python -m unittest discover -s tests -v
```

Install the optional development quality tools with the project extra:

```powershell
uv sync --locked --extra dev
```

Install the `prek` commit-message hook once per checkout:

```powershell
uv run --locked prek install --force
```

Commit messages require a Conventional Commit subject, one blank separator
line, and consecutive `-` body bullets.

Run the required lint gate and the advisory analyses:

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked deptry .
uv run --locked vulture src tests --min-confidence 100 --ignore-names options
```

`ruff check` and `pyright` are required in CI. Pyright remains in basic mode.
Formatting, dependency analysis, and dead-code analysis are advisory while
the existing codebase is being cleaned up. Do not run `ruff format --fix` as part of an unrelated
behavior change. Vulture findings require review because CLI entry points and
dynamic adapter loading can look unused to static analysis. The tools are
development-only; the normal Manager installation does not include them.
Import Linter remains intentionally deferred until the adapter boundaries are
stable.
