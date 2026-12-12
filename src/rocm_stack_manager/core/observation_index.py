"""Streaming JSON reader and local SQLite lookup index for v2 package observations."""

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile


INDEX_FORMAT_VERSION = "1"
_HASH_CHUNK_SIZE = 1024 * 1024
_JSON_CHUNK_SIZE = 256 * 1024
_SQLITE_BATCH_SIZE = 500
_AVAILABLE_TORCH_DEVICES_QUERY = "SELECT source_id, version FROM available_torch_devices WHERE gfx = ?"
_TORCH_OBSERVATIONS_SELECT = """
    SELECT
        id,
        platform,
        channel,
        rocm_version,
        version,
        source_id,
        record_kind,
        availability,
        is_latest,
        has_available_artifacts,
        available_python_tags_json,
        observed_python_tags_json,
        observed_gfx_targets_json
    FROM torch_observations
"""


class ObservationIndexError(ValueError):
    """Raised when a package-observations JSON file or SQLite index is invalid."""


def canonical_sha256_stream(stream, *, chunk_size=_HASH_CHUNK_SIZE):
    """Compute SHA-256 of a binary stream after normalizing CRLF to LF in chunks."""

    hasher = hashlib.sha256()
    pending_cr = False
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        if pending_cr:
            if chunk.startswith(b"\n"):
                hasher.update(b"\n")
                chunk = chunk[1:]
            else:
                hasher.update(b"\r")
            pending_cr = False
        if chunk.endswith(b"\r"):
            pending_cr = True
            chunk = chunk[:-1]
        if chunk:
            hasher.update(chunk.replace(b"\r\n", b"\n"))
    if pending_cr:
        hasher.update(b"\r")
    return hasher.hexdigest()


def canonical_sha256_file(path, *, chunk_size=_HASH_CHUNK_SIZE):
    """Compute canonical LF-normalized SHA-256 of a file without loading it into RAM."""

    with Path(path).open("rb") as handle:
        return canonical_sha256_stream(handle, chunk_size=chunk_size)


def sha256_file(path, *, chunk_size=_HASH_CHUNK_SIZE):
    """Compute raw SHA-256 of a file in chunks."""

    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class _StreamingJsonReader:
    """Minimal stdlib streaming reader for top-level JSON objects with a large array."""

    def __init__(self, handle, *, chunk_size=_JSON_CHUNK_SIZE):
        self._handle = handle
        self._chunk_size = chunk_size
        self._decoder = json.JSONDecoder()
        self._buf = ""
        self._pos = 0
        self._eof = False

    def _fill(self):
        if self._eof:
            return False
        chunk = self._handle.read(self._chunk_size)
        if not chunk:
            self._eof = True
            return False
        if self._pos:
            self._buf = self._buf[self._pos :] + chunk
            self._pos = 0
        else:
            self._buf += chunk
        return True

    def _compact(self):
        if self._pos >= self._chunk_size:
            self._buf = self._buf[self._pos :]
            self._pos = 0

    def _skip_ws(self):
        while True:
            length = len(self._buf)
            while self._pos < length and self._buf[self._pos] in " \t\r\n":
                self._pos += 1
            if self._pos < length:
                return
            if not self._fill():
                return

    def _peek(self):
        self._skip_ws()
        if self._pos >= len(self._buf):
            return ""
        return self._buf[self._pos]

    def _expect(self, char):
        actual = self._peek()
        if actual != char:
            raise ObservationIndexError(f"expected {char!r} while streaming JSON, got {actual!r}")
        self._pos += 1

    def _decode_value(self):
        self._skip_ws()
        while True:
            if self._pos >= len(self._buf):
                if not self._fill():
                    raise ObservationIndexError("unexpected end of JSON input")
                self._skip_ws()
                if self._pos >= len(self._buf):
                    raise ObservationIndexError("unexpected end of JSON input")
            try:
                value, end = self._decoder.raw_decode(self._buf, self._pos)
                self._pos = end
                self._compact()
                return value
            except json.JSONDecodeError as error:
                if self._eof or not self._fill():
                    raise ObservationIndexError(f"invalid JSON while streaming: {error}") from error

    def read_observations(self, on_package):
        """Stream top-level fields, invoking on_package(record) for each package entry."""

        metadata = {}
        saw_packages = False
        self._expect("{")
        if self._peek() == "}":
            self._pos += 1
            self._skip_ws()
            if self._pos < len(self._buf):
                raise ObservationIndexError("unexpected trailing data after JSON object")
            return metadata, saw_packages

        while True:
            key = self._decode_value()
            if not isinstance(key, str):
                raise ObservationIndexError("JSON object key must be a string")
            self._expect(":")
            if key == "packages":
                saw_packages = True
                self._expect("[")
                if self._peek() == "]":
                    self._pos += 1
                else:
                    while True:
                        record = self._decode_value()
                        if not isinstance(record, dict):
                            raise ObservationIndexError("package observation entry must be a JSON object")
                        on_package(record)
                        delim = self._peek()
                        if delim == ",":
                            self._pos += 1
                        elif delim == "]":
                            self._pos += 1
                            break
                        else:
                            raise ObservationIndexError(
                                f"expected ',' or ']' in packages array, got {delim!r}"
                            )
            else:
                metadata[key] = self._decode_value()

            delim = self._peek()
            if delim == ",":
                self._pos += 1
            elif delim == "}":
                self._pos += 1
                break
            else:
                raise ObservationIndexError(f"expected ',' or '}}' in JSON object, got {delim!r}")

        self._skip_ws()
        if self._pos < len(self._buf):
            raise ObservationIndexError("unexpected trailing data after JSON object")
        return metadata, saw_packages


@dataclass(frozen=True)
class ObservationIndex:
    """Lightweight handle to a verified local SQLite index of v2 package observations."""

    db_path: Path
    observations_sha256: str
    schema_version: int
    sources: dict

    def query_torch_observations(self, *, platform, gfx, channel=None, rocm_version=None):
        """Return matching torch rows and available device keys for one (platform, gfx) query."""

        if not gfx:
            return [], set()

        clauses = ["platform = ?"]
        params = [platform]
        if channel:
            clauses.append("channel = ?")
            params.append(channel)
        if rocm_version:
            clauses.append("rocm_version = ?")
            params.append(rocm_version)
        where_sql = " AND ".join(clauses)

        uri = f"{self.db_path.as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            device_rows = conn.execute(_AVAILABLE_TORCH_DEVICES_QUERY, (gfx,)).fetchall()
            available_devices = {(row["source_id"], row["version"]) for row in device_rows}

            torch_rows = conn.execute(
                f"{_TORCH_OBSERVATIONS_SELECT} WHERE {where_sql}",
                params,
            ).fetchall()
            return [dict(row) for row in torch_rows], available_devices


def _try_open_existing_index(db_path, *, expected_sha256, expected_schema_version=None):
    if not db_path.is_file():
        return None
    try:
        uri = f"{db_path.as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if meta.get("index_format_version") != INDEX_FORMAT_VERSION:
                return None
            if meta.get("observations_sha256") != expected_sha256:
                return None
            schema_version = int(meta["schema_version"])
            if expected_schema_version is not None and schema_version != expected_schema_version:
                return None
            # Prepare the lookup queries to verify their tables and columns without scanning rows.
            conn.execute(f"{_AVAILABLE_TORCH_DEVICES_QUERY} LIMIT 0", ("",))
            conn.execute(f"{_TORCH_OBSERVATIONS_SELECT} LIMIT 0")
            sources = {}
            for source_id, payload_json in conn.execute("SELECT source_id, payload_json FROM sources").fetchall():
                sources[source_id] = json.loads(payload_json)
            return ObservationIndex(
                db_path=db_path,
                observations_sha256=expected_sha256,
                schema_version=schema_version,
                sources=sources,
            )
    except (OSError, ValueError, KeyError, sqlite3.Error, json.JSONDecodeError):
        return None


def _build_index(observations_path, db_path, *, observations_sha256, expected_schema_version=None):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=".observations-index-",
        suffix=".sqlite",
        dir=str(db_path.parent),
    )
    os.close(descriptor)
    temp_path = Path(temp_name)
    try:
        with closing(sqlite3.connect(str(temp_path))) as conn:
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.executescript(
                """
                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE sources (
                    source_id TEXT PRIMARY KEY,
                    url TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE available_torch_devices (
                    gfx TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    PRIMARY KEY (gfx, source_id, version)
                ) WITHOUT ROWID;
                CREATE TABLE torch_observations (
                    id TEXT NOT NULL,
                    platform TEXT,
                    channel TEXT,
                    rocm_version TEXT,
                    version TEXT,
                    source_id TEXT,
                    record_kind TEXT NOT NULL,
                    availability TEXT NOT NULL,
                    is_latest INTEGER NOT NULL,
                    has_available_artifacts INTEGER NOT NULL,
                    available_python_tags_json TEXT NOT NULL,
                    observed_python_tags_json TEXT NOT NULL,
                    observed_gfx_targets_json TEXT NOT NULL
                );
                CREATE INDEX idx_torch_platform_channel_rocm
                    ON torch_observations (platform, channel, rocm_version);
                """
            )

            device_batch = []
            torch_batch = []

            def flush_batches():
                if device_batch:
                    conn.executemany(
                        "INSERT OR IGNORE INTO available_torch_devices (gfx, source_id, version) VALUES (?, ?, ?)",
                        device_batch,
                    )
                    device_batch.clear()
                if torch_batch:
                    conn.executemany(
                        """
                        INSERT INTO torch_observations (
                            id, platform, channel, rocm_version, version, source_id,
                            record_kind, availability, is_latest, has_available_artifacts,
                            available_python_tags_json, observed_python_tags_json,
                            observed_gfx_targets_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        torch_batch,
                    )
                    torch_batch.clear()

            def on_package(rec):
                pkg_name = rec.get("package_name") or ""
                if pkg_name.startswith("amd-torch-device-"):
                    if rec.get("record_kind") == "active" and rec.get("availability") == "available":
                        rec_gfx = pkg_name.removeprefix("amd-torch-device-")
                        source_id = rec.get("source_id")
                        version = rec.get("version")
                        if rec_gfx and source_id is not None and version is not None:
                            device_batch.append((rec_gfx, str(source_id), str(version)))
                            if len(device_batch) >= _SQLITE_BATCH_SIZE:
                                flush_batches()
                    return

                if rec.get("distribution_family") != "therock" or pkg_name != "torch":
                    return

                available_artifacts = [
                    art for art in (rec.get("artifacts") or ()) if isinstance(art, dict) and art.get("availability") == "available"
                ]
                available_py_tags = sorted(
                    {str(art["python_tag"]) for art in available_artifacts if art.get("python_tag")}
                )
                observed_py_tags = list(rec.get("observed_python_tags") or ())
                observed_gfx_targets = list(rec.get("observed_gfx_targets") or ())
                torch_batch.append(
                    (
                        str(rec.get("id") or ""),
                        rec.get("platform"),
                        rec.get("channel"),
                        rec.get("rocm_version"),
                        rec.get("version"),
                        rec.get("source_id"),
                        rec.get("record_kind", "active"),
                        rec.get("availability", "unknown"),
                        1 if rec.get("is_latest") else 0,
                        1 if available_artifacts else 0,
                        json.dumps(available_py_tags, separators=(",", ":")),
                        json.dumps(observed_py_tags, separators=(",", ":")),
                        json.dumps(observed_gfx_targets, separators=(",", ":")),
                    )
                )
                if len(torch_batch) >= _SQLITE_BATCH_SIZE:
                    flush_batches()

            try:
                with Path(observations_path).open("r", encoding="utf-8") as handle:
                    reader = _StreamingJsonReader(handle)
                    metadata, saw_packages = reader.read_observations(on_package)
            except OSError as error:
                raise ObservationIndexError(f"cannot read package observations: {observations_path}") from error

            if not saw_packages:
                raise ObservationIndexError("package observations JSON has no packages array")
            schema_version = metadata.get("schema_version")
            if not isinstance(schema_version, int):
                raise ObservationIndexError("package observations JSON has no integer schema_version")
            if expected_schema_version is not None and schema_version != expected_schema_version:
                raise ObservationIndexError(
                    f"package observations schema version mismatch: expected {expected_schema_version}, got {schema_version}"
                )

            flush_batches()

            raw_sources = metadata.get("sources")
            sources = raw_sources if isinstance(raw_sources, dict) else {}
            conn.executemany(
                "INSERT INTO sources (source_id, url, payload_json) VALUES (?, ?, ?)",
                [
                    (
                        str(source_id),
                        source.get("url") if isinstance(source, dict) else None,
                        json.dumps(source, sort_keys=True, separators=(",", ":")),
                    )
                    for source_id, source in sources.items()
                ],
            )
            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [
                    ("index_format_version", INDEX_FORMAT_VERSION),
                    ("observations_sha256", observations_sha256),
                    ("schema_version", str(schema_version)),
                    ("generated_at", str(metadata.get("generated_at") or "")),
                ],
            )
            conn.commit()

        os.replace(temp_path, db_path)
        return ObservationIndex(
            db_path=db_path,
            observations_sha256=observations_sha256,
            schema_version=schema_version,
            sources=sources,
        )
    finally:
        temp_path.unlink(missing_ok=True)


def open_or_build_observation_index(
    observations_path,
    *,
    index_dir,
    expected_sha256=None,
    expected_schema_version=None,
):
    """Open an existing verified SQLite observation index, or stream-build it on first use."""

    observations_path = Path(observations_path).expanduser().resolve()
    observations_sha256 = expected_sha256 or canonical_sha256_file(observations_path)
    db_path = Path(index_dir).expanduser().resolve() / f"observations-v{INDEX_FORMAT_VERSION}-{observations_sha256}.sqlite"

    existing = _try_open_existing_index(
        db_path,
        expected_sha256=observations_sha256,
        expected_schema_version=expected_schema_version,
    )
    if existing is not None:
        return existing

    return _build_index(
        observations_path,
        db_path,
        observations_sha256=observations_sha256,
        expected_schema_version=expected_schema_version,
    )
