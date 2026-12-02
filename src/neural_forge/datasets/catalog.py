"""Versioned, bounded ingestion of numeric CSV into the local research catalog."""

import csv
import hashlib
import io
import json
import math
import re
import shutil
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import BinaryIO

from neural_forge.diagnostics import NFError

MAX_CSV_BYTES = 16 << 20
MAX_ROWS = 50_000
MAX_FEATURES = 128
MAX_CLASSES = 128
CATALOG_QUOTA = 2 << 30
_CHUNK = 64 << 10
_ID = re.compile(r"[a-f0-9]{64}")


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


@dataclass(frozen=True, slots=True)
class CSVSpec:
    feature_columns: tuple[str, ...]
    target_column: str
    task: str
    group_column: str | None = None
    time_column: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.feature_columns, (list, tuple)) or not 1 <= len(self.feature_columns) <= MAX_FEATURES:
            raise NFError("E100_DATA_SCHEMA", f"Choose between 1 and {MAX_FEATURES} numeric feature columns")
        names = (*self.feature_columns, self.target_column, *(
            name for name in (self.group_column, self.time_column) if name is not None
        ))
        if not all(isinstance(name, str) and 0 < len(name) <= 128 and name.strip() == name for name in names):
            raise NFError("E100_DATA_SCHEMA", "Column names must be nonempty and at most 128 characters")
        if len(set(names)) != len(names):
            raise NFError("E100_DATA_SCHEMA", "Feature, target, group, and time columns must be distinct")
        if self.task not in ("regression", "binary", "multiclass"):
            raise NFError("E100_DATA_SCHEMA", "Choose a supported supervised task")
        object.__setattr__(self, "feature_columns", tuple(self.feature_columns))


@dataclass(frozen=True, slots=True)
class DatasetVersion:
    version_id: str
    name: str
    source_digest: str
    source_bytes: int
    sample_count: int
    spec: CSVSpec
    classes: tuple[str, ...]
    license: str | None
    created_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id, "manifest_digest": self.version_id,
            "name": self.name, "source_digest": self.source_digest, "source_bytes": self.source_bytes,
            "sample_count": self.sample_count, "classes": list(self.classes),
            **asdict(self.spec), "license": self.license, "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class SampleRecord:
    sample_id: str
    content_hash: str
    features: tuple[float | None, ...]
    target: float | str
    group: str | None
    time: float | None


def _invalid_row(row: int, message: str) -> NFError:
    return NFError("E100_DATA_ROW", message, json_path=f"/rows/{row}",
                   hint="Check the selected CSV columns and data types.")


def _number(text: str, row: int, *, missing: bool = False) -> float | None:
    text = text.strip()
    if missing and not text:
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise _invalid_row(row, "A selected column contains an invalid numeric value") from error
    if not math.isfinite(value):
        raise _invalid_row(row, "Numeric values must be finite")
    return value or 0.0


def _records(stream: BinaryIO, spec: CSVSpec):
    text = io.TextIOWrapper(stream, encoding="utf-8-sig", errors="strict", newline="")
    rows = csv.reader(text, strict=True)
    try:
        header = next(rows, [])
        if (not header or len(header) > 256 or any(not key or len(key) > 128 for key in header)
                or len(set(header)) != len(header)):
            raise NFError("E100_DATA_HEADER", "CSV must have a unique, nonempty header with at most 256 columns")
        positions = {key: index for index, key in enumerate(header)}
        wanted = (*spec.feature_columns, spec.target_column, *(
            key for key in (spec.group_column, spec.time_column) if key is not None
        ))
        if any(key not in positions for key in wanted):
            raise NFError("E100_DATA_HEADER", "One or more selected columns are missing from the CSV header")
        for count, row in enumerate(rows, start=1):
            line = rows.line_num
            if count > MAX_ROWS:
                raise NFError("E100_DATA_LIMIT", f"CSV exceeds the {MAX_ROWS:,} row limit")
            if len(row) != len(header):
                raise _invalid_row(line, "The CSV row has an unexpected number of columns")
            features = tuple(_number(row[positions[key]], line, missing=True) for key in spec.feature_columns)
            raw_target = row[positions[spec.target_column]].strip()
            if spec.task == "regression":
                target = _number(raw_target, line)
            else:
                if not raw_target or len(raw_target) > 128:
                    raise _invalid_row(line, "Class labels must be nonempty and at most 128 characters")
                target = raw_target
            group = None if spec.group_column is None else row[positions[spec.group_column]].strip()
            if group is not None and (not group or len(group) > 128):
                raise _invalid_row(line, "Group IDs must be nonempty and at most 128 characters")
            time = None if spec.time_column is None else _number(row[positions[spec.time_column]], line)
            content_hash = digest([features, target])
            yield SampleRecord(digest([content_hash, group, time]), content_hash, features, target, group, time)
    except (UnicodeError, csv.Error) as error:
        raise _invalid_row(max(1, rows.line_num), "CSV must be well-formed UTF-8 with bounded fields") from error
    finally:
        text.detach()


class _BlobReader(io.RawIOBase):
    def __init__(self, blob: sqlite3.Blob) -> None:
        super().__init__()
        self._blob = blob

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        data = self._blob.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


class DatasetStore:
    """Publish a frozen CSV and its manifest in the same SQLite transaction."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "catalog.sqlite3"
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sources (
                    digest TEXT NOT NULL UNIQUE, bytes INTEGER NOT NULL, content BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    version_id TEXT PRIMARY KEY, source_digest TEXT NOT NULL REFERENCES sources(digest),
                    name TEXT NOT NULL, created_at TEXT NOT NULL, manifest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS preparations (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL,
                    version_id TEXT NOT NULL REFERENCES dataset_versions(version_id),
                    parent_id TEXT REFERENCES preparations(id), body TEXT NOT NULL
                );
            """)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def import_csv(
        self, stream: BinaryIO, *, name: str, spec: CSVSpec, license: str | None = None,
    ) -> DatasetVersion:
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 128
                or license is not None and (not isinstance(license, str) or len(license) > 256)):
            raise NFError("E100_DATA_SCHEMA", "Enter a display name and an optional license label")
        try:
            name.encode("utf-8")
            if license is not None:
                license.encode("utf-8")
        except UnicodeError as error:
            raise NFError("E100_DATA_SCHEMA", "Dataset metadata must use valid Unicode") from error
        with SpooledTemporaryFile(max_size=1 << 20, mode="w+b", dir=self.root) as staged:
            hashed = hashlib.sha256()
            size = 0
            while chunk := stream.read(_CHUNK):
                size += len(chunk)
                if size > MAX_CSV_BYTES:
                    raise NFError("E100_DATA_LIMIT", "CSV exceeds the 16 MiB import limit")
                hashed.update(chunk)
                staged.write(chunk)
            staged.seek(0)
            ids = set()
            classes = set()
            for sample in _records(staged, spec):
                if sample.sample_id in ids:
                    raise NFError("E100_DATA_DUPLICATE", "CSV contains duplicate samples with the same metadata")
                ids.add(sample.sample_id)
                if spec.task != "regression":
                    classes.add(sample.target)
                    if len(classes) > MAX_CLASSES:
                        raise NFError("E100_DATA_CLASSES", f"At most {MAX_CLASSES} class labels are supported")
            if not ids:
                raise NFError("E100_DATA_EMPTY", "CSV contains no samples")
            if (spec.task == "binary" and len(classes) != 2
                    or spec.task == "multiclass" and len(classes) < 2):
                raise NFError("E100_DATA_CLASSES", "Class vocabulary does not match the selected task")
            metadata = {
                "schema_version": 1, "schema": asdict(spec), "source_digest": hashed.hexdigest(),
                "source_bytes": size, "sample_count": len(ids), "classes": sorted(classes), "license": license,
            }
            version_id = digest(metadata)
            self._publish(staged, version_id, name.strip(), metadata)
        return self.get_version(version_id)

    def _publish(self, staged: BinaryIO, version_id: str, name: str, metadata: dict) -> None:
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM dataset_versions WHERE version_id = ?", (version_id,)).fetchone():
                return
            source, size = metadata["source_digest"], metadata["source_bytes"]
            source_exists = db.execute("SELECT 1 FROM sources WHERE digest = ?", (source,)).fetchone() is not None
            manifest = canonical(metadata)
            required = len(manifest) + (0 if source_exists else size)
            if (self.path.stat().st_size + required > CATALOG_QUOTA
                    or shutil.disk_usage(self.root).free < 3 * required + (64 << 20)):
                raise NFError("E600_DATA_QUOTA", "The local research catalog has insufficient disk space")
            if not source_exists:
                cursor = db.execute("INSERT INTO sources VALUES (?, ?, zeroblob(?))", (source, size, size))
                staged.seek(0)
                with db.blobopen("sources", "content", cursor.lastrowid) as blob:
                    while chunk := staged.read(_CHUNK):
                        blob.write(chunk)
            created = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO dataset_versions VALUES (?, ?, ?, ?, ?)",
                       (version_id, source, name, created, manifest.decode("utf-8")))

    @staticmethod
    def _version(row) -> DatasetVersion:
        version_id, name, created, manifest = row
        metadata = json.loads(manifest)
        if digest(metadata) != version_id:
            raise NFError("E600_DATA_INTEGRITY", "The dataset manifest checksum does not match")
        return DatasetVersion(version_id, name, metadata["source_digest"], metadata["source_bytes"],
                              metadata["sample_count"], CSVSpec(**metadata["schema"]), tuple(metadata["classes"]),
                              metadata["license"], created)

    def list_versions(self) -> tuple[DatasetVersion, ...]:
        with closing(self.connect()) as db:
            return tuple(self._version(row) for row in db.execute(
                "SELECT version_id, name, created_at, manifest FROM dataset_versions ORDER BY created_at DESC LIMIT 200"
            ))

    def get_version(self, version_id: str) -> DatasetVersion:
        if not isinstance(version_id, str) or not _ID.fullmatch(version_id):
            raise NFError("E600_DATA_NOT_FOUND", "Dataset version was not found")
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT version_id, name, created_at, manifest FROM dataset_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
        if row is None:
            raise NFError("E600_DATA_NOT_FOUND", "Dataset version was not found")
        return self._version(row)

    def iter_samples(self, version_id: str):
        version = self.get_version(version_id)
        with closing(self.connect()) as db:
            row = db.execute("SELECT rowid, bytes FROM sources WHERE digest = ?", (version.source_digest,)).fetchone()
            if row is None or row[1] != version.source_bytes:
                raise NFError("E600_DATA_INTEGRITY", "The frozen CSV could not be found")
            with db.blobopen("sources", "content", row[0], readonly=True) as blob:
                hashed = hashlib.sha256()
                while chunk := blob.read(_CHUNK):
                    hashed.update(chunk)
                if hashed.hexdigest() != version.source_digest:
                    raise NFError("E600_DATA_INTEGRITY", "The frozen CSV checksum does not match")
                blob.seek(0)
                with io.BufferedReader(_BlobReader(blob)) as stream:
                    yield from _records(stream, version.spec)
