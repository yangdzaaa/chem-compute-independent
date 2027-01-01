"""Exact file screening of grouped RF snapshots. Optional family review; no dispatch."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import stat
import struct
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from chem_compute_ml.candidate_eligibility import ExactIdentifier, family_review
from chem_compute_ml.feature_domain import feature_support
from chem_compute_ml.grouped_regression import (
    GROUP_KEYS,
    Candidate,
    Column,
    _Record,
    missing_group_label,
)
from chem_compute_ml.json_records import parse_json_record
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.portable_forest import _score_forest, verify_group_scope, versions

_SHA = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
_ID = Annotated[str, Field(max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")]
_UNIQUE_KEYS = ("sample_id", "task_id", "source_sha256")
_LINKS = {
    "task_id": "T",
    "source_sha256": "S",
    "material_id": "M",
    "parent_id": "P",
    "rotation_group": "R",
}
_IDENTITIES = ("sample_id", *_LINKS)
# New eligibility rules need new ranks, but not new predictions.
_RANK_VERSION = "v3"
_SUPPORT = ("inside", "unverified", "outside")
_MAX_ROWS = 8192
_MAX_PAGE = 1000
_INDEX_ROWS = 32768
_INDEX_ENTRY = struct.Struct(">QQQ")  # original line, byte offset, global tie count
_LINE_BYTES = 128 * 1024
_BATCH_BYTES = 4 * 1024 * 1024
_digest: Callable[[object], str] = digest
_versions: Callable[[], dict[str, str]] = versions
_support: Callable[[dict[str, object], list[list[float]], list[dict[str, object]]], None] = (
    feature_support
)


class ForestFile(_Record):
    path: str
    expected_sha256: _SHA
    expected_group_scope_sha256: _SHA | None = None


class PageReview(_Record):
    """One unit per unseen connected family on a pinned page. No reservation or dispatch."""

    expected_ranking_file_sha256: _SHA
    budget: int = Field(ge=0, le=32, description="Remaining unit-cost slots for this page only.")
    exclude_sample_ids: list[_ID] = Field(
        default_factory=list, description="Exclude entire families, including prior pages' choices.",
    )


class ReviewCursor(_Record):
    """Replay the immediately preceding pinned review. Not an authorization."""

    previous: PageReview
    plan_sha256: _SHA


class PredictionWindow(_Record):
    """Closed interval for the arithmetic mean prediction, in the model's target units."""

    minimum: float
    maximum: float


class StreamingRequest(_Record):
    source_path: str
    source_format: Literal["jsonl", "sqlite"] = Field(
        default="jsonl",
        description="SQLite: closed snapshot, candidates(position INTEGER PRIMARY KEY, payload TEXT NOT NULL), "
                    "dense positions 1..expected_rows; payload is one candidate JSON object.",
    )
    expected_source_sha256: _SHA
    expected_rows: int = Field(ge=1)
    checkpoint_dir: str
    models: list[ForestFile] = Field(min_length=1, max_length=4)
    features: list[Column] = Field(min_length=1, max_length=512)
    direction: Literal["minimize", "maximize"]
    prediction_window: PredictionWindow | None = None
    outside: Literal["explore", "exclude"]
    top_k: int = Field(ge=1, le=_MAX_PAGE)
    follow_up: PageReview | None = None
    resume_review: ReviewCursor | None = None
    rank_offset: int = Field(default=0, ge=0, le=2**63 - 1)
    batch_size: int = Field(default=1024, ge=1, le=_MAX_ROWS)
    max_batches: int | None = Field(default=None, ge=1)


class _Row(Candidate):
    _offset: int = PrivateAttr()
    sample_id: _ID
    task_id: _ID
    source_sha256: str = Field(pattern="^[0-9a-fA-F]{64}$")
    # Optional group, not a unique task/source. Omit when absent to retain
    # byte-identical row and ranking digests for previous JSONL files.
    structure_sha256: _SHA | None = Field(default=None, exclude_if=lambda v: v is None)
    # A locator only. Bind to this exact normalized row; do not open attachments
    # at score time, infer filenames from sample IDs, or change legacy digests.
    poscar_path: ExactIdentifier | None = Field(default=None, max_length=4096, exclude_if=lambda v: v is None)
    material_id: _ID
    parent_id: _ID
    rotation_group: _ID
    element: _ID | None = None
    material_class: _ID | None = None
    species: _ID | None = None

    @field_validator("element", "material_class", mode="before")
    @classmethod
    def _blank_category(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


class _Partition(_Record):
    count: int = Field(gt=0)
    sha256: _SHA


class _Version(BaseModel):
    sha256: _SHA
    group_scope_sha256: _SHA | None = None
    partitions: dict[str, _Partition]


class _Forest(BaseModel):
    """Consumed fields only. Check the digest of the entire original export first."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    target: Column
    dataset_version: _Version
    trees: list[object]
    training_bounds: list[list[float]] = Field(min_length=2, max_length=2)
    feature_domain: dict[str, object]
    label_context: dict[str, str] | None
    label_provenance: dict[str, object] | None = None
    seen: dict[str, list[str]]
    leave_out_by: Literal["element", "material_class", "parent_id", "material_id"] | None
    held_out_categories: list[str]
    model_driven_expansion: Literal[
        "stop_baseline_not_improved", "requires_independent_evidence", "unassessed"
    ] = "unassessed"
    calibration: dict[str, str | float | int]


@dataclass
class _Progress:
    new_batches: int = 0
    reused_rows: int = 0
    processed_rows: int = 0
    checkpoint_sha256: str = ""
    blocks_sha256: str = ""


_Chunk = tuple[int, list[_Row], Iterator[tuple[int, *tuple[float, ...]]]]


def _check_holdout(model: _Forest) -> None:
    """Check what can be established from the exported sets before reopening any scores."""
    axis, held = model.leave_out_by, model.held_out_categories
    parts = model.dataset_version.partitions
    if set(parts) not in ({"train", "test", "calibration"}, {"grouped_cv"}):
        raise ValueError("incomplete_model_partitions")
    if not axis or "test" not in parts:
        if held:
            raise ValueError("unexpected_holdout_categories")
        return
    # _check_groups forbids a class appearing in both calibration and test.
    if (
        not 2 <= len(held) <= parts["calibration"].count + parts["test"].count
        or len(set(held)) != len(held)
        or any(missing_group_label(x) or x != x.strip() for x in held)
        or (axis in GROUP_KEYS and not set(model.seen[axis]).issuperset(held))
    ):
        raise ValueError("incomplete_holdout_categories")
    if axis == "element":
        from ase.data import atomic_numbers

        if any(not atomic_numbers.get(x) for x in held):
            raise ValueError("invalid_element_holdout_categories")


def _models(
    request: StreamingRequest,
) -> tuple[list[_Forest], dict[str, set[str]], dict[Path, tuple[int, ...]]]:
    models = []
    hashes = [ref.expected_sha256 for ref in request.models]
    if len(set(hashes)) != len(hashes):
        raise ValueError("duplicate_stream_model")
    features = [f.model_dump() for f in request.features]
    compatibility = None
    identities: dict[Path, tuple[int, ...]] = {}
    for ref in request.models:
        path = Path(ref.path)
        with PinnedOutputDirectory(path.parent) as parent:
            raw, identities[path] = parent.read_bytes(path.name, max_bytes=32 * 1024 * 1024)
        model = parse_json_record(raw.decode("utf-8"))
        if _digest(model) != ref.expected_sha256:
            raise ValueError("artifact_digest_mismatch")
        if (
            model["format"] != "grouped_rf_json_v1"
            or model["matrix_spec"] is not None
            or model["preprocessing"] != "ordered_float32"
            or model["features"] != features
        ):
            raise ValueError("stream_requires_matching_numeric_grouped_forest")
        if model["versions"] != _versions():
            raise ValueError("dependency_version_mismatch")
        forest = _Forest.model_validate(model)
        if len(forest.training_bounds[0]) != len(features) or any(
            lo > hi for lo, hi in zip(*forest.training_bounds, strict=True)
        ):
            raise ValueError("invalid_training_bounds")
        radius = forest.calibration.get("radius")
        if forest.calibration.get("status") == "empirical" and (
            not isinstance(radius, (float, int)) or radius < 0
        ):
            raise ValueError("invalid_calibration_radius")
        version = model["dataset_version"]
        if _digest(version["partitions"]) != version["sha256"]:
            raise ValueError("stream_dataset_digest_mismatch")
        _check_holdout(forest)
        if (
            ref.expected_group_scope_sha256 is not None
            and ref.expected_group_scope_sha256 != version.get("group_scope_sha256")
        ):
            raise ValueError("group_scope_pin_mismatch")
        verify_group_scope(model, require=True)
        if not model["group_identity_complete"]:
            raise ValueError("incomplete_model_identities")
        scope = (
            version,
            forest.target,
            model["label_context"],
            model.get("label_provenance"),
            model["seen"],
            model["leave_out_by"],
            model["held_out_categories"],
        )
        if compatibility is not None and compatibility != scope:
            raise ValueError("incompatible_stream_models")
        compatibility = scope
        models.append(forest)
    first = models[0]
    seen = {key: set(first.seen[key]) for key in _IDENTITIES}
    if any(
        not group or any(missing_group_label(x) or x != x.strip() for x in group)
        for group in seen.values()
    ):
        raise ValueError("incomplete_model_identities")
    if structures := first.seen.get("structure_sha256"):
        seen["structure_sha256"] = set(structures)
    parts = first.dataset_version.partitions
    total = sum(p.count for p in parts.values())
    if any(len(seen[key]) != total for key in _UNIQUE_KEYS):
        raise ValueError("incomplete_model_identities")
    if any(
        len(s) != 64 or any(c not in "0123456789abcdef" for c in s) for s in seen["source_sha256"]
    ):
        raise ValueError("invalid_model_sources")
    return models, seen, identities


def _score(models: list[_Forest], rows: list[_Row]) -> Iterator[tuple[int, *tuple[float, ...]]]:
    import numpy as np

    values = [r.values for r in rows]
    x = np.asarray(values, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("invalid_candidate_matrix")
    outputs = []
    for model in models:
        # Same float32 branches and float64 accumulation as predict_grouped_v1.
        predictions, _ = _score_forest(model.trees, x, 0)
        low, high = model.training_bounds
        report: list[dict[str, object]] = [
            {
                "outside_features": any(
                    not a <= v <= b for v, a, b in zip(row, low, high, strict=True)
                )
            }
            for row in values
        ]
        _support(model.feature_domain, values, report)
        outputs.append(list(zip(predictions, report, strict=True)))
    for votes in zip(*outputs, strict=True):
        if not all(math.isfinite(v) for v, _ in votes):
            raise ValueError("nonfinite_prediction")
        yield (
            max(_SUPPORT.index(str(d["status"])) for _, d in votes),
            *(float(pred) for pred, _ in votes),
        )


def _fingerprint(s: os.stat_result) -> tuple[int, ...]:
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)


class _SqliteRows:
    """Seekable positions for the same scoring and paging logic as a JSONL input."""

    def __init__(self, db: sqlite3.Connection, count: int):
        self.db = db
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-2048")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2 * _LINE_BYTES)
        tables = db.execute("PRAGMA main.table_list('candidates')").fetchall()
        if len(tables) != 1 or tables[0][2:5] != ("table", 2, 0):
            raise ValueError("stream_sqlite_requires_candidates_table")
        columns = db.execute("PRAGMA main.table_xinfo('candidates')").fetchall()
        if ([(r[1], r[2], r[5], r[6]) for r in columns] != [
            ("position", "INTEGER", 1, 0), ("payload", "TEXT", 0, 0),
        ] or not columns[1][3]):
            raise ValueError("stream_sqlite_requires_position_and_payload")
        # Only accept a rowid alias, not a separate PK index (e.g. PRIMARY KEY DESC).
        if any(index[3] == "pk" for index in db.execute("PRAGMA main.index_list('candidates')")):
            raise ValueError("stream_sqlite_requires_position_rowid")
        # Separate aggregates allow SQLite to use its fast count and two extremal lookups.
        bounds = db.execute(
            "SELECT (SELECT count(*) FROM candidates), (SELECT min(position) FROM candidates), "
            "(SELECT max(position) FROM candidates)"
        ).fetchone()
        if bounds != (count, 1, count):
            raise ValueError("stream_sqlite_requires_dense_positions")
        self.seek(0)

    def seek(self, offset: int) -> None:
        self.offset = offset
        self.cursor = self.db.execute("SELECT payload FROM candidates WHERE position > ? ORDER BY position", (offset,))

    def tell(self) -> int:
        return self.offset

    def readline(self, limit: int) -> bytes:
        row = self.cursor.fetchone()
        if row is None:
            return b""
        self.offset += 1
        if not isinstance(row[0], str):
            raise ValueError(f"invalid_stream_row:{self.offset}")
        return (row[0].encode("utf-8") + b"\n")[:limit]


_Input = BinaryIO | _SqliteRows


def _check_snapshot(path: Path, header: bytes) -> None:
    if (header[:16] != b"SQLite format 3\x00" or header[18:20] != b"\x01\x01"
            or any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal"))):
        raise ValueError("stream_sqlite_requires_closed_rollback_snapshot")


@contextmanager
def _source(path: Path, expected: str, count: int, source_format: str) -> Iterator[_Input]:
    with PinnedOutputDirectory(path.parent) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent.fd)
        with os.fdopen(fd, "rb") as handle:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ValueError("stream_source_not_regular")
            content = hashlib.sha256()
            lines = 0
            end = b""
            while block := handle.read(1024 * 1024):
                content.update(block)
                if source_format == "jsonl":
                    lines += block.count(b"\n")
                    end = block[-1:]
            if content.hexdigest() != expected:
                raise ValueError("source_digest_mismatch")
            handle.seek(0)
            if source_format == "sqlite":
                header = handle.read(100)
                _check_snapshot(path, header)
                parent.verify()
                if _fingerprint(before) != _fingerprint(path.lstat()):
                    raise ValueError("stream_source_changed")
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                    yield _SqliteRows(db, count)
                _check_snapshot(path, header)
            else:
                if lines + int(end not in (b"", b"\n")) != count:
                    raise ValueError("source_row_count_mismatch")
                yield handle
            parent.verify()
            after = os.stat(path.name, dir_fd=parent.fd, follow_symlinks=False)
            if _fingerprint(before) != _fingerprint(after):
                raise ValueError("stream_source_changed")


def _batch(
    handle: _Input, first: int, count: int, width: int, *, parse: bool = True
) -> tuple[list[_Row], bytes]:
    rows = []
    content = hashlib.sha256()
    offset = handle.tell()
    consumed = 0
    for line in range(first, first + count):
        raw = handle.readline(_LINE_BYTES + 1)
        if not raw:
            raise ValueError("source_row_count_mismatch")
        if len(raw) > _LINE_BYTES:
            raise ValueError(f"stream_row_too_large:{line}")
        content.update(raw)
        if not parse:
            continue
        try:
            row = _Row.model_validate(parse_json_record(raw.decode("utf-8")))
            if len(row.values) != width or any(
                missing_group_label(getattr(row, k)) for k in _IDENTITIES
            ):
                raise ValueError("bad_identity_or_width")
        except (ValueError, RecursionError, OverflowError) as exc:
            raise ValueError(f"invalid_stream_row:{line}") from exc
        row.source_sha256 = row.source_sha256.lower()
        row._offset = offset
        offset = handle.tell() if isinstance(handle, _SqliteRows) else offset + len(raw)
        consumed += len(raw)
        rows.append(row)
        if consumed >= _BATCH_BYTES:
            break
    return rows, content.digest()


def _cached(directory: PinnedOutputDirectory, name: str, limit: int) -> bytes | None:
    try:
        data, _ = directory.read_bytes(name, max_bytes=limit)
        return data
    except FileNotFoundError:
        return None


def _commit(directory: PinnedOutputDirectory, name: str, data: bytes) -> None:
    directory.verify()
    try:
        publish_new_bytes(Path(name), data, parent_fd=directory.fd)
    except FileExistsError:
        if _cached(directory, name, len(data)) != data:
            raise ValueError("stream_checkpoint_collision") from None
    directory.verify()


def _chunks(
    request: StreamingRequest,
    models: list[_Forest],
    directory: PinnedOutputDirectory,
    handle: _Input,
    binding: str,
    progress: _Progress,
    *,
    stage: bool = False,
    read_only: bool = False,
) -> Iterator[_Chunk]:
    # A leading checksum binds exact input bytes, score contract and start line.
    # Chunk lengths are recovered from the bytes, independent of the next batch size.
    codec = struct.Struct(">B" + "d" * len(models))
    first = 1
    scanned = hashlib.sha256()
    blocks = hashlib.sha256()
    while first <= request.expected_rows:
        name = f"rows-{first:012d}.bin"
        data = _cached(directory, name, 32 + _MAX_ROWS * codec.size)
        remaining = request.expected_rows - first + 1
        if data is None:
            if read_only or request.follow_up:
                raise ValueError("stream_checkpoint_missing")
            if request.max_batches == progress.new_batches:
                return
            count = min(remaining, request.batch_size)
        else:
            count, rest = divmod(len(data) - 32, codec.size)
            if rest or not 1 <= count <= remaining:
                raise ValueError("stream_checkpoint_invalid")
        split_cached = data is not None and not stage and count > request.batch_size
        start = handle.tell()
        parse = data is None or not (stage or split_cached)
        rows, block = _batch(handle, first, count, len(request.features), parse=parse)
        prefix = bytes.fromhex(binding) + struct.pack(">Q", first) + block
        if data is None:
            count = len(rows)
            payload = b"".join(codec.pack(*vote) for vote in _score(models, rows))
            data = hashlib.sha256(prefix + payload).digest() + payload
            _commit(directory, name, data)
            progress.new_batches += 1
        else:
            if (parse and count != len(rows)) or hashlib.sha256(
                prefix + data[32:]
            ).digest() != data[:32]:
                raise ValueError("stream_checkpoint_invalid")
            progress.reused_rows += count
        scanned.update(data[:32])
        blocks.update(hashlib.sha256(data).digest())
        progress.processed_rows = first + count - 1
        progress.checkpoint_sha256 = scanned.hexdigest()
        if split_cached:
            # Verify the old block before using it, but honor a reduced
            # memory budget even when the original writer used larger pages.
            handle.seek(start)
            for offset in range(0, count, request.batch_size):
                n = min(request.batch_size, count - offset)
                rows, _ = _batch(handle, first + offset, n, len(request.features))
                pos = 32 + offset * codec.size
                yield first + offset, rows, codec.iter_unpack(data[pos : pos + n * codec.size])
        elif not stage:
            yield first, rows, codec.iter_unpack(data[32:])
        first += count
    if handle.readline(1):
        raise ValueError("source_row_count_mismatch")
    progress.blocks_sha256 = blocks.hexdigest()


def _links(row: _Row, value: str | None) -> Iterator[tuple[str, str, str | None]]:
    # Distinct calculations on one geometry share isolation and family checks.
    if row.structure_sha256:
        yield row.sample_id, "G" + row.structure_sha256, value
    for field, prefix in _LINKS.items():
        yield row.sample_id, prefix + getattr(row, field), value if field in GROUP_KEYS else None


def _ingest(
    db: sqlite3.Connection,
    chunk: _Chunk,
    seen: dict[str, set[str]],
    held: set[str],
    category: str | None,
) -> None:
    first, rows, scores = chunk
    items = []
    edges: list[tuple[str, str, str | None]] = []
    if category == "element":
        # Match _check_groups in grouped_regression. Unknown symbols must
        # not count as evidence that this row is outside a held-out category.
        from ase.data import atomic_numbers

    for line, (row, (support, *votes)) in enumerate(zip(rows, scores, strict=True), first):
        if support >= len(_SUPPORT) or not all(math.isfinite(x) for x in votes):
            raise ValueError("invalid_stream_prediction")
        key = row.sample_id
        protected = any(getattr(row, field) in prior for field, prior in seen.items())
        value = getattr(row, category) if category else None
        if category:
            if missing_group_label(value) or (
                category == "element" and not atomic_numbers.get(value or "")
            ):
                protected = True
                value = None
            elif value in held:
                protected = True
        prediction = math.fsum(votes) / len(votes)
        items.append(
            (
                key,
                bytes.fromhex(_digest(row.model_dump())),
                line,
                prediction,
                support,
                protected,
                row._offset,
            )
        )
        edges.extend(_links(row, value))
    db.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?)", items)
    db.executemany("INSERT INTO links VALUES (?,?,?)", edges)


class _Index(_Record):
    """Only persisted for pools larger than a single maximum-size result."""

    order_sha256: _SHA
    blocks_sha256: _SHA
    pool_sha256: _SHA
    unique_ids: int
    duplicate_rows: int
    conflicting_ids: int
    directly_protected_ids: int
    ambiguous_task_or_source_keys: int
    conflicting_group_keys: int
    excluded_component_ids: int
    outside_or_unverified_ids: int
    prediction_window_excluded_ids: int | None = Field(default=None, ge=0, exclude_if=lambda n: n is None)
    eligible_count: int = Field(ge=0)
    _small: bytes = PrivateAttr(default=b"")


def _window_suffix(request: StreamingRequest) -> str:
    # Score blocks depend only on the source and model. Never reuse ordering
    # or a pinned page across distinct prediction windows.
    window = request.prediction_window
    return "-window-" + _digest(window.model_dump()) if window else ""


def _index_name(request: StreamingRequest, start: int | None = None) -> str:
    prefix = f"order-{_RANK_VERSION}-{request.direction}-{request.outside}{_window_suffix(request)}"
    return prefix + (".meta" if start is None else f"-{start}.bin")


def _index_bytes(index: _Index, token: str, name: str) -> bytes:
    body = index.model_dump_json().encode()
    return hashlib.sha256(token.encode() + name.encode() + body).digest() + body


def _restore_index(
    directory: PinnedOutputDirectory, request: StreamingRequest, token: str
) -> _Index | None:
    if request.expected_rows <= _MAX_PAGE:
        return None
    name = _index_name(request)
    raw = _cached(directory, name, 4096)
    if raw is None:
        return None
    if hashlib.sha256(token.encode() + name.encode() + raw[32:]).digest() != raw[:32]:
        raise ValueError("stream_index_invalid")
    index = _Index.model_validate_json(raw[32:])
    if index.eligible_count > request.expected_rows:
        raise ValueError("stream_index_invalid")
    return index


def _page_positions(
    index: _Index,
    directory: PinnedOutputDirectory,
    request: StreamingRequest,
) -> list[tuple[int, int, int]]:
    # Full binary integrity pass, but deserialize only the requested positions.
    page: list[tuple[int, int, int]] = []
    checksum = hashlib.sha256()
    for start in range(0, index.eligible_count, _INDEX_ROWS):
        size = min(_INDEX_ROWS, index.eligible_count - start) * _INDEX_ENTRY.size
        data = index._small or _cached(directory, _index_name(request, start), size)
        if data is None or len(data) != size:
            raise ValueError("stream_index_incomplete")
        checksum.update(data)
        lo = max(0, request.rank_offset - start)
        hi = min(_INDEX_ROWS, request.rank_offset + request.top_k - start)
        if lo < hi:
            page.extend(
                _INDEX_ENTRY.iter_unpack(data[lo * _INDEX_ENTRY.size : hi * _INDEX_ENTRY.size])
            )
    if checksum.hexdigest() != index.order_sha256:
        raise ValueError("stream_index_invalid")
    return page


def _page(
    request: StreamingRequest,
    directory: PinnedOutputDirectory,
    index: _Index,
    handle: _Input,
    progress: _Progress,
) -> dict[str, object]:
    page = _page_positions(index, directory, request)
    # The source digest was verified independently. Bind all score blocks,
    # including those absent from this page, to the original verified scan.
    pending = sorted((line for line, _, _ in page), reverse=True)
    predictions: dict[int, tuple[int, *tuple[float, ...]]] = {}
    codec = struct.Struct(">B" + "d" * len(request.models))
    blocks = hashlib.sha256()
    headers = hashlib.sha256()
    first = 1
    while first <= request.expected_rows:
        data = _cached(directory, f"rows-{first:012d}.bin", 32 + _MAX_ROWS * codec.size)
        if data is None:
            raise ValueError("stream_checkpoint_missing")
        count, rest = divmod(len(data) - 32, codec.size)
        if rest or not 1 <= count <= request.expected_rows - first + 1:
            raise ValueError("stream_checkpoint_invalid")
        blocks.update(hashlib.sha256(data).digest())
        headers.update(data[:32])
        while pending and pending[-1] < first + count:
            line = pending.pop()
            if line < first or line in predictions:
                raise ValueError("stream_index_invalid")
            predictions[line] = codec.unpack_from(data, 32 + (line - first) * codec.size)
        first += count
    if blocks.hexdigest() != index.blocks_sha256 or pending:
        raise ValueError("stream_checkpoint_invalid")
    progress.processed_rows = request.expected_rows
    if not progress.new_batches:
        progress.reused_rows = request.expected_rows
    progress.checkpoint_sha256 = headers.hexdigest()
    top: list[dict[str, object]] = []
    boundary_ties = page[-1][2] if page else 0
    for line, offset, _ in page:
        handle.seek(offset)
        rows, _ = _batch(handle, line, 1, len(request.features))
        row = rows[0]
        support, *votes = predictions[line]
        top.append(
            dict(
                rank=request.rank_offset + len(top) + 1,
                sample_id=row.sample_id,
                **({"structure_sha256": row.structure_sha256} if row.structure_sha256 else {}),
                row_sha256=_digest(row.model_dump()),
                line=line,
                prediction=math.fsum(votes) / len(votes),
                model_predictions=votes,
                domain=_SUPPORT[support],
            )
        )
    end = request.rank_offset + len(top)
    return dict(
        **index.model_dump(exclude={"blocks_sha256", "order_sha256"}),
        rank_offset=request.rank_offset,
        next_rank_offset=end if end < index.eligible_count else None,
        top=top,
        boundary_ties=boundary_ties,
        boundary_ties_omitted=boundary_ties
        - sum(r["prediction"] == top[-1]["prediction"] for r in top),
        ranking_sha256=_digest([{k: v for k, v in row.items() if k != "line"} for row in top]),
    )


def _rank(
    db: sqlite3.Connection,
    request: StreamingRequest,
    directory: PinnedOutputDirectory,
    progress: _Progress,
) -> _Index:
    # Bipartite traversal visits a shared identity once, even when thousands of
    # rotations share a parent. Keep links from *every* conflicting row.
    db.executescript("""
        CREATE INDEX by_sample ON entries(id, sha);
        CREATE INDEX by_owner ON links(id);
        CREATE INDEX by_tag ON links(tag, id, category);
        CREATE TABLE pool AS
          SELECT id, COUNT(DISTINCT sha) AS variants, MAX(protected) AS protected,
                 MIN(line) AS line FROM entries GROUP BY id;
        -- A category constrains each group key. It is never itself a link.
        -- NULL labels are already protected, or the axis is not applicable.
        CREATE TABLE conflicts AS
          SELECT tag, 0 AS grouped FROM links WHERE tag GLOB '[ST]*'
          GROUP BY tag HAVING MIN(id) <> MAX(id)
          UNION ALL
          SELECT tag, 1 FROM links WHERE category IS NOT NULL
          GROUP BY tag HAVING MIN(category) <> MAX(category);
        CREATE TABLE excluded AS
          WITH RECURSIVE blocked(kind, key) AS (
            SELECT 0, id FROM pool WHERE variants > 1 OR protected
            UNION SELECT 1, tag FROM conflicts
            UNION SELECT 1, tag FROM blocked JOIN links ON id = key WHERE kind = 0
            UNION SELECT 0, id FROM blocked JOIN links ON tag = key WHERE kind = 1
          )
          SELECT key AS id FROM blocked WHERE kind = 0;
        CREATE UNIQUE INDEX excluded_ids ON excluded(id);
    """)
    total, variants, conflicts, known = db.execute(
        "SELECT COUNT(*), SUM(variants), SUM(variants > 1), SUM(protected) FROM pool"
    ).fetchone()
    blocked = db.execute("SELECT COUNT(*) FROM excluded").fetchone()[0]
    allowed = """ FROM pool p JOIN entries e ON e.line=p.line
                  LEFT JOIN excluded x ON x.id=p.id WHERE x.id IS NULL"""
    outside = db.execute("SELECT COUNT(*)" + allowed + " AND e.support<>0").fetchone()[0]
    eligible = total - blocked
    if request.outside == "exclude":
        allowed += " AND e.support=0"
        eligible -= outside
    # Keep all rows in the component graph, including out-of-window bridges.
    bounds: tuple[float, ...] = ()
    window_excluded = None
    if window := request.prediction_window:
        bounds = (window.minimum, window.maximum)
        allowed += " AND e.score BETWEEN ? AND ?"
        matched = db.execute("SELECT COUNT(*)" + allowed, bounds).fetchone()[0]
        window_excluded = eligible - matched
        eligible = matched
    order = "ASC" if request.direction == "minimize" else "DESC"
    cursor = db.execute(
        "SELECT e.line,e.offset,COUNT(*) OVER (PARTITION BY e.score)"
        + allowed
        + f" ORDER BY e.score {order}, e.id ASC",
        bounds,
    )
    checksum = hashlib.sha256()
    small = b""
    for start in range(0, eligible, _INDEX_ROWS):
        data = b"".join(_INDEX_ENTRY.pack(*item) for item in cursor.fetchmany(_INDEX_ROWS))
        if len(data) != min(_INDEX_ROWS, eligible - start) * _INDEX_ENTRY.size:
            raise ValueError("stream_index_count_mismatch")
        checksum.update(data)
        if request.expected_rows > _MAX_PAGE:
            _commit(directory, _index_name(request, start), data)
        else:
            small = data
    pool = hashlib.sha256()
    for (sha,) in db.execute("SELECT sha FROM entries ORDER BY id, sha"):
        pool.update(sha)
    index = _Index(
        blocks_sha256=progress.blocks_sha256,
        order_sha256=checksum.hexdigest(),
        pool_sha256=pool.hexdigest(),
        unique_ids=total,
        duplicate_rows=request.expected_rows - variants,
        conflicting_ids=conflicts,
        directly_protected_ids=known,
        ambiguous_task_or_source_keys=db.execute(
            "SELECT COUNT(*) FROM conflicts WHERE NOT grouped"
        ).fetchone()[0],
        conflicting_group_keys=db.execute(
            "SELECT COUNT(*) FROM conflicts WHERE grouped"
        ).fetchone()[0],
        excluded_component_ids=blocked,
        outside_or_unverified_ids=outside,
        prediction_window_excluded_ids=window_excluded,
        eligible_count=eligible,
    )
    index._small = small
    return index


def _build_index(
    request: StreamingRequest,
    directory: PinnedOutputDirectory,
    models: list[_Forest],
    seen: dict[str, set[str]],
    handle: _Input,
    token: str,
    progress: _Progress,
) -> _Index | None:
    model = models[0]
    with closing(sqlite3.connect("")) as db:
        db.executescript("""
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-4096;
            CREATE TABLE entries(id TEXT,sha BLOB,line INTEGER PRIMARY KEY,score REAL,
                                 support INTEGER,protected INTEGER,offset INTEGER);
            CREATE TABLE links(id TEXT,tag TEXT,category TEXT);
        """)
        # Bounded calls verify earlier binary blocks without reparsing or
        # indexing the whole prefix each time. Only a complete run can rank.
        staged = request.max_batches is not None
        if staged:
            for _ in _chunks(request, models, directory, handle, token, progress, stage=True):
                pass
            handle.seek(0)
        complete = not staged or progress.processed_rows == request.expected_rows
        if complete:
            held = set(model.held_out_categories)
            verified = _Progress() if staged else progress
            for chunk in _chunks(
                request, models, directory, handle, token, verified, read_only=staged
            ):
                _ingest(db, chunk, seen, held, model.leave_out_by)
            if verified.checkpoint_sha256 != progress.checkpoint_sha256:
                raise ValueError("stream_checkpoint_changed")
            return _rank(db, request, directory, progress)
    return None


def _family_rows(
    request: StreamingRequest, options: PageReview, handle: _Input, top: JsonDict,
) -> tuple[dict[str, _Row], dict[str, str]]:
    sources: dict[str, _Row] = {}
    families: dict[str, str] = {}
    excluded = set(options.exclude_sample_ids)
    with closing(sqlite3.connect("")) as db:
        db.executescript("""
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-4096;
            CREATE TABLE links(id TEXT,tag TEXT);
        """)
        handle.seek(0)
        first = 1
        while first <= request.expected_rows:
            rows, _ = _batch(
                handle, first, min(request.batch_size, request.expected_rows - first + 1), len(request.features)
            )
            db.executemany("INSERT INTO links VALUES (?,?)", (
                (key, tag) for row in rows for key, tag, _ in _links(row, None)
            ))
            for line, row in enumerate(rows, first):
                if row.sample_id in top and top[row.sample_id]["line"] == line:
                    sources[row.sample_id] = row
            first += len(rows)
        db.executescript("CREATE INDEX owner ON links(id,tag); CREATE INDEX edge ON links(tag,id);")
        if any(not db.execute("SELECT 1 FROM links WHERE id=?", (key,)).fetchone() for key in excluded):
            raise ValueError("follow_up_unknown_exclusion")
        visited: set[str] = set()
        for key in top:
            if key in visited:
                continue
            members = set()
            blocked = False
            for (sample,) in db.execute("""
                WITH RECURSIVE family(kind,node) AS (
                    SELECT 0, ? UNION SELECT 1, tag FROM family JOIN links ON id=node WHERE kind=0
                    UNION SELECT 0, id FROM family JOIN links ON tag=node WHERE kind=1
                ) SELECT node FROM family WHERE kind=0
            """, (key,)):
                if sample in top:
                    members.add(sample)
                blocked |= sample in excluded
            visited.update(members)
            if not blocked:
                families.update(dict.fromkeys(members, key))
    return sources, families


def nearest_window_review(
    request: StreamingRequest, candidates: JsonDict, training: JsonDict, plan: JsonDict,
) -> JsonDict:
    """Counterfactual only: same complete small pool, family graph and unit budget."""
    import numpy as np

    from chem_compute_ml.grouped_regression import _fit_baselines, training_element_states

    options = request.follow_up
    window = request.prediction_window
    if not options or not window or not training["request"].get("compare_baselines"):
        raise ValueError("window_audit_requires_retained_baseline_comparison")
    with _source(
        Path(request.source_path), request.expected_source_sha256, request.expected_rows, request.source_format
    ) as handle:
        rows, families = _family_rows(request, options, handle, candidates)
    if rows.keys() != candidates.keys() or any(
        _digest(row.model_dump()) != candidates[k]["row_sha256"] for k, row in rows.items()
    ):
        raise ValueError("window_audit_baseline_pool_mismatch")
    train = [r for r in training["request"]["rows"] if r.get("split") in ("train", None)]
    states = training_element_states(r.get("element") for r in train)
    names = [f.name for f in request.features]
    selected = [names.index(name) for name in training["selected_features"]]
    scores: dict[str, JsonDict] = {k: {} for k in families}
    if scores:
        _fit_baselines(
            np.asarray([r["values"] for r in train])[:, selected], np.asarray([r["label"] for r in train]),
            np.asarray([rows[k].values for k in scores])[:, selected], list(scores.values()),
            [r["sample_id"] for r in train],
        )
    sign = 1 if request.direction == "minimize" else -1
    ranked = sorted(
        (k for k, v in scores.items() if window.minimum <= v["nearest_prediction"] <= window.maximum),
        key=lambda k: (sign * scores[k]["nearest_prediction"], k),
    )
    status, alternative = family_review(training["artifact"]["model_driven_expansion"], options.budget, ranked, families)
    chosen = plan["review_sample_ids"]
    return dict(
        status=status, budget=options.budget, review_sample_ids=alternative,
        selected_features=training["selected_features"],
        comparison={
            k: dict(**candidates[k], **scores[k], element=rows[k].element,
                    training_element_status=states.get(rows[k].element, "unknown"),
                    model_selected=k in chosen, nearest_selected=k in alternative,
                    nearest_in_window=k in ranked, model_in_window=window.minimum <= candidates[k]["prediction"] <= window.maximum)
            for k in sorted(set(chosen + alternative))
        },
        scope="Alternative, not additional. Same family exclusions and budget. Train-only standardized "
              "1NN; inspect disagreements before spending. No new plan, independent validation or authorization.",
    )


def _review_page(
    request: StreamingRequest, options: PageReview, handle: _Input, report: JsonDict,
    previous: JsonDict | None = None,
) -> JsonDict:
    """Check both pages against one full-source family scan. Keep scores cached."""
    pages = [report] if previous is None else [previous, report]
    top = {point["sample_id"]: point for page in pages for point in page["top"]}
    rows, families = _family_rows(request, options, handle, top)
    sources = {key: row.model_dump(exclude={"values"}) for key, row in rows.items()}
    if previous is not None and request.resume_review:
        reviewed = _plan_review(previous, request.resume_review.previous, sources, families)
        chosen = reviewed["review_sample_ids"]
        remaining = options.budget - len(chosen)
        if (
            reviewed["plan_sha256"] != request.resume_review.plan_sha256 or remaining <= 0
            or reviewed["status"] not in ("review_only", "no_eligible_family")
        ):
            raise ValueError("stream_review_cursor_mismatch")
        blocked_groups = {families[key] for key in chosen}
        families = {k: group for k, group in families.items() if group not in blocked_groups}
        options = PageReview(
            expected_ranking_file_sha256=hashlib.sha256(_ranking_bytes(report)).hexdigest(),
            budget=remaining, exclude_sample_ids=[*options.exclude_sample_ids, *chosen],
        )
    return _plan_review(report, options, sources, families)


def _plan_review(
    report: JsonDict, options: PageReview, sources: JsonDict, families: dict[str, str],
) -> JsonDict:
    top = {point["sample_id"]: point for point in report["top"]}
    families = {k: families[k] for k in top if k in families}
    status, ids = family_review(report["model_driven_expansion"], options.budget, top, families)
    review = dict(
        **options.model_dump(), status=status, eligible_families=len(set(families.values())),
        selected=[dict(top[key], **sources[key]) for key in ids], review_sample_ids=ids,
        scope="Pinned page only; one unit per connected family across the full source. "
              "Independent checks required. No reservation, submission or validated ranking.",
    )
    return dict(review, plan_sha256=_digest(review))


def _ranking_name(request: StreamingRequest, result: JsonDict) -> str:
    suffix = "-lineage" if "training_label_provenance" in result else ""
    return (
        f"ranking-{_RANK_VERSION}{suffix}-{request.direction}-{request.outside}"
        f"{_window_suffix(request)}-{request.rank_offset}-{request.top_k}.json"
    )


def _previous_page(
    request: StreamingRequest, cursor: ReviewCursor, directory: PinnedOutputDirectory,
    index: _Index, handle: _Input, report: JsonDict,
) -> JsonDict:
    # Recompute on the same verified source and score index. Never accept an
    # independently edited remaining budget or an incomplete exclusion list.
    previous = request.model_copy(update={"rank_offset": request.rank_offset - request.top_k})
    if previous.rank_offset < 0:
        raise ValueError("stream_review_cursor_mismatch")
    page = {**report, **_page(previous, directory, index, handle, _Progress())}
    raw = _ranking_bytes(page)
    if (
        page["next_rank_offset"] != request.rank_offset
        or hashlib.sha256(raw).hexdigest() != cursor.previous.expected_ranking_file_sha256
        or _cached(directory, _ranking_name(previous, page), len(raw)) != raw
    ):
        raise ValueError("stream_review_cursor_mismatch")
    return page


def _screen(
    request: StreamingRequest, directory: PinnedOutputDirectory
) -> tuple[dict[str, object], _Progress]:
    if request.prediction_window and request.prediction_window.minimum > request.prediction_window.maximum:
        raise ValueError("prediction_window_minimum_exceeds_maximum")
    if request.follow_up and request.resume_review:
        raise ValueError("stream_review_cursor_conflict")
    reviewing = request.follow_up or request.resume_review
    models, seen, identities = _models(request)
    model = models[0]
    binding = dict(
        schema_version="chem.compute.ml.stream.v1",
        source_sha256=request.expected_source_sha256,
        source_rows=request.expected_rows,
        model_sha256=[ref.expected_sha256 for ref in request.models],
        dataset_sha256=model.dataset_version.sha256,
        features_sha256=_digest([f.model_dump() for f in request.features]),
    )
    if request.source_format == "sqlite":
        binding["source_format"] = "sqlite"
    token = _digest(binding)
    progress = _Progress()
    decisions = {m.model_driven_expansion for m in models}
    result: dict[str, object] = dict(
        **binding,
        binding_sha256=token,
        group_scope_sha256=model.dataset_version.group_scope_sha256,
        model_driven_expansion=(
            "stop_baseline_not_improved"
            if "stop_baseline_not_improved" in decisions
            else "unassessed"
            if "unassessed" in decisions
            else "requires_independent_evidence"
        ),
        eligibility_policy=f"group_consistency_{_RANK_VERSION}",
        target=model.target.model_dump(),
        interval_status="not_validated_for_pool",
        qualification_ceiling="screening_only",
        origin_authenticated=False,
        independent_validation=False,
        aggregation="arithmetic_mean",
        tie_break="sample_id_ascending",
        calibration=[m.calibration for m in models],
        label_context=model.label_context,
        **({"training_label_provenance": model.label_provenance} if model.label_provenance else {}),
        direction=request.direction,
        **({"prediction_window": request.prediction_window.model_dump()} if request.prediction_window else {}),
        outside=request.outside,
        top_k=request.top_k,
    )
    with (
        _source(
            Path(request.source_path), request.expected_source_sha256, request.expected_rows, request.source_format
        ) as handle,
    ):
        marker = "stream-v1.sha256"
        existing = _cached(directory, marker, 64)
        if existing is None and reviewing:
            raise ValueError("stream_review_requires_pinned_ranking")
        if existing is None:
            with os.scandir(directory.fd) as files:
                if any(not f.name.startswith(".chem-publish-") for f in files):
                    raise ValueError("stream_checkpoint_directory_not_empty")
            _commit(directory, marker, token.encode())
        elif existing != token.encode():
            raise ValueError("stream_checkpoint_binding_mismatch")
        index = _restore_index(directory, request, token)
        if reviewing and index is None and request.expected_rows > _MAX_PAGE:
            raise ValueError("stream_index_incomplete")
        build = index is None
        if index is None:
            index = _build_index(request, directory, models, seen, handle, token, progress)
        complete = index is not None
        if index is not None:
            result.update(_page(request, directory, index, handle, progress))
            if reviewing:
                snapshot = dict(result, status="ok", complete=True)
                previous = None
                if isinstance(reviewing, ReviewCursor):
                    previous = _previous_page(request, reviewing, directory, index, handle, snapshot)
                    options = reviewing.previous
                else:
                    options = reviewing
                    if hashlib.sha256(_ranking_bytes(snapshot)).hexdigest() != options.expected_ranking_file_sha256:
                        raise ValueError("stream_review_requires_pinned_ranking")
                result["follow_up"] = _review_page(request, options, handle, snapshot, previous)
        for path, identity in identities.items():
            if _fingerprint(path.lstat()) != identity[:2] + identity[3:]:
                raise ValueError("stream_model_changed")
        if _cached(directory, marker, 64) != token.encode():
            raise ValueError("stream_checkpoint_binding_mismatch")
        directory.verify()
    if build and index is not None and request.expected_rows > _MAX_PAGE:
        # Publish the commit marker last, after checking every input again.
        name = _index_name(request)
        _commit(directory, name, _index_bytes(index, token, name))
    return dict(result, status="ok" if complete else "partial", complete=complete), progress


def _lock_checkpoint(directory: PinnedOutputDirectory) -> None:
    """Serialize each checkpoint on its pinned directory, without a stale lock file."""
    if os.name != "posix":
        return
    import fcntl

    fd = directory.fd
    if fd is None:
        raise ValueError("stream_checkpoint_closed")
    deadline = time.monotonic() + 5
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            directory.verify()
            return  # Released on descriptor close, including abrupt process exit.
        except BlockingIOError as exc:
            if time.monotonic() >= deadline:
                raise ValueError("stream_checkpoint_busy") from exc
            time.sleep(0.05)


def _ranking_bytes(result: JsonDict) -> bytes:
    ranking = {k: v for k, v in result.items() if k != "follow_up"}
    return json.dumps(ranking, sort_keys=True, allow_nan=False).encode() + b"\n"


def screen_file(request: StreamingRequest) -> dict[str, object]:
    """Caller checks project scope. No persistent mutable SQL or executable model files."""
    with PinnedOutputDirectory(Path(request.checkpoint_dir)) as directory:
        _lock_checkpoint(directory)
        result, progress = _screen(request, directory)
        if result["complete"]:
            # A lost reply must never require overwriting a previous rank file.
            # Keep transient progress and machine-specific paths out of it.
            # Older receipts omitted label evidence. Reuse their scores and
            # order, but never replace a previously published ranking.
            name = _ranking_name(request, result)
            data = _ranking_bytes(result)
            existing = _cached(directory, name, len(data))
            if request.follow_up and existing is None:
                raise ValueError("stream_review_requires_pinned_ranking")
            if existing is None:
                _commit(directory, name, data)
            elif existing != data:
                raise ValueError("stream_checkpoint_collision")
            result.update(
                ranking_path=str(directory.path / name),
                ranking_file_sha256=hashlib.sha256(data).hexdigest(),
            )
        return dict(
            result,
            processed_rows=progress.processed_rows,
            reused_rows=progress.reused_rows,
            new_batches=progress.new_batches,
            checkpoint_sha256=progress.checkpoint_sha256,
            checkpoint_dir=request.checkpoint_dir,
        )
