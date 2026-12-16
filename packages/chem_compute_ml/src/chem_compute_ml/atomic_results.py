"""Page ordered Cartesian geometry and force vectors from local scoring evidence."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

COLUMNS = ("positions_angstrom", "forces_ev_per_angstrom", "active_forces_ev_per_angstrom")
STRIDE = 9 * 8
BLOCK_ATOMS = 4096
MAX_INDEX_BYTES = 512_000


def _publish(staging, path, sha256):
    staging.flush()
    try:
        os.link(staging.name, path)
    except FileExistsError as exc:
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid_atomic_archive_path") from exc
        with path.open("rb") as existing:
            matches = hashlib.file_digest(existing, "sha256").hexdigest() == sha256
        if not matches:
            replacement = Path(staging.name).with_suffix(".repair")
            os.link(staging.name, replacement)
            try:
                os.replace(replacement, path)
            finally:
                replacement.unlink(missing_ok=True)


def write_atomic_results(rows, root, *, scope=None):
    import numpy as np

    digest = hashlib.sha256()
    frames = []
    offset = 0
    block_bytes = BLOCK_ATOMS * STRIDE
    blocks = []
    block_digest = hashlib.sha256()
    block_remaining = block_bytes
    with tempfile.NamedTemporaryFile(dir=root, prefix="mlip-atoms-", suffix=".bin") as staging:
        for row in rows:
            arrays = [row["geometry"][COLUMNS[0]], row[COLUMNS[1]], row[COLUMNS[2]]]
            records = np.column_stack(arrays).astype("<f8", copy=False)
            count = len(row["geometry"]["species"])
            if records.shape != (count, 9) or not np.isfinite(records).all():
                raise ValueError("invalid_atomic_results")
            payload = records.tobytes()
            staging.write(payload)
            digest.update(payload)
            remaining = memoryview(payload)
            while remaining:
                size = min(len(remaining), block_remaining)
                block_digest.update(remaining[:size])
                remaining = remaining[size:]
                block_remaining -= size
                if block_remaining == 0:
                    blocks.append(block_digest.hexdigest())
                    block_digest = hashlib.sha256()
                    block_remaining = block_bytes
            frames.append(dict(candidate_id=row["candidate_id"], offset=offset, count=count,
                               vectors_sha256=hashlib.sha256(payload).hexdigest()))
            offset += count
        if block_remaining != block_bytes:
            blocks.append(block_digest.hexdigest())
        sha256 = digest.hexdigest()
        path = root / f"mlip-atoms-{sha256}.bin"
        _publish(staging, path, sha256)
    index = json.dumps(dict(
        archive_sha256=sha256, total=offset, block_atoms=BLOCK_ATOMS, blocks=blocks,
        frames=frames, scope=scope,
    )).encode()
    if len(index) > MAX_INDEX_BYTES:
        raise ValueError("atomic_archive_index_too_large")
    index_sha256 = hashlib.sha256(index).hexdigest()
    with tempfile.NamedTemporaryFile(dir=root, prefix="mlip-atoms-index-", suffix=".json") as staging:
        staging.write(index)
        _publish(staging, root / f"mlip-atoms-index-{index_sha256}.json", index_sha256)
    return dict(sha256=sha256, index_sha256=index_sha256, total=offset,
                frames=frames, format="cartesian_float64_le_v1")


def _read_index(root, sha256, index_sha256):
    if not isinstance(index_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", index_sha256):
        raise ValueError("invalid_atomic_archive_index")
    path = root / f"mlip-atoms-index-{index_sha256}.json"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("invalid_atomic_archive_path")
    try:
        with path.open("rb") as stream:
            payload = stream.read(MAX_INDEX_BYTES + 1)
    except FileNotFoundError as exc:
        raise ValueError("atomic_archive_index_missing") from exc
    if len(payload) > MAX_INDEX_BYTES or hashlib.sha256(payload).hexdigest() != index_sha256:
        raise ValueError("atomic_archive_index_digest_mismatch")
    index = json.loads(payload)
    if index["archive_sha256"] != sha256 or index["block_atoms"] != BLOCK_ATOMS:
        raise ValueError("atomic_archive_index_binding_mismatch")
    return index


def _indexed_page(stream, index, offset, count):
    if count == 0:
        return b""
    first, last = offset // BLOCK_ATOMS, (offset + count - 1) // BLOCK_ATOMS
    blocks = []
    stream.seek(first * BLOCK_ATOMS * STRIDE)
    for block_id in range(first, last + 1):
        block = stream.read(BLOCK_ATOMS * STRIDE)
        if hashlib.sha256(block).hexdigest() != index["blocks"][block_id]:
            raise ValueError("atomic_archive_block_digest_mismatch")
        blocks.append(block)
    start = offset % BLOCK_ATOMS * STRIDE
    return b"".join(blocks)[start:start + count * STRIDE]


def _evidence_root():
    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not root:
        raise ValueError("CHEM_COMPUTE_EVIDENCE_ROOT_required")
    return Path(root).expanduser().resolve()


def compare_atomic_indices(page):
    """Page frame changes in two pinned archive indices for the same ordered window."""
    root = _evidence_root()
    previous_ref, current_ref = page["previous"], page["current"]
    indices = []
    scopes = []
    for ref in (previous_ref, current_ref):
        index = _read_index(root, ref["sha256"], ref["index_sha256"])
        frames = index["frames"]
        rows = {item["candidate_id"]: item for item in frames}
        if len(rows) != len(frames):
            raise ValueError("atomic_archive_candidate_missing_or_ambiguous")
        indices.append(rows)
        scopes.append(index.get("scope"))
    before, after = indices
    if scopes[0] != scopes[1]:
        raise ValueError("atomic_delta_score_scope_mismatch")
    if before.keys() != after.keys():
        raise ValueError("atomic_delta_candidate_set_mismatch")
    changed = [
        {"candidate_id": candidate, "previous": before[candidate], "current": row}
        for candidate, row in after.items()
        if row["vectors_sha256"] != before[candidate]["vectors_sha256"]
    ]
    offset, limit = page.get("offset", 0), page["limit"]
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= 128:
        raise ValueError("invalid_atomic_delta_page")
    return dict(
        status="ok", scope="ordered_cartesian_vectors", score_scope=scopes[0], candidates=len(after),
        changed_count=len(changed), offset=offset, changes=changed[offset:offset + limit],
        next_offset=offset + limit if limit and offset + limit < len(changed) else None,
    )


def read_atomic_results(page):
    import numpy as np

    sha256 = page["sha256"]
    offset, limit = page.get("offset", 0), page["limit"]
    if (
        not re.fullmatch(r"[a-f0-9]{64}", sha256) or type(offset) is not int or offset < 0
        or type(limit) is not int or not 0 <= limit <= 512
    ):
        raise ValueError("invalid_atomic_detail_page")
    root = _evidence_root()
    index = _read_index(root, sha256, page["index_sha256"]) if "index_sha256" in page else None
    candidate = page.get("candidate_id")
    frame = None
    if candidate is not None:
        if index is None:
            raise ValueError("atomic_candidate_page_requires_index")
        found = [row for row in index.get("frames", ()) if row["candidate_id"] == candidate]
        if len(found) != 1:
            raise ValueError("atomic_archive_candidate_missing_or_ambiguous")
        frame = found[0]
    path = root / f"mlip-atoms-{sha256}.bin"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("invalid_atomic_archive_path")
    try:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size % STRIDE or (
                size != index["total"] * STRIDE if index is not None
                else hashlib.file_digest(stream, "sha256").hexdigest() != sha256
            ):
                raise ValueError("atomic_archive_digest_mismatch")
            total = size // STRIDE
            first = frame["offset"] if frame is not None else 0
            if frame is not None:
                total = frame["count"]
            count = min(max(total - offset, 0), limit)
            if index is None:
                stream.seek(min(total, offset) * STRIDE)
                payload = stream.read(count * STRIDE)
            else:
                payload = _indexed_page(stream, index, first + offset, count)
            if len(payload) != count * STRIDE:
                raise ValueError("atomic_archive_truncated")
    except FileNotFoundError as exc:
        raise ValueError("atomic_archive_missing") from exc
    vectors = np.frombuffer(payload, dtype="<f8").reshape(-1, 9)
    return dict(
        status="ok", sha256=sha256, total=total, offset=offset,
        **({"candidate_id": candidate, "archive_offset": first + min(total, offset)} if frame is not None else {}),
        integrity_scope="requested_blocks" if index is not None else "full_archive",
        next_offset=offset + count if count and offset + count < total else None,
        **{key: vectors[:, 3 * i:3 * (i + 1)].tolist() for i, key in enumerate(COLUMNS)},
    )
