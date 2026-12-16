"""Page ordered Cartesian geometry and force vectors from local scoring evidence."""

import hashlib
import os
import re
import tempfile
from pathlib import Path

COLUMNS = ("positions_angstrom", "forces_ev_per_angstrom", "active_forces_ev_per_angstrom")
STRIDE = 9 * 8


def write_atomic_results(rows, root):
    import numpy as np

    digest = hashlib.sha256()
    frames = []
    offset = 0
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
            frames.append(dict(candidate_id=row["candidate_id"], offset=offset, count=count))
            offset += count
        staging.flush()
        sha256 = digest.hexdigest()
        path = root / f"mlip-atoms-{sha256}.bin"
        try:
            os.link(staging.name, path)
        except FileExistsError as exc:
            if path.is_symlink() or not path.is_file():
                raise ValueError("invalid_atomic_archive_path") from exc
            with path.open("rb") as existing:
                matches = hashlib.file_digest(existing, "sha256").hexdigest() == sha256
            if not matches:
                # Publish a complete copy without exposing a partially rewritten file.
                replacement = Path(staging.name).with_suffix(".repair")
                os.link(staging.name, replacement)
                try:
                    os.replace(replacement, path)
                finally:
                    replacement.unlink(missing_ok=True)
    return dict(sha256=sha256, total=offset, frames=frames, format="cartesian_float64_le_v1")


def read_atomic_results(page):
    import numpy as np

    sha256 = page["sha256"]
    offset, limit = page.get("offset", 0), page["limit"]
    if (
        not re.fullmatch(r"[a-f0-9]{64}", sha256) or type(offset) is not int or offset < 0
        or type(limit) is not int or not 0 <= limit <= 512
    ):
        raise ValueError("invalid_atomic_detail_page")
    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not root:
        raise ValueError("CHEM_COMPUTE_EVIDENCE_ROOT_required")
    path = Path(root).expanduser().resolve() / f"mlip-atoms-{sha256}.bin"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("invalid_atomic_archive_path")
    try:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size % STRIDE or hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError("atomic_archive_digest_mismatch")
            total = size // STRIDE
            stream.seek(min(total, offset) * STRIDE)
            count = min(max(total - offset, 0), limit)
            payload = stream.read(count * STRIDE)
            if len(payload) != count * STRIDE:
                raise ValueError("atomic_archive_truncated")
    except FileNotFoundError as exc:
        raise ValueError("atomic_archive_missing") from exc
    vectors = np.frombuffer(payload, dtype="<f8").reshape(-1, 9)
    return dict(
        status="ok", sha256=sha256, total=total, offset=offset,
        next_offset=offset + count if count and offset + count < total else None,
        **{key: vectors[:, 3 * i:3 * (i + 1)].tolist() for i, key in enumerate(COLUMNS)},
    )
