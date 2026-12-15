"""Bounded raw XTC/TRR blocks with validated temporal joins."""

from pathlib import Path

import numpy as np


def _read(stream, count, atoms):
    xyz, t, s, box = stream.read(n_frames=count)[:4]
    if len(t) != count or xyz.shape[1] != atoms or box is None or not np.isfinite(t).all():
        raise ValueError("incomplete frames, invalid periodic cell or atom count mismatch")
    return xyz, t.astype(float), s.astype(np.int64), box


def _overlap(md, prior, current, t, atoms, chunk, step_interval):
    # Re-read just the overlapping suffix. Avoid keeping all previous coordinates.
    matched = 0
    for path, offset, count, first, last in prior:
        if t > last:
            continue
        with md.open(path, "r") as previous:
            lo, hi = offset, offset + count
            if t > first:
                while lo < hi:
                    mid = (lo + hi) // 2
                    previous.seek(mid)
                    if _read(previous, 1, atoms)[1][0] < t:
                        lo = mid + 1
                    else:
                        hi = mid
            previous.seek(lo)
            for i in range(lo, offset + count, chunk):
                size = min(chunk, offset + count - i)
                if matched + size > len(current):
                    raise ValueError("conflicting overlap or truncated restart")
                a = _read(previous, size, atoms)
                b = _read(current, size, atoms)
                if any(
                    not np.array_equal(a[k], b[k])
                    for k in ((0, 1, 2, 3) if step_interval else (0, 1, 3))
                ):
                    raise ValueError("conflicting overlap")
                matched += size
    return matched


def blocks(paths, atoms, chunk_frames, step_interval, expected_last_step, history):
    import mdtraj as md

    if not 1 <= chunk_frames <= 65536 or (step_interval is not None and step_interval < 1):
        raise ValueError("invalid chunk size or step interval")
    chunk = min(chunk_frames, max(1, 500000 // atoms))
    previous = last_step = dt = None
    for path in map(str, paths):
        if Path(path).suffix.lower() not in {".xtc", ".trr"}:
            raise ValueError("supply ordered XTC/TRR files")
        with md.open(path, "r") as f:
            count = len(f)
            if not count:
                raise ValueError("empty segment")
            first = _read(f, 1, atoms)[1][0]
            f.seek(0)
            overlap = 0
            if previous is not None and first <= previous:
                overlap = _overlap(md, history, f, first, atoms, chunk, step_interval)
            if overlap >= count:
                raise ValueError("segment contributes no new frames")
            for i in range(overlap, count, chunk):
                xyz, t, s, box = _read(f, min(chunk, count - i), atoms)
                if i == overlap:
                    first = t[0]
                times = t if previous is None else np.r_[previous, t]
                steps = s if last_step is None else np.r_[last_step, s]
                delta = np.diff(times)
                if len(delta):
                    if dt is None:
                        dt = delta[0]
                    tol = max(1e-7, 2 * float(np.spacing(np.float32(abs(times).max()))))
                    if np.any(delta <= 0) or not np.allclose(delta, dt, atol=tol, rtol=1e-5):
                        raise ValueError("time reset or missing saved frame")
                    if step_interval and np.any(np.diff(steps) != step_interval):
                        raise ValueError("missing or inconsistent integrator step")
                previous, last_step = t[-1], s[-1]
                yield xyz, t, s, box
            history.append((path, overlap, count - overlap, float(first), float(previous)))
    if expected_last_step is not None and last_step != expected_last_step:
        raise ValueError("trajectory final step differs from requested step")
