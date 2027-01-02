"""Bounded raw XTC/TRR blocks with validated temporal joins."""

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from chem_compute_md.layer_pairs import layer_populations
from chem_compute_md.online import (
    IncompleteMSDBlockError,
    TrajectoryContinuityError,
    endpoint_mismatch,
    grid_start,
    step_time,
)
from chem_compute_md.trajectory_state import ANALYSIS_REFS, json_state_numbers

CHECKPOINT_BYTES = 2 * 1024**2
JOIN_TAIL_FRAMES = 8


def xdr_discard_time(discard_ps):
    """Match MDTraj's single-precision XTC/TRR times before promotion for analysis."""
    if not np.isfinite(discard_ps):
        raise ValueError("require a finite trajectory discard time")
    if abs(discard_ps) > float(np.finfo(np.float32).max):
        return discard_ps
    return float(np.float32(discard_ps)) or discard_ps


def xdr_discard_step(discard_ps: float, clock: Mapping[str, float] | None) -> int | None:
    """Return the first allowed step, including a round-tripped decimal endpoint."""
    from chem_compute_md.online import validate_step_clock

    if clock is None:
        return None
    validate_step_clock(clock)
    origin = Fraction(str(clock["origin_ps"]))
    dt = Fraction(str(clock["dt_ps"]))
    return grid_start(discard_ps, origin, dt)


@contextmanager
def _open_xdr(md: Any, path: str | Path) -> Iterator[Any]:
    """Keep real source identities when MDTraj rejects non-ASCII project paths."""
    try:
        reader = md.open(str(path), "r")
    except UnicodeEncodeError:
        source = Path(path)
        suffix = source.suffix.lower()
        if str(path).isascii() or suffix not in {".xtc", ".trr"}:
            raise
        # A read-only descriptor pins this file, not a directory. No staging
        # copy or filesystem symlink; the alias expires with the handle.
        loader = md.formats.XTCTrajectoryFile if suffix == ".xtc" else md.formats.TRRTrajectoryFile
        with source.open("rb") as handle:
            alias = Path("/dev/fd") / str(handle.fileno())
            if not alias.exists() or not alias.samefile(source):
                raise ValueError(
                    "MDTraj requires a verified ASCII path for this XDR file"
                ) from None
            with loader(str(alias), "r") as reader:
                yield reader
    else:
        with reader:
            yield reader


def _read(stream, count, atoms, read_stats=None):
    try:
        xyz, t, s, box = stream.read(n_frames=count)[:4]
    except IndexError as exc:
        raise ValueError("incomplete XDR coordinate record") from exc
    if read_stats is not None:
        read_stats["decoded_frames"] += len(t)
    if len(t) != count or xyz.shape[1] != atoms or box is None or not np.isfinite(t).all():
        raise ValueError("incomplete frames, invalid periodic cell or atom count mismatch")
    if not np.isfinite(xyz).all() or not np.isfinite(box).all():
        raise ValueError("nonfinite XDR coordinates or periodic cell")
    return xyz, t.astype(float), s.astype(np.int64), box


def _overlap_error(reason: str) -> TrajectoryContinuityError:
    return TrajectoryContinuityError(
        reason, "md_trajectory_overlap_conflict",
        "Check for a truncated file or a reset clock. Only join verified continuations "
        "with matching steps, times, coordinates and cells throughout the overlap. "
        "For separate runs use each original clock and compare saved_profiles at common "
        "physical lags; do not splice or assume independence.",
    )


def _overlap(md, prior, current, t, atoms, chunk, read=_read):
    # Re-read just the overlapping suffix. Avoid keeping all previous coordinates.
    matched = 0
    for path, offset, count, first, last in prior:
        if t > last:
            continue
        with _open_xdr(md, path) as previous:
            lo, hi = offset, offset + count
            if t > first:
                while lo < hi:
                    mid = (lo + hi) // 2
                    previous.seek(mid)
                    if read(previous, 1, atoms)[1][0] < t:
                        lo = mid + 1
                    else:
                        hi = mid
            previous.seek(lo)
            for i in range(lo, offset + count, chunk):
                size = min(chunk, offset + count - i)
                a = read(previous, size, atoms)
                try:
                    b = read(current, size, atoms)
                except (ValueError, OSError, EOFError, RuntimeError) as exc:
                    raise _overlap_error("conflicting overlap or truncated restart") from exc
                # Equal time and geometry do not license changing a recorded
                # step, even when the save interval was not declared.
                if any(not np.array_equal(x, y) for x, y in zip(a, b, strict=True)):
                    # Resolve the offending record only on failure.
                    j = next(
                        j for j in range(size)
                        if any(not np.array_equal(x[j], y[j]) for x, y in zip(a, b, strict=True))
                    )
                    raise _overlap_error(
                        f"conflicting overlap: prior step {a[2][j]} at {a[1][j]:.9g} ps, "
                        f"restart step {b[2][j]} at {b[1][j]:.9g} ps; check coordinates and cell"
                    )
                matched += size
    return matched


def update_xdr_digest(digest, array):
    """Use the same signed-zero convention as exact restart comparisons."""
    canonical = np.ascontiguousarray(array, dtype="<f4")
    negative_zero = canonical.view("<u4") == 0x80000000
    if negative_zero.any():
        canonical = canonical.copy()
        canonical[negative_zero] = 0
    digest.update(canonical)


def _frame_digest(xyz, box):
    digest = hashlib.sha256()
    for array in (xyz, box):
        if not np.isfinite(array).all():
            return None
        update_xdr_digest(digest, array)
    return digest.hexdigest()


def _overlap_from_tail(path, start, trail, atoms, read_stats):
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    from chem_compute_md.online import xdr_record_end

    source = Path(path)
    suffix = source.suffix.lower()
    reader = {".xtc": XTCFile, ".trr": TRRFile}.get(suffix)
    if reader is None:
        raise ValueError("require XTC/TRR")
    pending = [row for row in trail if row[0] >= start]
    limit = source.stat().st_size
    with source.open("rb") as headers, reader(path) as stream:
        if stream.n_atoms != atoms:
            raise ValueError("atom count mismatch in restart overlap")
        for expected_time, expected_step, expected_digest in pending:
            pos = stream._bytes_tell()
            end = xdr_record_end(headers, pos, suffix, limit - pos, atoms)
            if end is None:
                raise ValueError("truncated restart overlap")
            try:
                frame = stream.read()
            except (EOFError, OSError, StopIteration) as exc:
                raise ValueError("conflicting overlap or truncated restart") from exc
            if read_stats is not None:
                read_stats["decoded_frames"] += 1
            if (
                stream._bytes_tell() != end
                or frame.time != expected_time
                or frame.step != expected_step
                or not getattr(frame, "hasx", True)
                or expected_digest is None
                or _frame_digest(frame.x, frame.box) != expected_digest
            ):
                raise ValueError(
                    f"conflicting overlap: prior step {expected_step} at {expected_time:.9g} ps, "
                    f"restart step {frame.step} at {frame.time:.9g} ps; check coordinates and cell"
                )
        return len(pending), stream._bytes_tell()


def _check_tail(path, offset, read_stats=None):
    """An XDR index can silently stop at a damaged frame before EOF."""
    try:
        from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile
    except ImportError:
        return
    source = Path(path)
    cls = XTCFile if source.suffix.lower() == ".xtc" else TRRFile
    with cls(path) as stream:
        stream._bytes_seek(int(offset))
        try:
            stream.read()
        except (OSError, EOFError, StopIteration) as exc:
            raise ValueError(f"incomplete final frame in {source.name}") from exc
        if read_stats is not None:
            read_stats["decoded_frames"] += 1
        if stream._bytes_tell() != source.stat().st_size:
            raise ValueError(f"unread bytes after last indexed frame in {source.name}")


def blocks(
    paths,
    atoms,
    chunk_frames,
    step_interval,
    expected_last_step,
    history,
    prior=None,
    max_interval_ps=None,
    read_stats=None,
    step_clock=None,
    cadence=None,
):
    import mdtraj as md

    from chem_compute_md.online import check_trr_records, validate_step_clock, validate_time_batch

    validate_step_clock(step_clock)
    if cadence is None:
        cadence = {}
    if not 1 <= chunk_frames <= 65536 or (step_interval is not None and step_interval < 1):
        raise ValueError("invalid chunk size or step interval")
    chunk = min(chunk_frames, max(1, 500000 // atoms))
    read = partial(_read, read_stats=read_stats)
    previous = last_step = None
    if prior:
        previous = history[-1][-1]
        last_step = prior["last_step"]
    for path in map(str, paths):
        if Path(path).suffix.lower() not in {".xtc", ".trr"}:
            raise ValueError("supply ordered XTC/TRR files")
        records = check_trr_records(path, atoms) if Path(path).suffix.lower() == ".trr" else None
        with _open_xdr(md, path) as f:
            try:
                count = len(f)
            except IndexError as exc:
                raise ValueError("invalid XDR frame index") from exc
            if records is not None and count != records:
                raise ValueError("TRR coordinate record count differs from index")
            if not count:
                raise ValueError("empty segment")
            _check_tail(path, f.offsets[-1], read_stats)
            first = read(f, 1, atoms)[1][0]
            f.seek(0)
            overlap = 0
            if previous is not None and first <= previous:
                overlap = _overlap(md, history, f, first, atoms, chunk, read)
                if read_stats is not None:
                    read_stats["overlap_reread_frames"] += overlap
            if overlap >= count:
                raise ValueError("segment contributes no new frames")
            for i in range(overlap, count, chunk):
                xyz, t, s, box = read(f, min(chunk, count - i), atoms)
                validate_time_batch(
                    t, s, previous, last_step, max_interval_ps, step_interval, step_clock, cadence
                )
                if i == overlap:
                    first = t[0]
                previous, last_step = t[-1], s[-1]
                yield xyz, t, s, box
            history.append((path, overlap, count - overlap, float(first), float(previous)))
            if read_stats is not None:
                yield None
    if expected_last_step is not None and last_step != expected_last_step:
        raise endpoint_mismatch(
            "trajectory final step differs from requested step", last_step, expected_last_step
        )


def _rolling(
    paths,
    atoms,
    chunk,
    interval,
    target,
    state,
    cursor,
    history,
    terminal_unchanged,
    max_interval_ps=None,
    read_stats=None,
    prefix_digest=None,
    join_tail=None,
    step_clock=None,
    cadence=None,
):
    import mdtraj as md

    from chem_compute_md.online import check_trr_records, growing_blocks

    prior = state
    trail = join_tail if join_tail is not None else []
    read = partial(_read, read_stats=read_stats)
    previous = state.get("cursor", {}).get("time")
    last = state.get("last_step")
    begin = max(0, len(history) - 1)
    if terminal_unchanged:
        begin = len(history)
        cursor.update(state["cursor"])
        if begin < len(paths) and cursor["pending_bytes"]:
            raise ValueError("incomplete nonterminal frame")
    for i in range(begin, len(paths)):
        path = str(paths[i])
        offset = count = 0
        overlap_end = 0
        first = None
        if i < len(history):
            _, offset, count, first, _ = history.pop()
            skip = 0
        else:
            skip = 0
            if history:
                trr = Path(path).suffix.lower() == ".trr"
                if trr:
                    check_trr_records(path, atoms, first_only=True)
                with _open_xdr(md, path) as stream:
                    start = read(stream, 1, atoms)[1][0]
                if start <= previous:
                    # A forward read can validate overlap before a torn tail
                    # even when the XDR index cannot enumerate that file.
                    if trail and start >= trail[0][0] and trail[-1][0] == previous:
                        skip, overlap_end = _overlap_from_tail(
                            path, start, trail, atoms, read_stats
                        )
                        if read_stats is not None:
                            read_stats["overlap_fingerprint_frames"] += skip
                    else:
                        if trr:
                            check_trr_records(path, atoms, allow_partial=True)
                        with _open_xdr(md, path) as stream:
                            skip = _overlap(
                                md,
                                history,
                                stream,
                                start,
                                atoms,
                                chunk,
                                read,
                            )
                        if read_stats is not None:
                            read_stats["overlap_reread_frames"] += skip
                    offset = skip
            prior = {"last_step": last}
            prefix_digest = None
        cursor.clear()
        for batch in growing_blocks(
            path,
            atoms,
            chunk,
            interval,
            None,
            prior,
            cursor,
            skip if not overlap_end else 0,
            max_interval_ps,
            read_stats,
            frame_offset=offset + count,
            prefix_digest=prefix_digest,
            start_at=overlap_end,
            step_clock=step_clock,
            previous_time=previous,
            cadence=cadence,
        ):
            times = batch[1]
            if first is None:
                first = float(times[0])
            last = int(batch[2][-1])
            previous = float(times[-1])
            count += len(times)
            trail.extend(
                [float(time), int(step), _frame_digest(xyz, box)]
                for xyz, time, step, box in zip(
                    *(values[-JOIN_TAIL_FRAMES:] for values in batch), strict=True
                )
            )
            del trail[:-JOIN_TAIL_FRAMES]
            yield batch
        if not count or (cursor["pending_bytes"] and i < len(paths) - 1):
            raise ValueError("empty segment or incomplete nonterminal frame")
        history.append((path, offset, count, first, previous))
        if read_stats is not None:
            yield None
    if target is not None and (last != target or cursor["pending_bytes"]):
        raise ValueError("incomplete production or pending tail")


def _identity(path: str | Path) -> list[str | int]:
    p = Path(path).resolve()
    stat = p.stat()
    return [
        str(p),
        stat.st_size,
        str(stat.st_mtime_ns),
        str(stat.st_ctime_ns),
        str(stat.st_dev),
        str(stat.st_ino),
    ]


def _integrate_density(bins, area, widths, split, times, elapsed):
    """Integrate left-held densities, including the interval crossing the reader boundary."""
    integral = np.asarray(elapsed["integral"])
    if elapsed["last_time"] is not None:
        integral += (times[0] - elapsed["last_time"]) * np.asarray(elapsed["last_density"])
    dt = np.diff(times, append=times[-1])
    terminal = []
    for group, selected_bins in enumerate((bins[:, :split], bins[:, split:])):
        rows, cols = np.where((selected_bins >= 0) & (selected_bins < len(widths)))
        integral[group] += (
            np.bincount(
                selected_bins[rows, cols], weights=dt[rows] / area[rows], minlength=len(widths)
            )
            / widths
        )
        last = selected_bins[-1]
        terminal.append(
            (
                np.bincount(last[(last >= 0) & (last < len(widths))], minlength=len(widths))
                / (area[-1] * widths)
            ).tolist()
        )
    elapsed.update(integral=integral.tolist(), last_density=terminal, last_time=float(times[-1]))
    if elapsed["first_time"] is None:
        elapsed["first_time"] = float(times[0])


def _integrate_joint(bins, area, widths, split, times, state, residence=None):
    """Integrate simultaneous C/N moments with one carried observation at each join."""
    layers = len(widths)
    carbon, nitrogen = (layer_populations(group, layers) for group in (bins[:, :split], bins[:, split:]))
    product = carbon * nitrogen / (area[:, None] * widths) ** 2
    occupied = (carbon > 0) & (nitrogen > 0)
    if residence is not None:
        from chem_compute_md.stream_residence import observe_joint_residence

        observe_joint_residence(residence, occupied, times)
    values = np.stack((product, occupied), axis=1)
    integral = np.einsum("f,fdb->db", np.diff(times), values[:-1])
    if state:
        integral += np.asarray(state["integral"])
        integral += (times[0] - state["last_time"]) * np.asarray(state["last"])
    state.update(integral=integral.tolist(), last_time=float(times[-1]), last=values[-1].tolist())


def _segment_page(page, state, summarize):
    """Read frame-weighted moments from adjacent cumulative segment checkpoints."""
    start = page["offset"]
    stop = min(start + page["limit"], len(state["files"]))
    rows = []
    checkpoints = state["checkpoints"]

    def boundary(index):
        if index == len(state["files"]):
            return state
        if index == 0:
            return {"selected": 0}
        encoded = checkpoints.get(str(index))
        return json.loads(encoded) if encoded is not None else None

    before = boundary(start) if start < stop else None
    for index in range(start, stop):
        after = boundary(index + 1)
        row = dict(index=index, path=state["files"][index][0], status="checkpoint_unavailable")
        if before is not None and after is not None:
            count = after["selected"] - before["selected"]
            row.update(status="no_selected_frames", frames=count)
            if count:
                row.update(status="ok", **summarize(before, after, count))
        rows.append(row)
        before = after
    return dict(
        total_segments=len(state["files"]),
        next_offset=stop if stop < len(state["files"]) else None,
        weighting="equal selected frames, excluding repeated restart frames",
        segments=rows,
    )


def _read_indices(path, indices, atoms, open_cursor, counters, left_time=None, clock=None):
    if open_cursor:
        # Byte anchors are located only while decoding complete records.
        from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

        reader = XTCFile if Path(path).suffix.lower() == ".xtc" else TRRFile
        anchors = dict(open_cursor.get("frame_anchors", []))
        keys = sorted(anchors)
        with reader(path) as stream:
            current = -1
            try:
                if left_time is not None:

                    def time_at(anchor):
                        stream._bytes_seek(anchors[anchor])
                        frame = stream.read()
                        counters["indexed_anchor_seeks"] += 1
                        counters["time_search_reads"] += 1
                        counters["indexed_frames_decoded"] += 1
                        if stream._bytes_tell() > open_cursor["bytes"] or not np.isfinite(
                            frame.time
                        ):
                            raise ValueError("time anchor lies outside the validated XDR prefix")
                        if clock is not None:
                            return step_time(frame.step, clock)
                        return frame.time

                    previous = bisect_right(keys, left_time, key=time_at) - 1
                    if previous >= 0:
                        indices = range(max(indices.start, keys[previous]), indices.stop)
                    elif keys:
                        stream._bytes_seek(0)
                for index in indices:
                    anchor_pos = bisect_right(keys, index) - 1
                    if anchor_pos >= 0 and keys[anchor_pos] > current:
                        anchor = keys[anchor_pos]
                        stream._bytes_seek(anchors[anchor])
                        current = anchor - 1
                        counters["indexed_anchor_seeks"] += 1
                    while current < index:
                        frame = stream.read()
                        current += 1
                        counters["indexed_frames_decoded"] += 1
                    if stream._bytes_tell() > open_cursor["bytes"] or not getattr(
                        frame, "hasx", True
                    ):
                        raise ValueError("indexed frame lies beyond the validated XDR prefix")
                    yield frame.x, frame.time, frame.step, frame.box
            except (EOFError, OSError, StopIteration) as exc:
                raise ValueError(
                    "indexed frame is no longer readable in the growing segment"
                ) from exc
        return

    import mdtraj as md

    with _open_xdr(md, path) as stream:
        current = 0
        for index in indices:
            if index != current:
                stream.seek(index)
            xyz, time, step, box = _read(stream, 1, atoms)
            counters["indexed_frames_decoded"] += 1
            current = index + 1
            yield xyz[0], time[0], step[0], box[0]


def _read_span(path, start, stop, atoms, open_cursor, counters, left_time=None, clock=None):
    """Stream consecutive records in native batches where file length is validated."""
    from itertools import batched

    size = min(128, max(1, 100000 // atoms))
    if open_cursor:
        source = _read_indices(
            path, range(start, stop), atoms, open_cursor, counters, left_time, clock
        )
        try:
            for batch in batched(source, size):
                yield tuple(map(np.asarray, zip(*batch, strict=True)))
        finally:
            source.close()
        return

    import mdtraj as md

    with _open_xdr(md, path) as stream:
        if left_time is not None:

            def time_at(index):
                stream.seek(index)
                _, time, steps, _ = _read(stream, 1, atoms)
                counters["time_search_reads"] += 1
                counters["indexed_frames_decoded"] += 1
                if clock is not None:
                    return step_time(steps[0], clock)
                return time[0]

            start += max(0, bisect_right(range(start, stop), left_time, key=time_at) - 1)
        if start or left_time is not None:
            stream.seek(start)
        for offset in range(start, stop, size):
            batch = _read(stream, min(size, stop - offset), atoms)
            counters["native_batch_reads"] += 1
            counters["indexed_frames_decoded"] += len(batch[1])
            yield batch


def _source_frame(history, ends, joined):
    """Map a joined frame back through any skipped restart overlaps."""
    segment = int(np.searchsorted(ends, joined, side="right"))
    local = joined - (int(ends[segment - 1]) if segment else 0) + history[segment][1]
    return segment, local


def _indexed_frames(
    history, frames, topology, atoms, selected, discard_count, stride, cursor, seed, step_clock
):
    """Use the validated frame map to reopen only the requested segments."""
    from itertools import groupby
    from operator import itemgetter

    if len(frames) * atoms > 50000 or any(not 0 <= i < selected for i in frames):
        raise ValueError("invalid frame index or extract exceeds 50000 atom positions")
    ends = np.cumsum([row[2] for row in history])
    reads = {}
    result = [None] * len(frames)
    atom_indices = list(range(atoms))
    counters = {"indexed_frames_decoded": 0, "indexed_anchor_seeks": 0}
    for position, frame in enumerate(frames):
        joined = discard_count + frame * stride
        segment, local = _source_frame(history, ends, joined)
        reads.setdefault(segment, []).append((position, frame, joined, local))
    for segment, requests in reads.items():
        path = history[segment][0]
        ordered = sorted(requests, key=lambda row: row[-1])
        grouped = {local: list(rows) for local, rows in groupby(ordered, key=itemgetter(3))}
        source = _read_indices(
            path,
            grouped,
            atoms,
            cursor if segment == len(history) - 1 else None,
            counters,
        )
        for local, (xyz, time, step, box) in zip(grouped, source, strict=True):
            if (
                not np.isfinite(time)
                or xyz.shape != (atoms, 3)
                or not np.isfinite(xyz).all()
                or not np.isfinite(box).all()
                or np.linalg.det(box) <= 0
            ):
                raise ValueError("invalid coordinate or cell in indexed frame")
            record = dict(
                seed=seed,
                source_segment=segment,
                source_frame=local,
                source_path=path,
                topology=str(topology),
                time_ps=(step_time(step, step_clock) if step_clock else float(time)),
                step=int(step),
                xyz_nm=xyz.tolist(),
                cell_nm=box.tolist(),
                atom_indices=atom_indices,
                nm_to_angstrom=10,
                coordinate_mode="as_saved",
            )
            for position, frame, joined, _ in grouped[local]:
                result[position] = record | dict(frame=frame, joined_frame=joined)
    return result, counters


def _elapsed_query(windows, summary, history, atoms, options, project, charges, vectors):
    """Subtract cumulative integrals, replaying only from the nearest saved boundaries."""
    from chem_compute_md.charge_profile import (
        charge_moments,
        describe_charge,
        electrode_mask,
        integrate_charge,
    )
    from chem_compute_md.online import (
        analysis_times,
        elapsed_rdf_report,
        integrate_rdf,
        pair_counts,
    )

    full = summary["elapsed"]
    for left, right in windows:
        if not full["first_time"] <= left < right <= full["last_time"]:
            raise ValueError(
                f"elapsed window [{left}, {right}] must be within the observed time span"
            )
    edges = np.asarray(options["edges_nm"])
    electrode = electrode_mask(options["charge_profile"], atoms) if charges is not None else None
    widths = np.diff(edges) * 0.602214076
    joint = options.get("joint_blocks", False)
    rdf = options.get("elapsed_rdf", False)
    contact_cutoff = options.get("joint_contact_nm")
    if contact_cutoff is not None:
        from chem_compute_md.contact_exposure import (
            contact_moments,
            describe_contact,
            integrate_contact,
        )
    surface, carbon, nitrogen = (options[key] for key in ("surface", "carbon", "nitrogen"))
    counters = dict(
        indexed_frames_decoded=0, indexed_anchor_seeks=0, native_batch_reads=0, time_search_reads=0
    )
    boundary_indices = sorted(map(int, summary["checkpoints"]))
    clock = options.get("step_clock")
    boundary_times = [history[i - 1][-1] for i in boundary_indices]
    replayed = set()

    def prefix(start, stops, integrals, left_time=None):
        carried = (
            json.loads(summary["checkpoints"][str(start)]) if start and left_time is None else {}
        )
        density = carried.get(
            "elapsed",
            dict(integral=np.zeros((2, len(widths))).tolist(), first_time=None, last_time=None),
        )
        joint_state = carried.get("joint", {})
        charge_state = carried.get("charge", {})
        contact_state = carried.get("contact", {})
        radial = carried.get("observables", {}).get("rdf_elapsed", {})
        current = iter(stops)
        stop = next(current)

        def capture(time):
            dt = time - density["last_time"]
            return {
                key: np.asarray(row["integral"]) + dt * np.asarray(row[last])
                for key, row, last in (
                    ("elapsed", density, "last_density"),
                    ("joint", joint_state, "last"),
                    ("charge", charge_state, "last"),
                    ("rdf", radial, "last"),
                    ("contact", contact_state, "last"),
                )
                if row
            }

        discard_count = summary["total"] - summary["raw"]
        offset = sum(row[2] for row in history[:start])
        for i in range(start, len(history)):
            path, skip, count, first, _ = history[i]
            if offset + count <= discard_count:
                offset += count
                continue
            while stop is not None and density["last_time"] is not None and stop <= first:
                integrals[stop] = capture(stop)
                stop = next(current, None)
            if stop is None:
                return
            cursor = summary["cursor"] if i == len(history) - 1 else None
            source = _read_span(
                path,
                skip + max(0, discard_count - offset),
                skip + count,
                atoms,
                cursor,
                counters,
                left_time if i == start else None,
                clock,
            )
            replayed.add(i)
            try:
                for xyz, times, steps, cell in source:
                    if clock is not None:
                        times = analysis_times(steps, clock)
                    pos = 0
                    while pos < len(times) and stop is not None:
                        take = int(np.searchsorted(times, stop, side="right"))
                        sl = slice(pos, take)
                        pos = take
                        step_times = times[sl]
                        if len(step_times):
                            coords, boxes = xyz[sl], cell[sl]
                            z, e, area, *_ = project(coords, boxes, surface, edges)
                            mobile = z[:, carbon + nitrogen]
                            bins = np.searchsorted(e, mobile, side="right") - 1
                            bins[mobile == e[-1]] = len(e) - 2
                            _integrate_density(bins, area, widths, len(carbon), step_times, density)
                            if joint:
                                _integrate_joint(
                                    bins, area, widths, len(carbon), step_times, joint_state
                                )
                            if charges is not None:
                                charge_values = charge_moments(z, e, area, charges, electrode)
                                integrate_charge(charge_state, charge_values, step_times)
                            if rdf:
                                samples = pair_counts(
                                    coords,
                                    boxes,
                                    carbon,
                                    nitrogen,
                                    options["rdf_edges_nm"],
                                    vectors,
                                    per_frame=True,
                                )
                                integrate_rdf(radial, step_times, samples, 1 / np.linalg.det(boxes))
                            if contact_cutoff is not None:
                                values = contact_moments(
                                    coords[:, carbon],
                                    coords[:, nitrogen],
                                    boxes,
                                    bins,
                                    area,
                                    e,
                                    contact_cutoff,
                                    vectors,
                                    charge_values[:, 0] if charges is not None else None,
                                )
                                integrate_contact(contact_state, values, step_times)
                        if stop <= times[-1]:
                            integrals[stop] = capture(stop)
                            stop = next(current, None)
                    if stop is None:
                        return
            finally:
                source.close()
            offset += count

    segment_ends = [row[-1] for row in history]
    local_queries = {}
    global_queries = []
    for i, (left, right) in enumerate(windows):
        segment = bisect_left(segment_ends, left)
        _, _, size, first, end = history[segment]
        limit = end
        if segment + 1 < len(history):
            _, _, _, next_first, next_end = history[segment + 1]
            limit = next_first + (next_end - next_first) / 8
        # A nearby endpoint can cancel the earlier integral cheaply. Keep wider
        # intervals on global checkpoint differences.
        if size >= 512 and first + (end - first) / 8 <= left and right <= limit:
            local_queries.setdefault(segment, []).append((left, right, i))
        else:
            global_queries.append((left, right, i))
    global_integrals = {}
    integrals = [global_integrals] * len(windows)
    for segment, query in local_queries.items():
        _, _, count, first, end = history[segment]
        # A fresh seek costs less than decoding a gap larger than two typical batches.
        max_gap = 256 * (end - first) / (count - 1)
        groups = []
        rightmost = -np.inf
        for left, right, i in sorted(query):
            if left - rightmost > max_gap:
                groups.append([])
            groups[-1].append((left, right, i))
            rightmost = max(right, rightmost)
        for group in groups:
            target = {}
            stops = sorted({point for left, right, _ in group for point in (left, right)})
            prefix(segment, stops, target, left_time=stops[0])
            for _, _, i in group:
                integrals[i] = target
    by_checkpoint = {}
    for stop in sorted({point for left, right, _ in global_queries for point in (left, right)}):
        if stop == full["last_time"]:
            global_integrals[stop] = {
                key: summary[key]["integral"]
                for key in ("elapsed", "joint", "charge", "contact")
                if key in summary
            }
            if rdf:
                global_integrals[stop]["rdf"] = summary["observables"]["rdf_elapsed"]["integral"]
            continue
        nearest = bisect_right(boundary_times, stop) - 1
        start = boundary_indices[nearest] if nearest >= 0 else 0
        by_checkpoint.setdefault(start, []).append(stop)
    for start, query in by_checkpoint.items():
        prefix(start, query, global_integrals)
    results = []
    for (left, right), bounds in zip(windows, integrals, strict=True):
        differences = {
            key: np.asarray(end) - np.asarray(bounds[left][key])
            for key, end in bounds[right].items()
        }
        duration = right - left
        carbon_mean, nitrogen_mean = differences["elapsed"] / duration
        result = dict(
            time_range_ps=[left, right],
            C_mean_mol_L=carbon_mean.tolist(),
            N_mean_mol_L=nitrogen_mean.tolist(),
        )
        if joint:
            product, occupied = differences["joint"] / duration
            result.update(
                CN_mean_product_mol_L2=product.tolist(),
                joint_occupied_time_fraction=occupied.tolist(),
                CN_covariance_mol_L2=(product - carbon_mean * nitrogen_mean).tolist(),
            )
        if charges is not None:
            result["charge_profile"] = describe_charge(
                options["charge_profile"], charges, edges, differences["charge"] / duration
            )
        if rdf:
            result["elapsed_rdf"] = elapsed_rdf_report(differences["rdf"], duration, options)
        if contact_cutoff is not None:
            result["contact"] = describe_contact(
                differences["contact"],
                contact_cutoff,
                options["charge_profile"]["source_ref"] if charges is not None else None,
            )
        results.append(result)
    return dict(
        windows=results,
        replayed_segments=sorted(replayed),
        decoded_frames=counters["indexed_frames_decoded"],
        native_batch_reads=counters["native_batch_reads"],
        time_search_reads=counters["time_search_reads"],
        weighting="left-held observations clipped to the explicit time interval",
        atom_indices={"C": carbon, "N": nitrogen, "surface": surface},
    )


def _selected_grid(last, raw, selected, stride, gap, clock):
    """Uniform saved grid: raw excludes discarded frames but includes stride skips."""
    start = last - (raw - 1) * gap
    end = start + (selected - 1) * stride * gap
    return dict(
        saved_interval_steps=gap,
        selected_interval_steps=stride * gap,
        selected_interval_ps=step_time(stride * gap, dict(clock, origin_ps=0)),
        selected_step_range=[start, end],
        selected_time_range_ps=[step_time(start, clock), step_time(end, clock)],
    )


def _time_indices(requested, grid, selected, clock):
    """Search the validated selected grid, without rounding to the nearest saved frame."""
    start = grid["selected_step_range"][0]
    gap = grid["selected_interval_steps"]

    def time_at(index):
        return step_time(start + index * gap, clock)

    indices = []
    for target in requested:
        i = bisect_left(range(selected), target, key=time_at)
        if i == selected or time_at(i) != target or (i + 1 < selected and time_at(i + 1) == target):
            nearby = [(j, time_at(j)) for j in (i - 1, i, i + 1) if 0 <= j < selected]
            raise TrajectoryContinuityError(
                f"No unique retained frame at {target} ps; nearby (selected index, ps): {nearby}",
                "md_extract_time_unavailable",
                "Check discard_ps, stride and the saved clock. Request exact retained times "
                "or explicitly choose extract indices. No substitution or interpolation.",
            )
        indices.append(i)
    return indices


def density(
    paths,
    topology,
    atoms,
    discard,
    stride,
    seed,
    state,
    options,
    project,
    *,
    openmm_ensemble=None,
    msd_only=False,
    centers=None,
    scan_selected=False,
    requested_times=None,
    rdf_only=False,
    hbond_only=False,
    fit=None,
    bonded_pairs=None,
):
    """Resume over closed segments. Welford moments require storage only per bin."""
    from copy import deepcopy

    chunk = options.pop("chunk_frames", 256)
    rebuild_changed = options.pop("rebuild_changed", False)
    charge_page = options.pop("charge_segment_page", None)
    observable_page = options.pop("observable_segment_page", None)
    extract = options.pop("extract", None)
    turnover = options.pop("extract_turnover", None)
    window = options.pop("elapsed_window_ps", None)
    windows = options.pop("elapsed_windows_ps", None)
    event_page = options.pop("residence_event_page", None)
    horizon = options.pop("residence_horizon_ps", None)
    from chem_compute_md.joint_blocks import sampled_geometry_digest
    from chem_compute_md.online import (
        advance_digest,
        analysis_times,
        observe,
        report,
        validate_step_clock,
    )

    vectors = options.pop("_vectors")
    validate_bins = options.pop("_bins")
    unwrap = options.pop("_unwrap")
    target = options.pop("expected_last_step", None)
    interval = options.get("step_interval")
    step_clock = options.get("step_clock")
    validate_step_clock(step_clock)
    if not 1 <= chunk <= 65536 or (interval is not None and interval < 1):
        raise ValueError("invalid chunk size or step interval")
    if set(options) - {
        *ANALYSIS_REFS,
        "surface",
        "carbon",
        "nitrogen",
        "edges_nm",
        "block_frames",
        "step_interval",
        "step_clock",
        "surface_motion",
        "growing",
        "orientation",
        "rdf_edges_nm",
        "sampling_tick_ps",
        "max_interval_ps",
        "joint_blocks",
        "joint_contact_nm",
        "stream_joint_residence",
        "residence_lag_frames",
        "charge_profile",
        "species",
        "hbonds",
        "shell",
        "_shell_groups",
        "residence_events",
        "msd_block_max_lag_frames",
        "msd_directional",
        *({"molecules", "molecule_blocks"} if centers is not None else set()),
        *({"rdf_sites"} if rdf_only else set()),
        *({"alignment", "molecules", "molecule_blocks"} if fit is not None else set()),
        "elapsed_rdf",
    }:
        raise ValueError("density detail accepts selections and sampling only")
    tick = options.get("sampling_tick_ps")
    track_surface = options.get("surface_motion", False)
    if track_surface:
        from chem_compute_md.surface_motion import observe_motion, report_motion

        if stride != 1:
            raise ValueError("surface_motion requires stride=1")
    elapsed_rdf = options.get("elapsed_rdf", False) or (rdf_only and tick is not None)
    if elapsed_rdf and (not tick or "rdf_edges_nm" not in options):
        raise ValueError("elapsed_rdf requires an explicit time grid and rdf_edges_nm")
    if window is not None and windows is not None:
        raise ValueError("choose a single elapsed_window_ps or an elapsed_windows_ps list")
    requested_windows = [window] if window is not None else windows
    if requested_windows is not None and (
        not tick
        or not 1 <= len(requested_windows) <= 16
        or any(len(row) != 2 or not np.isfinite(row).all() for row in requested_windows)
    ):
        raise ValueError(
            "elapsed windows require two finite times per interval and an explicit time grid"
        )
    max_interval = options.get("max_interval_ps")
    joint = options.get("joint_blocks", False)
    joint_residence = options.get("stream_joint_residence", False)
    contact_cutoff = options.get("joint_contact_nm")
    if contact_cutoff is not None:
        if not joint or not tick or not np.isfinite(contact_cutoff) or contact_cutoff <= 0:
            raise ValueError(
                "joint_contact_nm requires joint_blocks, a positive cutoff and the explicit time grid"
            )
        from chem_compute_md.contact_exposure import (
            contact_moments,
            describe_contact,
            integrate_contact,
        )
    if joint_residence and not joint:
        raise ValueError("stream_joint_residence requires joint_blocks")
    charge_spec = options.get("charge_profile")
    if observable_page is not None and (
        not (options.get("orientation") or "rdf_edges_nm" in options)
        or observable_page["offset"] < 0
        or not 1 <= observable_page["limit"] <= 32
    ):
        raise ValueError("observable_segment_page requires orientation or RDF and a valid page")
    if charge_page is not None and (
        charge_spec is None or charge_page["offset"] < 0 or not 1 <= charge_page["limit"] <= 32
    ):
        raise ValueError(
            "charge_segment_page requires charge_profile, nonnegative offset and limit 1-32"
        )
    species = options.get("species") or []
    hbonds = options.get("hbonds")
    shell = options.get("shell")
    event_selection = options.get("residence_events")
    if event_page is not None and event_selection is None:
        raise ValueError("residence_event_page requires residence_events")
    if event_page is not None and (event_page["offset"] < 0 or not 1 <= event_page["limit"] <= 128):
        raise ValueError("residence_event_page requires offset >= 0 and limit 1-128")
    if event_selection is not None:
        kind, event_index = (event_selection[key] for key in ("kind", "index"))
        available = {
            "joint": len(options["edges_nm"]) - 1 if joint_residence else 0,
            "hydrogen": len(hbonds["triples"]) if hbonds else 0,
            "shell": len(options["_shell_groups"]) if shell else 0,
            "species": len(species),
        }
        if not 0 <= event_index < available.get(kind, 0):
            raise ValueError("residence_events index is outside the enabled observable")
        site_index = event_selection.get("site_index")
        if kind == "species":
            if site_index is None or not 0 <= site_index < len(species[event_index]["sites"]):
                raise ValueError("species residence_events requires a valid site_index")
        elif site_index is not None:
            raise ValueError("site_index is only valid for species residence_events")
    solvent = bool(species or hbonds or shell)
    if horizon is not None and (
        not np.isfinite(horizon) or horizon <= 0 or not (solvent or joint_residence)
    ):
        raise ValueError(
            "residence_horizon_ps requires a positive horizon and enabled residence observable"
        )
    if solvent:
        from chem_compute_md.stream_residence import observe_shell, observe_solvent, report_solvent

        if not tick or any("condition" not in row or "tips" not in row for row in species):
            raise ValueError(
                "density solvent analysis requires a time grid and conditioned species"
            )
        names = [row["name"] for row in species]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("require unique species names")
        if hbonds:
            from chem_compute_md.hbond_dynamics import validate_bonds

            validate_bonds(hbonds)
            triples = hbonds["triples"]
            chunk = min(chunk, max(1, 2_000_000 // len(triples)))

        def indices(values):
            if (
                not values
                or len(set(values)) != len(values)
                or any(type(i) is not int or not 0 <= i < atoms for i in values)
            ):
                raise ValueError("invalid solvent atom indices")
            return values

        pairs = max(
            (len(row["sites"]) * len(row["condition"]["neighbors"]) for row in species), default=1
        )
        if pairs > 2_000_000:
            raise ValueError("conditional coordination exceeds the per-frame pair budget")
        chunk = min(chunk, max(1, 2_000_000 // pairs))
    if charge_spec is not None:
        from chem_compute_md.charge_profile import (
            charge_moments,
            charge_vector,
            describe_charge,
            electrode_mask,
            integrate_charge,
        )

        charges = charge_vector(charge_spec, atoms)
        electrode = electrode_mask(charge_spec, atoms)
    if joint and tick is None:
        raise ValueError("streamed joint exposure requires sampling_tick_ps and max_interval_ps")
    if (tick is not None or max_interval is not None) and (
        not tick
        or not max_interval
        or not np.isfinite([tick, max_interval]).all()
        or not 0 < tick <= max_interval
        or stride != 1
    ):
        raise ValueError("irregular density requires a positive tick and gap bound and stride=1")
    standalone = msd_only or rdf_only or hbond_only or fit is not None
    if rdf_only:
        from chem_compute_md.bulk_rdf import groups, summarize

        rdf_sites = groups(options["rdf_sites"], atoms)
    if not standalone:
        surface, c, n = [options[key] for key in ("surface", "carbon", "nitrogen")]
        ids = surface + c + n
        if not all((surface, c, n)) or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= atoms:
            raise ValueError("invalid density selections")
    residence_limit = options.get("residence_lag_frames")
    if residence_limit is not None:
        if standalone or (tick is not None and tick != max_interval):
            raise ValueError(
                "residence_lag_frames requires density and a uniform recorded time grid"
            )
        chunk = min(chunk, max(1, 250_000 // len(ids)))
    width = 1 if rdf_only or hbond_only or fit is not None else options["block_frames"]
    edges = [] if standalone else options["edges_nm"]
    lag = options.get("msd_block_max_lag_frames")
    direction = options.get("msd_directional")
    from chem_compute_md.msd_sites import select_sites

    tracers, msd_ids = select_sites(
        direction, centers, [] if standalone else c + n, atoms, width, lag, tick
    )
    if width < 1 or (not standalone and len(edges) < 2):
        raise ValueError("invalid block or grid")
    if joint or charge_spec is not None:
        chunk = min(chunk, max(1, 250_000 // (len(edges) - 1)))
    if elapsed_rdf:
        chunk = min(chunk, max(1, 250_000 // max(1, len(options["rdf_edges_nm"]) - 1)))
    strided_msd = lag is not None and stride > 1
    if bonded_pairs is not None:
        chunk = min(chunk, max(1, 100_000 // max(1, len(bonded_pairs.centers.indices))))
    if strided_msd or centers is not None:
        chunk = min(chunk, max(1, 100_000 // len(msd_ids)))
    settings = [_identity(topology), discard, stride, seed, options]
    if hbonds:
        settings.append("hydrogen_residence_bounds_v2")
    if shell:
        settings.append("shell_exchange_bounds_v2")
    encoded_settings = json.dumps(json_state_numbers(settings), sort_keys=True).encode()
    old_config = hashlib.sha256(b"direct_cell_projection_v2:" + encoded_settings).hexdigest()
    threshold = xdr_discard_time(discard)
    first_step = xdr_discard_step(discard, step_clock)
    # Only a time rounded down can recover a frame previously skipped by
    # searchsorted, changing the stride phase and all subsequent blocks.
    previous_config = (
        hashlib.sha256(b"xdr_discard_v3:" + encoded_settings).hexdigest()
        if threshold < discard else old_config
    )
    # Old checkpoints can contain minimum images from an unreduced
    # triclinic basis. Pure density profiles do not depend on that choice.
    image_dependent = (
        lag is not None or solvent or contact_cutoff is not None or fit is not None
        or options.get("orientation") or "rdf_edges_nm" in options
    )
    config = (
        hashlib.sha256(b"reduced_mic_v4:" + encoded_settings).hexdigest()
        if image_dependent else previous_config
    )
    stored_time_config = config
    if first_step is not None:
        config = hashlib.sha256(b"step_discard_v5:" + encoded_settings).hexdigest()
    selected_image_config = config
    if strided_msd:
        config = hashlib.sha256(b"raw_msd_images_v6:" + encoded_settings).hexdigest()
    separate_da_config = config
    if hbonds and "max_da_nm" in hbonds:
        config = hashlib.sha256(b"hydrogen_centered_v7:" + encoded_settings).hexdigest()
    files = [_identity(p) for p in paths]
    unbonded_config = config
    if bonded_pairs is not None and bonded_pairs.locations:
        config = hashlib.sha256(b"orientation_graph_v8:" + config.encode() + bonded_pairs.digest).hexdigest()
    state = dict(state or {})
    rebuilt = False
    if state:
        expected = state.pop("state_sha256", None)
        if expected != hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest():
            state = {}
            rebuilt = True
    done = len(state.get("files", []))
    growing = options.get("growing", False)
    replay_reason = None
    if state and state["config"] != config:
        legacy = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        if state["config"] == unbonded_config:
            replay_reason = "orientation_images_changed"
        elif state["config"] == separate_da_config:
            replay_reason = "hydrogen_images_changed"
        elif state["config"] == selected_image_config:
            replay_reason = "msd_images_before_stride"
        elif state["config"] == stored_time_config:
            replay_reason = "discard_precision_changed"
        elif state["config"] == previous_config:
            replay_reason = "minimum_image_changed"
        elif state["config"] == old_config:
            replay_reason = "discard_precision_changed"
        elif state["config"] == legacy:
            replay_reason = "cell_projection_changed"
        else:
            raise ValueError("resume state does not match analysis settings")
    old_files = state.get("files", [])
    if (
        not growing
        and not replay_reason
        and not state.get("trr_coordinates_checked")
        and any(Path(row[0]).suffix.lower() == ".trr" for row in old_files)
    ):
        replay_reason = "trr_coordinates_unverified"
    old_segments = state.get("segments", [])
    old_times = state.get("segment_times_ps", [row[2:] for row in old_segments])
    if (
        not replay_reason and not step_clock and not interval
        and not state.get("overlap_steps_checked")
        and any(row[0] for row in old_segments)
    ):
        replay_reason = "overlap_steps_unverified"
    if (
        state and not replay_reason and tick and options.get("orientation")
        and "orientation_elapsed" not in state.get("observables", {})
    ):
        replay_reason = "orientation_time_missing"
    if state and not replay_reason and "cadence" not in state:
        replay_reason = "cadence_unverified"
    if state and not replay_reason and "sampled_geometry_sha256" not in state:
        replay_reason = "sampled_geometry_unverified"
    prior_exchange = state.get("observables", {}).get("neighbor_exchange", {}).get("exchange", {})
    if not replay_reason and prior_exchange.get("exits") and "last_exit" not in prior_exchange:
        replay_reason = "last_exit_missing"
    matching = 0
    for old, current in zip(old_files, files, strict=False):
        if old != current:
            break
        matching += 1
    grows_in_place = (
        growing
        and done > 0
        and matching == done - 1
        and len(files) >= done
        and files[matching][0] == old_files[matching][0]
        and files[matching][1] >= old_files[matching][1]
        and (
            not rebuild_changed
            or (
                files[matching][1] > old_files[matching][1]
                and files[matching][-2:] == old_files[matching][-2:]
            )
        )
    )
    prechecked_bytes = 0
    prefix_digest = None
    prefix_changed = False
    if (rebuild_changed or replay_reason) and grows_in_place:
        prechecked_bytes = state["cursor"]["bytes"]
        prefix_digest = hashlib.sha256()
        with Path(paths[matching]).open("rb") as handle:
            advance_digest(handle, prefix_digest, prechecked_bytes)
        if prefix_digest.hexdigest() != state["cursor"]["sha256"]:
            prefix_changed = True
            grows_in_place = False
            prefix_digest = None
    changed = matching < done and not grows_in_place
    # A growing manifest changes its length and final digest. The ensemble
    # must remain constant, and verify_binding checks every supplied segment.
    # Only an explicit rebuild of edited files may create an unbound derivative.
    previous_ensemble = state.get("openmm_ensemble_sha256")
    if (
        previous_ensemble is not None
        and previous_ensemble != openmm_ensemble
        and not (changed and rebuild_changed and openmm_ensemble is None)
    ):
        raise ValueError(
            "OpenMM binding mismatch on resume: restore openmm_binding for this ensemble "
            "or start a new analysis"
        )
    reason = "corrupt_state" if rebuilt else "cold"
    checkpoints = dict(state.get("checkpoints", {}))
    if changed and not rebuild_changed:
        raise ValueError(
            "resume state does not match closed segments; confirm sources before rebuilding"
        )
    if replay_reason:
        # Old moments can differ at a cell or time boundary. Retain the
        # source checks above, then replay only once.
        reason = replay_reason
        state, checkpoints, done = {}, {}, 0
        grows_in_place, prefix_digest = False, None
    elif changed:
        done = max((int(i) for i in checkpoints if int(i) <= matching), default=0)
        state = json.loads(checkpoints[str(done)]) if done else {}
        if done:
            state["segments"] = old_segments[:done]
        reason = "changed_segments" if done == matching else "checkpoint_unavailable"
        if prefix_changed and done == matching:
            reason = "growing_prefix_changed"
        checkpoints = {key: value for key, value in checkpoints.items() if int(key) < done}
    elif state:
        reason = (
            "growing_append"
            if grows_in_place
            else ("added_segments" if len(files) > done else "unchanged")
        )
    history = [(str(paths[i]), *row) for i, row in enumerate(state.get("segments", []))]
    # Raw XDR time is needed for byte-level joins. Scientific windows,
    # including replay diagnostics, must use the verified physical times.
    spans = list(old_times[:done]) if step_clock else []
    if not growing and len(history) != done:
        raise ValueError("invalid state segment count")
    shape = (2, 0 if standalone else len(edges) - 1)
    mean, m2, pending = [
        np.array(state.get(k, np.zeros(shape)), float) for k in ("mean", "m2", "pending")
    ]
    raw = state.get("raw", 0)
    selected = state.get("selected", 0)
    fingerprint = state.get("sampled_geometry_sha256", "")
    initial = selected
    last = state.get("last_step")
    first = state.get("first_time")
    cadence = dict(state.get("cadence", {}))
    dt = state.get("interval")
    total = sum(row[2] for row in history)
    cursor = {}
    # RDF and MSD update nested moments before the final frame check. A
    # failed append must leave the caller's receipt and checksum usable for retry.
    stats = deepcopy(state.get("observables", {}))
    msd_state = dict(state.get("block_msd", {}))
    for key in ("adjacent", "directional"):
        if key in msd_state:
            msd_state[key] = deepcopy(msd_state[key])

    def msd_step_lags() -> NDArray[np.float64] | None:
        # A first chunk may contain a single frame. Use the supplied interval
        # immediately, before the reader can confirm it with a second frame.
        spacing = cadence.get("step_interval", interval)
        if lag is None or not step_clock or not spacing:
            return None
        msd_state.setdefault("dt", step_clock["dt_ps"] * spacing * stride)
        steps = np.arange(1, lag + 1, dtype=np.int64) * spacing * stride
        return analysis_times(steps, step_clock, relative=True)

    verified_lags = msd_step_lags()
    elapsed = dict(state.get("elapsed", {}))
    joint_state = dict(state.get("joint", {}))
    contact_state = dict(state.get("contact", {}))
    motion = dict(state.get("surface_motion", {}))
    residence = None
    if residence_limit is not None:
        from chem_compute_md.stream_residence import LayerResidence

        residence = LayerResidence(
            state.get("layer_residence", {}), residence_limit, len(c), len(c) + len(n), stride
        )
        if residence.raw != raw:
            raise ValueError("layer residence state differs from density prefix")
    joint_spell_state = deepcopy(state.get("joint_residence", {}))
    if event_selection and kind == "joint":
        joint_spell_state["record_index"] = event_index
    charge_state = dict(state.get("charge", {}))
    solvent_state = deepcopy(state.get("solvent", {}))
    if charge_spec is not None:
        charge_shape = (2, shape[1])
        charge_mean, charge_m2, charge_pending = [
            np.asarray(charge_state.get(key, np.zeros(charge_shape)), dtype=float)
            for key in ("block_mean", "block_m2", "block_pending")
        ]
    if tick and not elapsed:
        elapsed = dict(
            integral=np.zeros(shape).tolist(), first_time=None, last_time=None, last_density=None
        )
    if tick:
        cadence["tick_ps"] = tick
    if growing:
        total = state.get("total", 0)
    read_stats = dict(
        decoded_frames=0,
        hashed_prefix_bytes=prechecked_bytes,
        overlap_fingerprint_frames=0,
        overlap_reread_frames=0,
        overlap_headers_skipped=0,
    )
    segment_reads = []
    read_totals = dict.fromkeys(read_stats, 0)
    checkpoint_size = sum(len(row) for row in checkpoints.values())
    join_tail = list(state.get("join_tail", []))

    def snapshot():
        summary = dict(
            cursor=cursor,
            total=total,
            observables=stats,
            raw=raw,
            selected=selected,
            sampled_geometry_sha256=fingerprint,
            first_time=first,
            cadence=cadence.copy(),
            last_step=last,
            interval=dt,
            mean=mean.tolist(),
            m2=m2.tolist(),
            pending=pending.tolist(),
        )
        if tick:
            summary["elapsed"] = elapsed
        if join_tail:
            summary["join_tail"] = join_tail
        if lag is not None:
            summary["block_msd"] = msd_state
        if joint:
            summary["joint"] = joint_state
        if contact_cutoff is not None:
            summary["contact"] = contact_state
        if track_surface:
            summary["surface_motion"] = motion
        if residence is not None:
            summary["layer_residence"] = residence.snapshot()
        if joint_residence:
            summary["joint_residence"] = joint_spell_state
        if solvent:
            summary["solvent"] = solvent_state
        if charge_spec is not None:
            summary["charge"] = charge_state | dict(
                block_mean=charge_mean.tolist(),
                block_m2=charge_m2.tolist(),
                block_pending=charge_pending.tolist(),
            )
        return summary

    def save_checkpoint():
        nonlocal checkpoint_size
        key = str(len(history))
        if (
            not 0 < len(history) < len(files)
            or key in checkpoints
            or checkpoint_size >= CHECKPOINT_BYTES
        ):
            return
        saved_state = snapshot()
        # Only the currently open file needs byte anchors. Prefix boundaries retain
        # the cursor digest and can use the ordinary XDR index while they are closed.
        saved_state["cursor"] = {
            key: value
            for key, value in cursor.items()
            if key not in {"frame_anchors", "anchor_spacing_frames"}
        }
        saved = json.dumps(json_state_numbers(saved_state), separators=(",", ":"))
        if checkpoint_size + len(saved) <= CHECKPOINT_BYTES:
            checkpoints[key] = saved
            checkpoint_size += len(saved)

    terminal_unchanged = growing and done > 0 and not grows_in_place
    if done and (not growing or terminal_unchanged):
        cursor.update(state.get("cursor", {}))
        save_checkpoint()
    reader = (
        _rolling(
            paths,
            atoms,
            chunk,
            interval,
            target,
            state,
            cursor,
            history,
            terminal_unchanged,
            max_interval,
            read_stats,
            prefix_digest,
            join_tail,
            step_clock,
            cadence,
        )
        if growing
        else blocks(
            paths[done:],
            atoms,
            chunk,
            interval,
            target,
            history,
            state,
            max_interval,
            read_stats,
            step_clock,
            cadence,
        )
    )
    reused_selected = selected
    replay_start = None
    for batch in reader:
        if batch is None:
            segment_reads.append(
                dict(
                    index=len(history) - 1,
                    **{key: value - read_totals[key] for key, value in read_stats.items()},
                )
            )
            read_totals.update(read_stats)
            save_checkpoint()
            continue
        xyz, t, s, box = batch
        last = int(s[-1])
        if step_clock:
            t = analysis_times(s, step_clock)
            index = len(history)
            if index == len(spans):
                spans.append([float(t[0]), float(t[-1])])
            else:  # Extending a growing terminal segment
                spans[index] = [spans[index][0], float(t[-1])]
        if replay_start is None:
            replay_start = float(t[0])
        if step_clock and lag is not None and verified_lags is None:
            verified_lags = msd_step_lags()
        if first is None:
            first = float(t[0])
        total += len(t)
        if total > 1:
            dt = (float(t[-1]) - first) / (total - 1)
        skip = int(
            np.searchsorted(t, threshold) if first_step is None else np.searchsorted(s, first_step)
        )
        take = slice(skip + (-raw) % stride, None, stride)
        path_coords = None
        if strided_msd and skip < len(t):
            from chem_compute_md.msd_images import sample_path

            path_coords = xyz[skip:, msd_ids].astype(float)
            path_cell = box[skip:].astype(float)
            if centers is not None:
                path_coords = centers.sample(path_coords, path_cell, vectors)
            path_coords = sample_path(
                msd_state, path_coords, path_cell,
                raw, stride, vectors,
            )
        if residence is not None and stride > 1 and skip < len(t):
            raw_cell = box[skip:].astype(float)
            raw_xyz = xyz[skip:, ids].astype(float)
            if not (
                np.isfinite(raw_xyz).all()
                and np.isfinite(raw_cell).all()
                and (np.linalg.det(raw_cell) > 0).all()
            ):
                raise ValueError("invalid trajectory or cell in layer residence")
            z_all = project(raw_xyz, raw_cell, list(range(len(surface))), edges)[0][
                :, len(surface) :
            ]
            residence.observe((z_all >= edges[0]) & (z_all <= edges[-1]), t[skip:], s[skip:])
            del raw_cell, raw_xyz, z_all
        raw += len(t) - skip
        if not len(t[take]):
            continue
        cell = box[take].astype(float)
        coords = xyz[take]
        # Save one exact prefix of the existing geometry chain, independent
        # of chunking, filenames and restart boundaries. No extra frame reads.
        # Keep the raw digest above independent of imaging. A wrapped copy
        # may differ in every file yet contain the exact same periodic sites.
        # Bound the extra hashing and receipt size. Never splice a new suffix
        # onto a legacy checkpoint that lacks the beginning of the witness.
        if lag is not None and selected < 32:
            witnesses = msd_state.get("sample_prefix_sha256", [])
            if len(witnesses) == selected:
                msd_state["sample_prefix_sha256"] = witnesses + [
                    sampled_geometry_digest("", coords[i:i+1], cell[i:i+1])
                    for i in range(min(len(coords), 32 - selected))
                ]
        if lag is not None and selected < width:
            from chem_compute_md.joint_blocks import periodic_prefix

            periodic_prefix(msd_state, selected, width, coords, cell)
        if lag is not None and selected < width <= selected + len(coords):
            cut = width - selected
            fingerprint = sampled_geometry_digest(fingerprint, coords[:cut], cell[:cut])
            msd_state["first_block_geometry_sha256"] = fingerprint
            fingerprint = sampled_geometry_digest(fingerprint, coords[cut:], cell[cut:])
        else:
            fingerprint = sampled_geometry_digest(fingerprint, coords, cell)
        if not np.isfinite(cell).all() or np.any(np.linalg.det(cell) <= 0):
            raise ValueError("invalid trajectory or cell")
        if lag is not None:
            from chem_compute_md.online import observe_msd

            if path_coords is None:
                path_coords = xyz[take][:, msd_ids].astype(float)
                if centers is not None:
                    path_coords = centers.sample(path_coords, cell, vectors)
                if not np.isfinite(path_coords).all():
                    raise ValueError("invalid MSD tracer or reference coordinates")
            observe_msd(
                msd_state,
                path_coords,
                cell,
                t[take],
                width,
                lag,
                unwrap,
                direction=direction,
                verified_lags=verified_lags,
            )
        if options.get("orientation") or "rdf_edges_nm" in options:
            if rdf_only and not np.isfinite(coords).all():
                raise ValueError("invalid RDF trajectory coordinates")
            observe(
                stats,
                options,
                coords.astype(float, copy=False),
                cell,
                edges,
                project,
                vectors,
                validate_bins,
                times=t[take] if elapsed_rdf else None,
                orientation_times=t[take] if tick else None,
                bonded_pairs=bonded_pairs,
                rdf_sites=rdf_sites if rdf_only else None,
            )
        if standalone and tick:
            if elapsed["first_time"] is None:
                elapsed["first_time"] = float(t[take][0])
            elapsed["last_time"] = float(t[take][-1])
        if fit is not None:
            fit.observe(stats, coords, cell, t[take], vectors)
        if rdf_only or msd_only or fit is not None:
            selected += len(coords)
            continue
        if charge_spec is None and not solvent:
            coords = coords[:, ids]
        coords = coords.astype(float, copy=False)
        if not np.isfinite(coords).all():
            raise ValueError("invalid trajectory or cell")
        if charge_spec is not None or solvent:
            if hbond_only:
                # Hydrogen geometry does not use projected layer coordinates.
                layer_data = (None, None, None)
            else:
                z, e, area, normal, period, _ = project(coords, cell, surface, edges)
                layer_data = (z, e, normal)
                anchor = surface[0]
                if charge_spec is not None:
                    values = charge_moments(z, e, area, charges, electrode)
                    integrate_charge(charge_state, values, t[take])
            if solvent:
                observe_solvent(
                    solvent_state, options, coords, cell, *layer_data, t[take], vectors, indices
                )
            if hbond_only:
                selected += len(coords)
                continue
            if shell:
                observe_shell(solvent_state, options, coords, cell, t[take], vectors)
            mobile = z[:, c + n]
        else:
            z, e, area, normal, period, _ = project(coords, cell, list(range(len(surface))), edges)
            anchor = 0
            mobile = z[:, len(surface) :]
        if track_surface:
            observe_motion(motion, coords[:, anchor], z[:, anchor], normal, period[:, 0], t[take])
        # Sum inverse-area weights, not raw counts, for fluctuating cells.
        bins = np.searchsorted(e, mobile, side="right") - 1
        bins[mobile == e[-1]] = len(e) - 2
        if residence is not None and stride == 1:
            residence.observe((bins >= 0) & (bins < len(e) - 1), t[take], s[take])
        if tick:
            widths = np.diff(e) * 0.602214076
            _integrate_density(bins, area, widths, len(c), t[take], elapsed)
            if joint:
                _integrate_joint(
                    bins,
                    area,
                    widths,
                    len(c),
                    t[take],
                    joint_state,
                    joint_spell_state if joint_residence else None,
                )
            if contact_cutoff is not None:
                contact_values = contact_moments(
                    xyz[take][:, c].astype(float),
                    xyz[take][:, n].astype(float),
                    cell,
                    bins,
                    area,
                    e,
                    contact_cutoff,
                    vectors,
                    values[:, 0] if charge_spec is not None else None,
                )
                integrate_contact(contact_state, contact_values, t[take])
        offset = 0
        while offset < len(area):
            stop = min(len(area), offset + width - selected % width)
            if charge_spec is not None:
                charge_pending += values[offset:stop, :2].sum(axis=0)
            for group, columns in enumerate((slice(None, len(c)), slice(len(c), None))):
                b = bins[offset:stop, columns]
                rows, cols = np.where((b >= 0) & (b < len(e) - 1))
                pending[group] += np.bincount(
                    b[rows, cols], weights=1 / area[offset + rows], minlength=len(e) - 1
                ) / (np.diff(e) * 0.602214076)
            selected += stop - offset
            offset = stop
            if selected % width == 0:
                sample = pending / width
                delta = sample - mean
                mean += delta / (selected // width)
                m2 += delta * (sample - mean)
                pending.fill(0)
                if charge_spec is not None:
                    sample = charge_pending / width
                    delta = sample - charge_mean
                    charge_mean += delta / (selected // width)
                    charge_m2 += delta * (sample - charge_mean)
                    charge_pending.fill(0)
    if requested_times and selected >= width:
        grid = _selected_grid(last, raw, selected, stride, interval, step_clock)
        extract = _time_indices(requested_times, grid, selected, step_clock)
    if scan_selected:
        extract = range(selected)
    if turnover:
        extract = []
        for ref in turnover:
            index, remainder = divmod(ref["joined_frame"] - (total - raw), stride)
            if remainder or not 0 <= index < selected:
                raise ValueError(
                    f"Turnover frame {ref['joined_frame']} at {ref['time_ps']} ps not retained; "
                    "restore original discard_ps and stride=1; no interpolation"
                )
            extract.append(index)
    indexed = (
        _indexed_frames(
            history,
            extract,
            topology,
            atoms,
            selected,
            total - raw,
            stride,
            cursor if cursor.get("pending_bytes") or cursor.get("frame_anchors") else None,
            seed,
            step_clock,
        )
        if extract is not None
        else (None, {})
    )
    if files != [_identity(p) for p in paths]:
        raise ValueError("segments changed during read")
    if requested_times and indexed[0] and [f["time_ps"] for f in indexed[0]] != requested_times:
        raise ValueError("indexed frame times disagree with the verified clock")
    count = selected // width
    if not count:
        if fit is not None:
            raise ValueError("at least one alignment frame required")
        if hbond_only:
            raise ValueError("at least one hydrogen-bond frame required")
        if rdf_only:
            raise ValueError("at least one RDF frame required")
        if msd_only:
            raise IncompleteMSDBlockError(total, selected, width, seed)
        raise ValueError("at least one complete density block required")
    summary = dict(
        **snapshot(),
        config=config,
        files=files,
        trr_coordinates_checked=True,
        overlap_steps_checked=True,
        checkpoints=checkpoints,
        segments=[row[1:] for row in history],
    )
    if openmm_ensemble is not None:
        summary["openmm_ensemble_sha256"] = openmm_ensemble
    if step_clock:
        summary["segment_times_ps"] = spans
        history = [(*row[:3], *span) for row, span in zip(history, spans, strict=True)]
    queried = (
        _elapsed_query(
            requested_windows,
            summary,
            history,
            atoms,
            options,
            project,
            charges if charge_spec else None,
            vectors,
        )
        if requested_windows is not None
        else None
    )
    if queried is not None and files != [_identity(p) for p in paths]:
        raise ValueError("segments changed during window read")
    summary = json_state_numbers(summary)
    encoded_state = json.dumps(summary, sort_keys=True).encode()
    summary["state_sha256"] = hashlib.sha256(encoded_state).hexdigest()
    profile = dict(blocks=count, pending_frames=selected % width)
    if fit is not None:
        profile = dict(detail="alignment")
    elif hbond_only:
        profile = dict(detail="hydrogen")
    elif rdf_only:
        profile = dict(detail="rdf")
    elif msd_only:
        profile.update(detail="msd")
    else:
        profile.update(edges_nm=edges)
    result = dict(
        rebuilt_corrupt_state=rebuilt,
        rebuilt_changed_segments=changed,
        frames=selected,
        sampled_geometry_sha256=fingerprint,
        new_frames=selected - initial,
        **profile,
        seed=seed,
        duplicates_removed=sum(r[1] for r in history),
        **({"validated_step_clock": step_clock} if step_clock is not None else {}),
        resume_state=summary,
        recovery=dict(
            reason=reason,
            **read_stats,
            reused_selected_frames=reused_selected,
            reused_closed_segments=done - int(grows_in_place),
            first_changed_segment=matching if changed else None,
            processed_segments=list(range(done - int(grows_in_place), len(files))),
            segment_reads=segment_reads,
            invalidated_previous_time_ps=[old_times[matching][0], old_times[-1][1]]
            if changed
            else None,
            previous_dependency_time_ps=[
                old_times[matching - 1][1] if matching else old_times[0][0],
                old_times[-1][1],
            ]
            if changed
            else None,
            replayed_time_ps=[replay_start, history[-1][-1]]
            if replay_start is not None
            else None,
            checkpoint_count=len(checkpoints),
            checkpoint_bytes=checkpoint_size,
            state_bytes=len(encoded_state) + len(', "state_sha256": ""') + 64,
        ),
        scientific_qualification_passed=False,
        limitations=(
            "Complete blocks only; SEM assumes independent blocks. Verify tracer identity, "
            "saved-frame crossings and the diffusive regime."
            if msd_only else "Concentrations use complete blocks. RDF and orientation include pending frames. SEM assumes independent blocks."
        ),
    )
    snapshots, index_counters = indexed
    if snapshots is not None:
        result["indexed_snapshots"] = snapshots
        result["recovery"].update(index_counters)
    if fit is not None:
        result.update(fit.finish(stats, selected))
        return result
    if rdf_only:
        # A maximum gap alone does not validate a uniform sampling interval.
        gap = cadence.get("step_interval", interval)
        if step_clock and gap and total > 1:
            result["rdf_sampling"] = _selected_grid(last, raw, selected, stride, gap, step_clock)
        duration = None
        if tick:
            duration = elapsed["last_time"] - elapsed["first_time"]
            result.update(
                sampling_tick_ps=tick,
                observed_duration_ps=duration,
                observed_time_range_ps=[elapsed["first_time"], elapsed["last_time"]],
            )
        radial = summarize(stats, options, selected, rdf_sites, duration)
        for key, dest in (("first_turnover", "turnover_frames"), ("last_exit", "last_exit_frames")):
            event = radial.get("neighbor_exchange", {}).get(key)
            if not event:
                continue
            ends = np.cumsum([row[2] for row in history])
            radial[dest] = []
            for side in ("before", "after"):
                joined = total - raw + event[side + "_frame"] * stride
                segment, local = _source_frame(history, ends, joined)
                radial[dest].append(dict(
                    joined_frame=joined, source_segment=segment, source_frame=local,
                    time_ps=event[side + "_ps"], seed=seed,
                ))
        return dict(
            result,
            rdf=radial,
            limitations="Bulk atom RDF over all selected frames. Verify group definitions and homogeneous reference; frames and pairs are not independent replicas.",
        )
    if queried is not None:
        if window is not None:
            result["elapsed_window"] = queried.pop("windows")[0] | queried
        else:
            result["elapsed_windows"] = queried
    if event_page is not None:
        from chem_compute_md.stream_residence import read_event_page

        traces = {"joint": joint_spell_state, "shell": solvent_state.get("shell")}
        if kind == "hydrogen":
            key = ",".join(map(str, hbonds["triples"][event_index]))
            traces[kind] = solvent_state["hydrogen"][key]
        elif kind == "species":
            traces[kind] = solvent_state["species"][species[event_index]["name"]]
        result["residence_event_page"] = read_event_page(
            traces[kind], event_selection, **event_page
        )
    if hbond_only:
        result["limitations"] = "Supplied D-H-A triples only. Transitions between saved frames are unresolved. Verify chemical identities; frames are not independent replicas."
    for i, key in enumerate(() if standalone else ("C", "N")):
        result[key] = dict(
            mol_L=mean[i].tolist(),
            number_nm3=(mean[i] * 0.602214076).tolist(),
            block_sem_mol_L=np.sqrt(m2[i] / (count * (count - 1))).tolist() if count > 1 else None,
        )
    if tick:
        duration = elapsed["last_time"] - elapsed["first_time"]
        result.update(
            sampling_tick_ps=tick,
            observed_duration_ps=duration,
            observed_time_range_ps=[elapsed["first_time"], elapsed["last_time"]],
            time_weighting="Left-held samples over the observed span. Equal-duration block SEM requires full analysis.",
        )
        for i, key in enumerate(() if standalone else ("C", "N")):
            result[key]["time_mean_mol_L"] = (
                (np.asarray(elapsed["integral"][i]) / duration).tolist() if duration else None
            )
        if joint:
            result["joint_elapsed"] = dict(
                observed_duration_ps=duration,
                weighting="left-held observations over the observed span",
                CN_mean_product_mol_L2=None,
                joint_occupied_time_fraction=None,
                CN_covariance_mol_L2=None,
            )
            if duration:
                product, occupied = np.asarray(joint_state["integral"]) / duration
                carbon, nitrogen = (
                    np.asarray(result[key]["time_mean_mol_L"]) for key in ("C", "N")
                )
                result["joint_elapsed"].update(
                    CN_mean_product_mol_L2=product.tolist(),
                    joint_occupied_time_fraction=occupied.tolist(),
                    CN_covariance_mol_L2=(product - carbon * nitrogen).tolist(),
                )
            if joint_residence:
                from chem_compute_md.stream_residence import report_joint_residence

                result["joint_elapsed"]["joint_residence"] = report_joint_residence(
                    joint_spell_state, len(edges) - 1, horizon
                )
            if contact_cutoff is not None:
                result["joint_elapsed"]["contact"] = describe_contact(
                    contact_state["integral"],
                    contact_cutoff,
                    charge_spec["source_ref"] if charge_spec else None,
                )
    if growing:
        result["pending_bytes"] = cursor["pending_bytes"]
        anchors = cursor.get("frame_anchors", [])
        if anchors:
            local_last = history[-1][1] + history[-1][2] - 1
            result["recovery"]["open_frame_index"] = dict(
                retained_anchors=len(anchors),
                nominal_spacing_frames=cursor.get("anchor_spacing_frames"),
                unindexed_tail_frames=local_last - anchors[-1][0],
            )
    if residence is not None:
        result["residence_lags"] = residence.report(step_clock)
    if track_surface:
        result["surface_motion"] = report_motion(motion)
    if solvent:
        report_solvent(solvent_state, options, result, horizon)
    if charge_spec is not None:
        profile = describe_charge(
            charge_spec, charges, edges, np.asarray(charge_state["sum"]) / selected
        )
        profile["frames"] = selected
        profile["density_block_sem_e_nm3"] = None
        profile["cumulative_block_sem_e_nm2"] = None
        if count > 1:
            errors = np.sqrt(np.maximum(charge_m2, 0) / (count * (count - 1)))
            profile["density_block_sem_e_nm3"] = errors[0].tolist()
            profile["cumulative_block_sem_e_nm2"] = np.r_[0, errors[1]].tolist()
        if tick:
            profile["elapsed"] = (
                describe_charge(
                    charge_spec, charges, edges, np.asarray(charge_state["integral"]) / duration
                )
                if duration
                else None
            )
        result["charge_profile"] = profile
        if charge_page is not None:

            def charge_segment(before, after, count):
                moments = np.asarray(after["charge"]["sum"])
                if before["selected"]:
                    moments -= np.asarray(before["charge"]["sum"])
                return {"profile": describe_charge(charge_spec, charges, edges, moments / count)}

            result["charge_segment_page"] = _segment_page(charge_page, summary, charge_segment)
    report(stats, options, result)
    if options.get("orientation"):
        from .orientation_profile import publish

        if bonded_pairs is not None:
            result["orientation_vectors"] = bonded_pairs.policy
        publish(stats, result, options["orientation"])
    if observable_page is not None:

        def observable_segment(before, after, count):
            start = before.get("observables", {})
            difference = {
                key: np.asarray(value) - np.asarray(start.get(key, 0))
                for key, value in after["observables"].items()
                if key not in ("rdf_elapsed", "orientation_elapsed")
            }
            values = {"frames": count}
            report(difference, options, values)
            return values

        result["observable_segment_page"] = _segment_page(
            observable_page, summary, observable_segment
        )
    if lag is not None:
        from chem_compute_md.online import report_msd

        result["block_msd"] = report_msd(
            msd_state, width, lag, direction=direction, verified_lags=verified_lags
        )
        from chem_compute_md.msd_sites import record_sites

        record_sites(result["block_msd"], options, stride, direction, tracers, centers)
        for key in ("first_block_geometry_sha256", "first_block_wrapped_sha256", "sample_prefix_sha256"):
            if prefix := msd_state.get(key):
                result["block_msd"][key] = prefix
        if step_clock and "step_interval" in cadence:
            gap = cadence["step_interval"]
            selected_grid = _selected_grid(last, raw, selected, stride, gap, step_clock)
            start = selected_grid["selected_step_range"][0]
            complete = selected - selected % width
            used_end = start + (complete - 1) * stride * gap
            result["msd_sampling"] = dict(
                **selected_grid,
                complete_block_frames=complete,
                complete_block_step_range=[start, used_end],
                complete_block_time_range_ps=[
                    step_time(start, step_clock), step_time(used_end, step_clock)
                ],
            )
    if elapsed_rdf:
        from chem_compute_md.online import elapsed_rdf_report

        result["elapsed_rdf"] = elapsed_rdf_report(
            stats["rdf_elapsed"]["integral"],
            result["observed_duration_ps"],
            options,
        )
    return result


def shell_segment_ranges(options):
    """Inspect small archived files independently after a failed join, never across it."""
    import mdtraj as md

    from .joint_blocks import hash_block_sources, observe_block_sources

    paths = options["paths"]
    clock = options.get("step_clock")
    interval = options.get("step_interval")
    if (
        not clock or not interval or not 2 <= len(paths) <= 32
        or options.get("replicas") or options.get("growing") or options.get("resume_state")
        or options.get("extract_turnover") or options.get("max_interval_ps")
    ):
        return {}
    # Bound extra diagnostic I/O after an error. Never replace the original
    # blocker if the topology or some other input has become unavailable.
    sources = observe_block_sources(options["topology"], paths)
    if sum(stamp[2] for _, stamp in sources) > 32 * 1024**2:
        return {}
    atoms = md.load_topology(str(options["topology"])).n_atoms
    local_clock = {k: v for k, v in clock.items() if k != "first_step"}
    threshold = xdr_discard_step(options["discard_ps"], clock)
    stride = options["stride"]
    binding = options.get("openmm_binding") or options.get("gromacs_binding")
    rows = []
    for index, path in enumerate(paths):
        row = dict(source_segment=index, status="unverified")
        rows.append(row)
        first = last = None
        count = 0
        try:
            for _, _, steps, cells in blocks(
                [path], atoms, 1024, interval, None, [], step_clock=local_clock
            ):
                if np.any(np.linalg.det(cells) <= 0):
                    raise ValueError("invalid cell")
                if first is None:
                    first = int(steps[0])
                last = int(steps[-1])
                count += len(steps)
        except (OSError, EOFError, ValueError, RuntimeError):
            continue
        if first is None or last is None:
            continue
        start = max(0, (threshold - first + interval - 1) // interval)
        selected = range(start, count, stride)
        row.update(
            status="clock_checked", first_step=first, last_step=last,
            saved_frames=count, selected_frames=len(selected),
            time_ps=[step_time(first, clock), step_time(last, clock)],
        )
        if not selected:
            continue
        row["selected_time_ps"] = [
            step_time(first + selected[i] * interval, clock) for i in (0, -1)
        ]
        # A full-manifest pin cannot authorize a subset. A shell-only scan
        # proposal uses local frame numbers, not the failed joined extraction.
        page = min(len(selected), 64, 50000 // atoms)
        if binding or page < 2 or not options.get("extract"):
            continue
        width = min(options["block_frames"], len(selected))
        row["shell_scan_overrides"] = dict(
            step_clock=dict(local_clock, first_step=first), expected_last_step=last,
            extract=list(range(page)), block_frames=width,
            msd_block_max_lag_frames=min(options["msd_block_max_lag_frames"], width - 1),
        )
    topology, *segments = hash_block_sources(sources)
    for row, segment in zip(rows, segments, strict=True):
        row["segment_sha256"] = segment["sha256"]
        if binding:
            pins = binding["segments_sha256"]
            index = row["source_segment"]
            row["matches_segment_hash"] = index < len(pins) and pins[index] == segment["sha256"]
    return dict(
        segment_ranges=rows, topology_sha256=topology["sha256"],
        range_scope="Separate files only. Stride restarts after discard in each file. No joined "
        "events or independent replicas. Check original hashes; bound files need matching per-file "
        "bindings. Optional overrides scan a first local page only, not the original MSD fit.",
    )
