"""Growing XDR input and mergeable observables."""

import hashlib
import struct
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from functools import lru_cache
from math import ceil, lcm
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

FRAME_ANCHOR_INTERVAL = 128
MAX_FRAME_ANCHORS = 8192
XDR_MAGIC = {".xtc": (1995).to_bytes(4, "big"), ".trr": (1993).to_bytes(4, "big")}
TRR_VERSION = struct.pack(">ii12s", 13, 12, b"GMX_trn_file")
TRR_LAYOUT = struct.Struct(">11i")


def advance_digest(raw, digest, stop):
    while raw.tell() < stop:
        part = raw.read(min(1048576, stop - raw.tell()))
        if not part:
            raise ValueError("trajectory prefix shortened")
        digest.update(part)


def xdr_record_end(
    raw: BinaryIO, pos: int, suffix: str, remaining: int, atoms: int, *, velocity: bool = False
) -> int | None:
    """Validate the size and coordinate layout before decoding a growing record."""
    raw.seek(pos)
    header = raw.read(min(remaining, 92))
    if not XDR_MAGIC[suffix].startswith(header[:4]):
        raise ValueError(f"invalid {suffix} frame header at byte {pos}")
    if suffix == ".xtc":
        if len(header) < 56:
            return None
        natoms = struct.unpack_from(">i", header, 4)[0]
        coordinates = struct.unpack_from(">i", header, 52)[0]
        if natoms != atoms or coordinates != atoms:
            raise ValueError(f"XTC atom count changed at byte {pos}")
        if atoms <= 9:
            size = 56 + 12 * atoms
        else:
            if len(header) < 92:
                return None
            payload = struct.unpack_from(">i", header, 88)[0]
            if payload <= 0:
                raise ValueError(f"invalid XTC compressed payload length at byte {pos}")
            size = 92 + ((payload + 3) & ~3)
    else:
        if len(header) < 76:
            return None
        if header[4:24] != TRR_VERSION:
            raise ValueError(f"invalid TRR version header at byte {pos}")
        ir, energy, box, virial, pressure, topology, sym, coords, vel, force, natoms = (
            TRR_LAYOUT.unpack_from(header, 24)
        )
        precision = box // 9
        size_vector = 3 * atoms * precision
        if natoms != atoms:
            raise ValueError(f"TRR atom count changed at byte {pos}")
        if (
            precision not in (4, 8)
            or box != 9 * precision
            or ir
            or energy
            or topology
            or sym
            or (vel if velocity else coords) != size_vector
            or any(value not in (0, box) for value in (virial, pressure))
            or any(value not in (0, size_vector) for value in (coords, vel, force))
        ):
            kind = "velocity" if velocity else "coordinate"
            raise ValueError(f"invalid TRR {kind} record at byte {pos}")
        size = 76 + 2 * precision + box + virial + pressure + coords + vel + force
    return pos + size if size <= remaining else None


def check_trr_records(
    path: str | Path,
    atoms: int,
    *,
    first_only: bool = False,
    allow_partial: bool = False,
    velocity: bool = False,
) -> int:
    """Require coordinates by default; velocity mode instead requires measured velocities.

    A velocity-only frame can be exactly as long as a position-only frame.
    MDTraj does not expose hasx, and its coordinate buffer can be undefined
    for these records. Use the same layout contract as the growing reader.
    """
    source = Path(path)
    limit = source.stat().st_size
    pos = count = 0
    layout = None
    # Through natoms, the header contains all layout fields, but not the
    # variable step/time. Reuse the decoded length only for identical headers.
    header_size = 24 + TRR_LAYOUT.size
    with source.open("rb") as raw:
        while pos < limit:
            raw.seek(pos)
            header = raw.read(header_size)
            if header != layout:
                end = xdr_record_end(raw, pos, ".trr", limit - pos, atoms, velocity=velocity)
                if end is None:
                    if allow_partial:
                        break
                    raise ValueError(f"incomplete final frame in {source.name}")
                layout = header
                length = end - pos
            if length > limit - pos:
                if allow_partial:
                    break
                raise ValueError(f"incomplete final frame in {source.name}")
            pos += length
            count += 1
            if first_only:
                break
    return count


def grid_start(discard_ps: float, origin: Fraction, dt: Fraction) -> int:
    """Keep an exact returned endpoint, but not its next representable float."""
    first = ceil((Fraction(str(discard_ps)) - origin) / dt)
    return first - 1 if float(origin + (first - 1) * dt) == discard_ps else first


@lru_cache(maxsize=64)
def _clock_scale(origin_ps: float | Fraction, dt_ps: float | Fraction) -> tuple[int, int, int]:
    """Use the same decimal convention as xdr_discard_step, rounding only once."""
    origin, dt = Fraction(str(origin_ps)), Fraction(str(dt_ps))
    unit = lcm(origin.denominator, dt.denominator)
    return int(origin * unit), int(dt * unit), unit


def step_time(step: int, clock: Mapping[str, float]) -> float:
    origin, dt, unit = _clock_scale(clock["origin_ps"], clock["dt_ps"])
    return (origin + int(step) * dt) / unit


def analysis_times(
    steps: NDArray[np.int64],
    clock: Mapping[str, float | Fraction],
    *,
    relative: bool = False,
) -> NDArray[np.float64]:
    """Convert an ordered series of integrator steps to physical times or lags."""
    if not len(steps):
        return np.empty(0, dtype=float)
    origin, dt, unit = _clock_scale(0.0 if relative else clock["origin_ps"], clock["dt_ps"])
    # Steps are ordered integer labels. In the usual case every
    # operand fits in a binary64 significand, so only the division rounds.
    largest = max(abs(int(steps[0])), abs(int(steps[-1])))
    if max(unit, dt, abs(origin) + largest * dt) <= 2**53:
        return np.asarray((origin + steps.astype(np.int64, copy=False) * dt) / unit, float)
    return np.fromiter(
        ((origin + int(s) * dt) / unit for s in steps), dtype=float, count=len(steps)
    )


def _gap_context(
    steps: NDArray[np.int64],
    index: int,
    clock: Mapping[str, float] | None,
    interval: int | None,
) -> str:
    """Locate a bad join without treating a sampling change as proof of data loss."""
    left, right = int(steps[index]), int(steps[index + 1])
    context = f"steps {left} -> {right} (gap {right - left})"
    if clock:
        context += f"; clock {step_time(left, clock)} -> {step_time(right, clock)} ps"
    if interval:
        context += f"; expected next step {left + interval}"
    if index + 2 < len(steps):
        context += f"; next observed gap {int(steps[index + 2]) - right} steps"
    return context


class IncompleteMSDBlockError(ValueError):
    """A valid XDR read retained too few frames for the requested MSD block."""

    def __init__(self, total: int, selected: int, width: int, seed: int | None):
        super().__init__(
            f"at least one complete MSD block required: retained {selected} of {total} "
            f"joined frames; block_frames={width}"
        )
        self.sampling = dict(
            joined_frames=total, retained_frames=selected, block_frames=width,
            complete_blocks=0, additional_retained_frames_required=width - selected,
        )
        if seed is not None:
            self.sampling["seed"] = seed


class TrajectoryContinuityError(ValueError):
    """A join failure safe to describe to the caller without source paths."""

    def __init__(self, reason: str, code: str, next_action: str):
        super().__init__(reason)
        self.code = code
        self.next_action = next_action


def endpoint_mismatch(reason: str, observed: int, expected: int) -> TrajectoryContinuityError:
    return TrajectoryContinuityError(
        f"{reason}; observed {observed}, expected {expected}",
        "md_trajectory_endpoint_mismatch",
        "Check the original first_step and expected_last_step against the ordered trajectory "
        "segments. Restore missing segments from that run; do not reset the clock or splice seeds.",
    )


def _step_discontinuity(reason: str) -> TrajectoryContinuityError:
    return TrajectoryContinuityError(
        reason, "md_trajectory_step_discontinuity",
        "Check save cadence and recover missing frames, or analyze contiguous ranges separately "
        "with their actual step bounds and original clock. Do not bridge the gap.",
    )


def validate_time_batch(
    times: NDArray[np.float64],
    steps: NDArray[np.int64],
    previous: float | None,
    last: int | None,
    max_interval: float | None,
    step_interval: int | None,
    clock: Mapping[str, float] | None,
    cadence: dict[str, float],
) -> None:
    from chem_compute_md.time_statistics import check_cadence, tick_indices

    t = check_step_clock(times, steps, last, clock, step_interval) if clock is not None else times
    if (previous is not None and times[0] <= previous) or np.any(np.diff(times) <= 0):
        raise ValueError("time reset or insufficient time precision in saved frames")
    observed_steps = steps if last is None else np.r_[last, steps]
    gaps = np.diff(observed_steps)
    if step_interval and np.any(gaps != step_interval):
        location = _gap_context(observed_steps, int(np.argmax(gaps != step_interval)), clock, step_interval)
        raise _step_discontinuity(f"missing saved frame or inconsistent integrator step: {location}")
    if max_interval is None:
        if clock is not None and len(gaps):
            uniform = cadence.setdefault("step_interval", int(gaps[0]))
            if np.any(gaps != uniform):
                location = _gap_context(observed_steps, int(np.argmax(gaps != uniform)), clock, int(uniform))
                raise _step_discontinuity(f"nonuniform time grid or missing saved frame: {location}")
        check_cadence(t, cadence, single=clock is None)
    else:
        # Validate the complete stream, including the discarded prefix.
        first = cadence.setdefault("first", float(t[0]))
        tick = cadence.get("tick_ps")
        if not tick or not 0 < tick <= max_interval or not np.isfinite(max_interval):
            raise ValueError("irregular sampling needs positive tick and gap bound")
        tick_indices(
            np.r_[cadence["previous"], t] if "previous" in cadence else t,
            first,
            tick,
            max_interval,
            single=clock is None,
        )
        cadence["previous"] = float(t[-1])


def validate_step_clock(spec: Mapping[str, float] | None) -> None:
    if spec is not None and (
        not np.isfinite([spec["dt_ps"], spec["origin_ps"]]).all()
        or spec["dt_ps"] <= 0
        or type(spec["max_step_gap"]) is not int
        or spec["max_step_gap"] < 1
        or ("first_step" in spec and type(spec["first_step"]) is not int)
    ):
        raise ValueError("step_clock needs a finite origin, positive dt and a positive integer gap")


def check_step_clock(
    times: NDArray[np.float64],
    steps: NDArray[np.int64],
    previous_step: int | None,
    clock: Mapping[str, float],
    step_interval: int | None = None,
) -> NDArray[np.float64]:
    """Check actual XDR step labels even when the save cadence changes."""
    steps = np.asarray(steps, dtype=np.int64)
    if previous_step is None and "first_step" in clock and steps[0] != clock["first_step"]:
        raise endpoint_mismatch(
            "XDR first integrator step differs from requested step", int(steps[0]), clock["first_step"]
        )
    observed = steps if previous_step is None else np.r_[previous_step, steps]
    spacing = np.diff(observed)
    outside = (spacing <= 0) | (spacing > clock["max_step_gap"])
    if np.any(outside):
        location = _gap_context(observed, int(np.argmax(outside)), clock, step_interval)
        raise _step_discontinuity(
            f"XDR integrator step clock: invalid or missing integrator step: {location}; "
            f"max_step_gap={clock['max_step_gap']}"
        )
    expected = analysis_times(steps, clock)
    # Compare against the actual stored value. A tolerance of several XDR
    # ULPs can otherwise admit an entirely different step at large origins.
    rounded = expected.astype(np.float32).astype(float)
    tolerance = min(1e-7, clock["dt_ps"] * 1e-5)
    mismatch = ~np.isfinite(rounded) | ~np.isfinite(times) | (np.abs(times - rounded) > tolerance)
    if np.any(mismatch):
        i = int(np.argmax(mismatch))
        raise TrajectoryContinuityError(
            f"XDR time disagrees with integrator step clock at step {steps[i]}: "
            f"stored {times[i]:.9g} ps, expected {expected[i]} ps",
            "md_trajectory_clock_mismatch",
            "Check dt_ps and origin_ps against the original run and verify the saved step and "
            "time labels. Do not shift timestamps or join segments with an unverified clock.",
        )
    return expected


def growing_blocks(
    path,
    atoms,
    chunk,
    interval,
    target,
    state,
    cursor,
    overlap=0,
    max_interval_ps=None,
    read_stats=None,
    frame_offset=0,
    prefix_digest=None,
    start_at=0,
    step_clock=None,
    previous_time=None,
    cadence=None,
):
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    p = Path(path)
    suffix = p.suffix.lower()
    cls = {".xtc": XTCFile, ".trr": TRRFile}.get(suffix)
    if cls is None:
        raise ValueError("require XTC/TRR")
    old = state.get("cursor", {})
    anchors = list(old.get("frame_anchors", []))
    anchor_spacing = old.get("anchor_spacing_frames", FRAME_ANCHOR_INTERVAL)
    index = frame_offset
    pos = old.get("bytes", start_at)
    limit = p.stat().st_size
    if pos > limit or pos < 0:
        raise ValueError("trajectory prefix truncated")
    digest = hashlib.sha256() if prefix_digest is None else prefix_digest
    # On a new segment there is no byte cursor. Include the join in the very
    # first batch so even a one-frame prefix establishes the save cadence.
    previous = old.get("time", previous_time)
    last = state.get("last_step")
    if cadence is None:
        cadence = {}
    size = min(chunk, max(1, 500000 // atoms))

    def checked_batch(frames):
        nonlocal previous, last
        xyz, times, steps, cells = zip(*frames, strict=True)
        batch = (
            np.asarray(xyz),
            np.asarray(times, dtype=np.float64),
            np.asarray(steps, dtype=np.int64),
            np.asarray(cells),
        )
        if not np.isfinite(batch[0]).all() or not np.isfinite(batch[3]).all():
            raise ValueError("nonfinite XDR coordinates or periodic cell")
        validate_time_batch(
            batch[1], batch[2], previous, last, max_interval_ps, interval, step_clock, cadence
        )
        previous, last = float(batch[1][-1]), int(batch[2][-1])
        return batch

    with p.open("rb") as raw, p.open("rb") as headers:
        if prefix_digest is None:
            advance_digest(raw, digest, pos)
            if read_stats is not None:
                read_stats["hashed_prefix_bytes"] += pos
        else:
            raw.seek(pos)
        if old and digest.hexdigest() != old["sha256"]:
            raise ValueError("trajectory prefix changed")
        with cls(str(p)) as stream:
            if stream.n_atoms != atoms:
                raise ValueError("atom count mismatch")
            for _ in range(overlap):
                end = xdr_record_end(headers, pos, suffix, limit - pos, atoms)
                if end is None:
                    raise ValueError("truncated restart overlap")
                if read_stats is not None:
                    read_stats["overlap_headers_skipped"] += 1
                pos = end
            stream._bytes_seek(pos)
            frames = []
            while pos < limit:
                end = xdr_record_end(headers, pos, suffix, limit - pos, atoms)
                if end is None:
                    break
                try:
                    frame = stream.read()
                except (EOFError, StopIteration, OSError) as exc:
                    raise ValueError(f"corrupt complete XDR record at byte {pos}") from exc
                if read_stats is not None:
                    read_stats["decoded_frames"] += 1
                if (
                    stream._bytes_tell() != end
                    or not getattr(frame, "hasx", True)
                    or not np.isfinite(frame.time)
                ):
                    raise ValueError("invalid XDR frame")
                if anchors and index % anchor_spacing == 0 and len(anchors) >= MAX_FRAME_ANCHORS:
                    anchor_spacing *= 2
                    anchors[1:] = [item for item in anchors[1:] if item[0] % anchor_spacing == 0]
                if not anchors or index % anchor_spacing == 0:
                    anchors.append([index, pos])
                index += 1
                pos = end
                frames.append((frame.x, frame.time, frame.step, frame.box))
                if len(frames) >= size:
                    yield checked_batch(frames)
                    frames = []
            if frames:
                yield checked_batch(frames)
        advance_digest(raw, digest, pos)
    if target is not None and (last != target or pos != limit):
        raise ValueError("incomplete production or pending tail")
    cursor.update(
        bytes=pos,
        time=previous,
        sha256=digest.hexdigest(),
        pending_bytes=limit - pos,
        frame_anchors=anchors,
        anchor_spacing_frames=anchor_spacing,
    )


def pair_counts(
    xyz: NDArray[np.float64],
    cell: NDArray[np.float64],
    carbon: Sequence[int],
    nitrogen: Sequence[int],
    edges: NDArray[np.float64],
    vectors: Any,
    *,
    per_frame: bool = False,
    same_group: bool = False,
    population: tuple[float, dict[str, Any], NDArray[np.float64] | None] | None = None,
    exchange: dict[str, Any] | None = None,
) -> NDArray[np.int64]:
    """Group frame pairs in bounded tiles, using the same MIC for both readers."""
    bins = len(edges) - 1
    hist = np.zeros((len(xyz), bins) if per_frame else bins, dtype=np.int64)
    choices = len(nitrogen) - int(same_group)
    pairs = len(carbon) * choices
    batch = max(1, 32768 // pairs)
    c, n = np.asarray(carbon), np.asarray(nitrogen)
    for start in range(0, len(xyz), batch):
        sl = slice(start, start + batch)
        if exchange is not None:
            membership = np.empty((len(xyz[sl]), choices), dtype=bool)
        if population is not None:
            cutoff, state, times = population
            occupancy = np.zeros((len(xyz[sl]), len(c)), dtype=np.int64)
        for first in range(0, pairs, 32768):
            ids = np.arange(first, min(first + 32768, pairs))
            i, j = np.divmod(ids, choices)
            if same_group:
                # Same ordered atom list: skip its diagonal, not the entire
                # first shell (distinct atoms can occupy the same site).
                j += j >= i
            diffs = xyz[sl, n[j]] - xyz[sl, c[i]]
            distances = np.linalg.norm(vectors(diffs, cell[sl]), axis=-1)
            if population is not None:
                inside = distances <= cutoff if cutoff == edges[-1] else distances < cutoff
                if exchange is not None:
                    membership[:, j] = inside
                # A tile can straddle a reference site. Count the zero-neighbor
                # sites as well, and finish the histogram only after all tiles.
                starts = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
                occupancy[:, i[starts]] += np.add.reduceat(inside, starts, axis=1, dtype=np.int64)
            if per_frame:
                region = np.searchsorted(edges, distances, side="right") - 1
                region[distances == edges[-1]] = bins - 1
                row, col = np.nonzero((region >= 0) & (region < bins))
                keys = row * bins + region[row, col]
                hist[sl] += np.bincount(keys, minlength=len(distances) * bins).reshape(-1, bins)
            else:
                hist += np.histogram(distances, edges)[0]
        if population is not None:
            from .bulk_rdf import observe_population

            observe_population(state, occupancy, carbon, None if times is None else times[sl])
            if exchange is not None and times is not None:
                from .stream_residence import observe_rdf_exchange

                observe_rdf_exchange(exchange, membership, times[sl], n)
    return hist


def observe(
    stats,
    options,
    xyz,
    cell,
    edges,
    project,
    vectors,
    bins,
    times=None,
    *,
    rdf_sites=None,
    orientation_times=None,
    bonded_pairs=None,
):
    pairs = options.get("orientation")
    if pairs:
        a, b = zip(*pairs, strict=True)
        z, _, _, normal, _, _ = project(xyz, cell, options["surface"], edges)
        v = vectors(xyz[:, b] - xyz[:, a], cell)
        if bonded_pairs is not None:
            bonded_pairs.apply(v, xyz, cell, vectors)
        lengths = np.linalg.norm(v, axis=2)
        if np.any(lengths == 0):
            raise ValueError("zero orientation vector")
        cos = np.einsum("faj,fj->fa", v, normal) / lengths
        from .orientation_profile import accumulate

        accumulate(stats, edges, z[:, a], cos, orientation_times)
    if "rdf_edges_nm" in options:
        sites = rdf_sites or (options["carbon"], options["nitrogen"], False)
        observe_rdf(stats, options, xyz, cell, sites, vectors, bins, times)


def observe_rdf(
    stats: dict[str, Any],
    options: dict[str, Any],
    xyz: NDArray[np.float64],
    cell: NDArray[np.float64],
    sites: tuple[list[int], list[int], bool],
    vectors: Any,
    bins: Any,
    times: NDArray[np.float64] | None = None,
) -> None:
    ref, neighbors, same = sites
    limit = 0.5 / np.linalg.norm(np.linalg.inv(cell), axis=1).max()
    r = bins(options["rdf_edges_nm"], limit, bulk_rdf=True)
    if r[0] != 0:
        raise ValueError("RDF must start at zero")
    cutoff = options.get("rdf_sites", {}).get("coordination_cutoff_nm")
    population = None
    if cutoff is not None:
        if cutoff not in r[1:]:
            raise ValueError("coordination_cutoff_nm must equal a positive RDF upper edge")
        population = (cutoff, stats.setdefault("coordination_population", {}), times)
    exchange = None
    if options.get("rdf_sites", {}).get("neighbor_exchange"):
        if len(ref) != 1 or population is None or times is None:
            raise ValueError("neighbor_exchange needs one RDF reference, a cutoff and timed XTC/TRR")
        exchange = stats.setdefault("neighbor_exchange", {})
    samples = pair_counts(
        xyz,
        cell,
        ref,
        neighbors,
        r,
        vectors,
        per_frame=times is not None,
        same_group=same,
        population=population,
        exchange=exchange,
    )
    hist = samples if times is None else samples.sum(axis=0)
    inverse_volume = 1 / np.linalg.det(cell)
    stats["hist"] = (np.asarray(stats.get("hist", 0)) + hist).tolist()
    stats["inverse_volume"] = stats.get("inverse_volume", 0) + float(np.sum(inverse_volume))
    if times is not None:
        integrate_rdf(stats.setdefault("rdf_elapsed", {}), times, samples, inverse_volume)


def integrate_rdf(
    state: dict[str, Any],
    times: NDArray[np.float64],
    counts: NDArray[np.int64],
    inverse_volume: NDArray[np.float64],
) -> None:
    observations = np.column_stack((counts, inverse_volume))
    integral = np.diff(times) @ observations[:-1]
    if state:
        integral += np.asarray(state["integral"])
        integral += (times[0] - state["last_time"]) * np.asarray(state["last"])
    state.update(
        integral=integral.tolist(), last_time=float(times[-1]), last=observations[-1].tolist()
    )


def elapsed_rdf_report(integral, duration, options):
    r = np.asarray(options["rdf_edges_nm"])
    nc, nn = len(options["carbon"]), len(options["nitrogen"])
    integral = np.asarray(integral)
    observed, inverse_volume = integral[:-1], integral[-1]
    expected = 4 * np.pi / 3 * np.diff(r**3) * nc * nn * inverse_volume
    return dict(
        edges_nm=r.tolist(),
        rdf=(observed / expected).tolist() if inverse_volume > 0 else None,
        coordination=(np.cumsum(observed) / (duration * nc)).tolist() if duration > 0 else None,
        weighting="Left-held pair counts divided by left-held ideal pair exposure from instantaneous inverse volume",
    )


def report(stats, options, result):
    if "count" in stats:
        result["orientation_cos_normal"] = [
            s / n if n else None for s, n in zip(stats["sum"], stats["count"], strict=True)
        ]
    if "hist" in stats:
        r = np.asarray(options["rdf_edges_nm"])
        hist = np.asarray(stats["hist"])
        nc = len(options["carbon"])
        ideal = (
            4 * np.pi / 3 * np.diff(r**3) * nc * len(options["nitrogen"]) * stats["inverse_volume"]
        )
        result["CN"] = dict(
            edges_nm=r.tolist(),
            rdf=(hist / ideal).tolist(),
            coordination=(hist.cumsum() / (result["frames"] * nc)).tolist(),
            normalization="full cell ideal gas",
        )


_Array = NDArray[np.float64]


def _msd_moment(
    state: dict[str, Any], name: str, shape: tuple[int, ...]
) -> _Array:
    # A JSON round trip can represent an all-zero M2 or covariance as integers.
    return np.asarray(state[name], dtype=float) if name in state else np.zeros(shape)


def _clocked_fit_support(
    times: _Array, fit: Sequence[float]
) -> tuple[NDArray[np.bool_], str | None]:
    from chem_compute_md.msd_fit import inclusive_lag_bounds

    low, high = inclusive_lag_bounds(*fit)
    mask = (low <= times) & (times <= high)
    if fit[1] > inclusive_lag_bounds(0, times[-1])[1]:
        return mask, "fit_window_exceeds_measured_lags"
    if mask.sum() < 3:
        return mask, "fewer_than_three_measured_lags"
    return mask, None


def _fit_mask(
    times: NDArray[np.float64], dt: float, fit: Sequence[float], *, verified: bool
) -> NDArray[np.bool_]:
    if verified:
        mask, reason = _clocked_fit_support(times, fit)
        if reason:
            raise ValueError(f"MSD fit_ps: {reason}")
        return mask
    # Preserve the raw XDR rounding allowance only on unclocked traces.
    tolerance = dt * 1e-6
    low, high, last = fit[0] - tolerance, fit[1] + tolerance, times[-1] + tolerance
    mask = (low <= times) & (times <= high)
    if mask.sum() < 3 or fit[1] > last:
        raise ValueError(
            "MSD fit_ps requires three sampled lags within the available lag grid; "
            "supply a verified step_clock for rounded timestamps"
        )
    return mask


def observe_msd(
    state: dict[str, Any],
    coords: _Array,
    cell: _Array,
    time: _Array,
    width: int,
    lag_count: int,
    unwrap: Callable[[_Array, _Array], tuple[_Array, _Array]],
    *,
    direction: dict[str, Any] | None = None,
    verified_lags: _Array | None = None,
) -> None:
    """Use only origin pairs inside a complete frame block."""
    if not np.isfinite(coords).all():
        raise ValueError("nonfinite MSD coordinates or drift reference")
    state.setdefault("first_time", float(time[0]))
    checked_time = np.r_[state["last_time"], time] if "last_time" in state else time
    spacing = np.diff(checked_time)
    if len(spacing):
        # The reader validates the complete raw grid before stride and discard.
        dt = state.setdefault("dt", float(spacing[0]))
        if dt <= 0 or np.any(spacing <= 0):
            raise ValueError("block MSD requires uniformly spaced selected frames")
    state["last_time"] = float(time[-1])
    if state.get("pending_time"):
        coords = np.concatenate((state["pending_xyz"], coords))
        cell = np.concatenate((state["pending_cell"], cell))
        time = np.r_[state["pending_time"], time]
    else:
        coords, cell, time = np.asarray(coords), np.asarray(cell), np.asarray(time)
    complete = len(time) // width
    mean = _msd_moment(state, "mean", (2, lag_count))
    m2 = _msd_moment(state, "m2", mean.shape)
    block_count = state.get("blocks", 0)
    adjacent = state.get("adjacent", {})
    flagged = state.get("flagged_intervals", 0)
    max_ratio = state.get("max_image_ratio", 0.0)
    mobile = coords.shape[-2]
    if direction is not None:
        directional = state.setdefault("directional", {})
        mobile -= len(direction.get("drift_atoms", []))
        state["mobile_atoms"] = mobile
        directional_mean = _msd_moment(directional, "mean", (2, 3, lag_count))
        directional_m2 = _msd_moment(directional, "m2", directional_mean.shape)
        fit = direction.get("fit_ps")
        if fit is not None and "dt" in state:
            indices = np.arange(1, lag_count + 1)
            # An unusable regression window does not invalidate a clocked path.
            # Unclocked support stays strict: rounding may change it on replay.
            if verified_lags is not None:
                fit_lags, reason = _clocked_fit_support(verified_lags, fit)
                if reason:
                    fit = None
            else:
                fit_lags = _fit_mask(indices * state["dt"], state["dt"], fit, verified=False)
            if "fit_indices" in directional and (
                fit is None or not np.array_equal(indices[fit_lags], directional["fit_indices"])
            ):
                raise ValueError("MSD fit lag support changed; replay from the first segment")
        if fit is not None and "dt" in state:
            # Accumulate per-frame slopes. Convert once when the whole
            # selected span is known, never mixing units across checkpoints.
            centered = indices[fit_lags] - indices[fit_lags].mean()
            slope_weights = centered / (centered @ centered)
            slope_mean = _msd_moment(directional, "slope_mean", (2, 3))
            slope_m2 = _msd_moment(directional, "slope_m2", slope_mean.shape)
            slope_adjacent = directional.get("slope_adjacent", {})
    for block in range(complete):
        block_slice = slice(block * width, (block + 1) * width)
        box = cell[block_slice]
        if "image_path" in state:
            from chem_compute_md.msd_images import block_paths

            nonaffine, lab = block_paths(coords[block_slice], box)
        else:
            nonaffine, lab = unwrap(coords[block_slice], box)
            half_height = 0.5 / np.linalg.norm(np.linalg.inv(box[1:]), axis=1).max(axis=1)
            ratio = np.linalg.norm(np.diff(nonaffine, axis=0), axis=2) / half_height[:, None]
            flagged += int(np.any(ratio >= 0.9, axis=1).sum())
            max_ratio = max(max_ratio, float(ratio.max()))
        values = np.asarray(
            [
                [
                    np.mean(np.sum((series[lag:, :mobile] - series[:-lag, :mobile]) ** 2, axis=2))
                    for lag in range(1, lag_count + 1)
                ]
                for series in (lab, nonaffine)
            ]
        )
        block_count += 1
        change = values - mean
        mean += change / block_count
        m2 += change * (values - mean)
        _observe_adjacent_msd(adjacent, values[:, -1])
        if direction is not None:
            # A resumed legacy prefix has no plane evidence. Never describe it
            # using only later origins.
            if block_count == 1:
                directional["origin_plane"] = {}
            components = _directional_msd(
                lab, nonaffine, box, lag_count, mobile, directional.get("origin_plane")
            )
            change = components - directional_mean
            directional_mean += change / block_count
            directional_m2 += change * (components - directional_mean)
            if fit is not None:
                slopes = components[..., fit_lags] @ slope_weights
                change = slopes - slope_mean
                slope_mean += change / block_count
                slope_m2 += change * (slopes - slope_mean)
                _observe_adjacent_msd(slope_adjacent, slopes)
    if direction is not None:
        directional.update(mean=directional_mean.tolist(), m2=directional_m2.tolist())
        if fit is not None and "dt" in state:
            directional.update(
                fit_indices=indices[fit_lags].tolist(),
                slope_mean=slope_mean.tolist(),
                slope_m2=slope_m2.tolist(),
                slope_adjacent=slope_adjacent,
            )
    remaining = slice(complete * width, None)
    state.update(
        mean=mean.tolist(),
        m2=m2.tolist(),
        blocks=block_count,
        pending_xyz=coords[remaining].tolist(),
        pending_cell=cell[remaining].tolist(),
        pending_time=time[remaining].tolist(),
        adjacent=adjacent,
        flagged_intervals=flagged,
        max_image_ratio=max_ratio,
    )


def _directional_msd(
    lab: _Array, nonaffine: _Array, box: _Array, lag_count: int, mobile: int,
    plane: dict[str, Any] | None,
) -> _Array:
    normal = np.cross(box[:, 0], box[:, 1])
    area = np.linalg.norm(normal, axis=1)
    normal /= area[:, None]
    if plane is not None:
        # The last frame is never a positive-lag origin. Squared projection
        # is sign invariant; compare axes, not directed surface normals.
        axis = plane.setdefault("first_normal_xyz", normal[0].tolist())
        lo, hi = plane.get("area_range_nm2", (area[0], area[0]))
        plane.update(
            area_range_nm2=[float(min(lo, area[:-1].min())), float(max(hi, area[:-1].max()))],
            fixed_axis=plane.get("fixed_axis", True)
            and bool(np.allclose(np.cross(normal[:-1], axis), 0, atol=1e-12)),
        )
    components = np.empty((2, 3, lag_count))
    for i, series in enumerate((lab, nonaffine)):
        if series.shape[1] > mobile:
            series = series[:, :mobile] - series[:, mobile:].mean(axis=1, keepdims=True)
        for lag in range(1, lag_count + 1):
            delta = series[lag:] - series[:-lag]
            total = np.sum(delta**2, axis=-1).mean()
            perpendicular = np.mean(np.einsum("faj,fj->fa", delta, normal[:-lag]) ** 2)
            components[i, :, lag - 1] = max(0, total - perpendicular), perpendicular, total
    return components


def _observe_adjacent_msd(state: dict[str, Any], current: _Array) -> None:
    last = state.get("last")
    if last is not None:
        pair = np.stack((last, current))
        mean = _msd_moment(state, "mean", pair.shape)
        m2 = _msd_moment(state, "m2", pair.shape)
        covariance = _msd_moment(state, "covariance", current.shape)
        count = state.get("count", 0) + 1
        delta = pair - mean
        mean += delta / count
        m2 += delta * (pair - mean)
        covariance += delta[0] * (pair[1] - mean[1])
        state.update(
            count=count, mean=mean.tolist(), m2=m2.tolist(), covariance=covariance.tolist()
        )
    state["last"] = current.tolist()


def _msd_correlation(adjacent: dict[str, Any]) -> list[Any]:
    last = np.asarray(adjacent["last"])
    result = np.full(last.shape, None)
    if adjacent.get("count", 0) >= 8:
        scale = np.sqrt(np.maximum(np.prod(adjacent["m2"], axis=0), 0))
        supported = scale > 0
        result[supported] = np.clip(
            np.asarray(adjacent["covariance"])[supported] / scale[supported], -1, 1
        )
    return list(result.tolist())


def _directional_report(
    state: dict[str, Any],
    count: int,
    direction: dict[str, Any],
    mobile: int,
    origins: NDArray[np.int64],
    lag_ps: _Array,
    *,
    verified: bool,
) -> dict[str, Any]:
    mean = np.asarray(state["mean"])
    sem = np.sqrt(np.maximum(state["m2"], 0) / (count * (count - 1))) if count > 1 else None
    rows: dict[str, Any] = {}
    slopes = state.get("slope_mean")
    fit_lags = None
    if slopes is None and verified and "fit_ps" in direction:
        requested = direction["fit_ps"]
        mask, reason = _clocked_fit_support(lag_ps, requested)
        if reason:
            rows["fit_unavailable"] = dict(
                status="unavailable", reason=reason,
                requested_fit_ps=requested, measured_lag_ps=lag_ps[mask].tolist(),
            )
    if slopes is not None:
        from scipy.stats import t

        indices = np.arange(1, len(origins) + 1)
        dt = float(lag_ps[0])
        mask = _fit_mask(lag_ps, dt, direction["fit_ps"], verified=verified)
        if not np.array_equal(indices[mask], state["fit_indices"]):
            raise ValueError(
                "rounded times change MSD fit lag support; supply a verified step_clock"
            )
        fit_lags = lag_ps[mask].tolist()
        slopes = np.asarray(slopes) / dt
        slope_ci = None
        if count > 1:
            radius = np.sqrt(np.maximum(state["slope_m2"], 0) / (count * (count - 1))) * t.ppf(
                0.975, count - 1
            )
            radius /= dt
            slope_ci = np.stack((slopes - radius, slopes + radius), axis=-1)
        correlation = _msd_correlation(state["slope_adjacent"])
    for i, system in enumerate(("lab", "nonaffine")):
        rows[system] = {}
        for j, (component, dimensions) in enumerate((("parallel", 2), ("normal", 1), ("total", 3))):
            row = rows[system][component] = dict(
                msd_nm2=mean[i, j].tolist(),
                block_sem_nm2=sem[i, j].tolist() if sem is not None else None,
            )
            if slopes is not None:
                slope = float(slopes[i, j])
                # 1 nm²/ps = 0.01 cm²/s. A negative slope stays a diagnostic.
                factor = 0.01 / (2 * dimensions)
                row["fit"] = dict(
                    slope_nm2_ps=slope,
                    slope_ci95_nm2_ps=slope_ci[i, j].tolist() if slope_ci is not None else None,
                    candidate_diffusion_cm2_s=slope * factor if slope > 0 else None,
                    candidate_ci95_cm2_s=(slope_ci[i, j] * factor).tolist()
                    if slope_ci is not None and slope_ci[i, j, 0] > 0
                    else None,
                    adjacent_block_slope_correlation=correlation[i][j],
                    status="descriptive" if slope > 0 else "nonpositive_slope",
                )
    return dict(
        **rows,
        drift_reference_atom_indices=direction.get("drift_atoms", []),
        origin_atom_pairs_per_block=(origins * mobile).tolist(),
        fit_lag_ps=fit_lags,
        origin_plane=state.get("origin_plane"),
        plane="Origin frame a cross b; parallel and normal squared displacement sum to total",
        uncertainty="Student t across complete blocks; overlapping origins within a block do not provide independent slopes",
    )


def report_msd(
    state: dict[str, Any],
    width: int,
    lag_count: int,
    *,
    direction: dict[str, Any] | None = None,
    verified_lags: _Array | None = None,
) -> dict[str, Any]:
    mean = np.asarray(state["mean"])
    count = state["blocks"]
    sem = (
        np.sqrt(np.maximum(np.asarray(state["m2"]), 0) / (count * (count - 1)))
        if count > 1
        else None
    )
    lags = np.arange(1, lag_count + 1)
    lag_ps = verified_lags
    if lag_ps is None:
        samples = count * width + len(state["pending_time"])
        lag_ps = lags * ((state["last_time"] - state["first_time"]) / (samples - 1))
    adjacent = state["adjacent"]
    pairs = adjacent.get("count", 0)
    correlation = _msd_correlation(adjacent)
    return dict(
        lag_ps=lag_ps.tolist(),
        origins_per_block=(width - lags).tolist(),
        lab_msd_nm2=mean[0].tolist(),
        nonaffine_msd_nm2=mean[1].tolist(),
        lab_block_sem_nm2=sem[0].tolist() if sem is not None else None,
        nonaffine_block_sem_nm2=sem[1].tolist() if sem is not None else None,
        completed_blocks=count,
        diffusion_status="unassessed",
        image_sampling=dict(
            flagged_intervals=state["flagged_intervals"],
            max_displacement_over_half_min_height=state["max_image_ratio"],
            threshold=0.9,
            scope=(
                "All saved intervals after discard, including between blocks and pending frames; "
                "wrapped coordinates can conceal extra crossings"
                if "image_path" in state else
                "Within blocks; wrapped coordinates can conceal extra crossings"
            ),
            **({"before_stride": state["image_stride"]} if "image_path" in state else {}),
        ),
        adjacent_block_dependence=dict(
            lag_ps=float(lag_ps[-1]),
            pairs=pairs,
            lab=correlation[0],
            nonaffine=correlation[1],
            interpretation="Descriptive adjacent-block correlation at the longest lag; null for fewer than eight pairs or a constant series",
        ),
        uncertainty="SEM across complete disjoint origin blocks, conditional on block independence",
        **(
            {
                "directional": _directional_report(
                    state["directional"],
                    count,
                    direction,
                    state["mobile_atoms"],
                    width - lags,
                    lag_ps,
                    verified=verified_lags is not None,
                )
            }
            if direction is not None
            else {}
        ),
    )
