"""Growing XDR input and mergeable observables."""

import hashlib
import struct
from collections.abc import Mapping
from pathlib import Path

import numpy as np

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


def xdr_record_end(raw, pos, suffix, remaining, atoms):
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
        if natoms != atoms:
            raise ValueError(f"TRR atom count changed at byte {pos}")
        if (
            precision not in (4, 8)
            or box != 9 * precision
            or ir
            or energy
            or topology
            or sym
            or coords != 3 * atoms * precision
            or any(value not in (0, box) for value in (virial, pressure))
            or any(value not in (0, coords) for value in (vel, force))
        ):
            raise ValueError(f"invalid TRR coordinate record at byte {pos}")
        size = 76 + 2 * precision + box + virial + pressure + coords + vel + force
    return pos + size if size <= remaining else None


def check_trr_records(path, atoms, *, first_only=False, allow_partial=False):
    """Check coordinate presence before handing a TRR to a coordinate-only reader.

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
                end = xdr_record_end(raw, pos, ".trr", limit - pos, atoms)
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


def _validate_time_batch(times, steps, previous, last, dt, max_interval, step_interval):
    observed_times = times if previous is None else np.r_[previous, times]
    delta = np.diff(observed_times)
    if len(delta):
        if dt is None:
            dt = float(delta[0])
        tolerance = np.maximum(1e-7, 2 * np.spacing(np.abs(observed_times[1:]).astype(np.float32)))
        allowed = (
            delta <= max_interval + tolerance
            if max_interval is not None
            else np.isclose(delta, dt, atol=tolerance)
        )
        if np.any(delta <= 0) or not np.all(allowed):
            raise ValueError("time gap in growing trajectory")
        observed_steps = steps if last is None else np.r_[last, steps]
        if step_interval and np.any(np.diff(observed_steps) != step_interval):
            raise ValueError("step gap in growing trajectory")
    return float(times[-1]), int(steps[-1]), dt


def validate_step_clock(spec: Mapping[str, float] | None) -> None:
    if spec is not None and (
        not np.isfinite([spec["dt_ps"], spec["origin_ps"]]).all()
        or spec["dt_ps"] <= 0
        or type(spec["max_step_gap"]) is not int
        or spec["max_step_gap"] < 1
        or ("first_step" in spec and type(spec["first_step"]) is not int)
    ):
        raise ValueError("step_clock needs a finite origin, positive dt and a positive integer gap")


def check_step_clock(times, steps, previous_step, clock):
    """Check actual XDR step labels even when the save cadence changes."""
    steps = np.asarray(steps, dtype=np.int64)
    if previous_step is None and "first_step" in clock and steps[0] != clock["first_step"]:
        raise ValueError(
            f"XDR first integrator step differs from requested step {clock['first_step']}"
        )
    expected = clock["origin_ps"] + steps * clock["dt_ps"]
    tolerance = np.maximum(1e-7, 2 * np.spacing(np.abs(times).astype(np.float32)))
    if not np.isfinite(expected).all() or np.any(np.abs(times - expected) > tolerance):
        raise ValueError("XDR time disagrees with integrator step clock")
    steps = steps if previous_step is None else np.r_[previous_step, steps]
    spacing = np.diff(steps)
    if np.any((spacing <= 0) | (spacing > clock["max_step_gap"])):
        raise ValueError("invalid or missing integrator step on variable save cadence")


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
    dt, last = state.get("interval"), state.get("last_step")
    size = min(chunk, max(1, 500000 // atoms))

    def checked_batch(frames):
        nonlocal previous, last, dt
        batch = tuple(map(np.asarray, zip(*frames, strict=True)))
        if not np.isfinite(batch[0]).all() or not np.isfinite(batch[3]).all():
            raise ValueError("nonfinite XDR coordinates or periodic cell")
        if step_clock is not None:
            check_step_clock(batch[1], batch[2], last, step_clock)
        previous, last, dt = _validate_time_batch(
            batch[1],
            batch[2],
            previous,
            last,
            dt,
            max_interval_ps,
            interval,
        )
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


def pair_counts(xyz, cell, carbon, nitrogen, edges, vectors, *, per_frame=False):
    """Group frame pairs in bounded tiles, using the same MIC for both readers."""
    bins = len(edges) - 1
    hist = np.zeros((len(xyz), bins) if per_frame else bins, dtype=np.int64)
    pairs = len(carbon) * len(nitrogen)
    batch = max(1, 32768 // pairs)
    c, n = np.asarray(carbon), np.asarray(nitrogen)
    for start in range(0, len(xyz), batch):
        sl = slice(start, start + batch)
        for first in range(0, pairs, 32768):
            ids = np.arange(first, min(first + 32768, pairs))
            diffs = xyz[sl, n[ids % len(n)]] - xyz[sl, c[ids // len(n)]]
            distances = np.linalg.norm(vectors(diffs, cell[sl]), axis=-1)
            if per_frame:
                region = np.searchsorted(edges, distances, side="right") - 1
                region[distances == edges[-1]] = bins - 1
                row, col = np.nonzero((region >= 0) & (region < bins))
                keys = row * bins + region[row, col]
                hist[sl] += np.bincount(keys, minlength=len(distances) * bins).reshape(-1, bins)
            else:
                hist += np.histogram(distances, edges)[0]
    return hist


def observe(stats, options, xyz, cell, edges, project, vectors, bins, times=None):
    pairs = options.get("orientation")
    if pairs:
        a, b = zip(*pairs, strict=True)
        z, _, _, normal, _, _ = project(xyz, cell, options["surface"], edges)
        v = vectors(xyz[:, b] - xyz[:, a], cell)
        lengths = np.linalg.norm(v, axis=2)
        if np.any(lengths == 0):
            raise ValueError("zero orientation vector")
        cos = np.einsum("faj,fj->fa", v, normal) / lengths
        for name, weights in (("count", None), ("sum", cos)):
            stats[name] = (
                np.asarray(stats.get(name, 0)) + np.histogram(z[:, a], edges, weights=weights)[0]
            ).tolist()
    if "rdf_edges_nm" in options:
        r = bins(options["rdf_edges_nm"], 0.5 / np.linalg.norm(np.linalg.inv(cell), axis=1).max())
        if r[0] != 0:
            raise ValueError("RDF must start at zero")
        samples = pair_counts(
            xyz,
            cell,
            options["carbon"],
            options["nitrogen"],
            r,
            vectors,
            per_frame=times is not None,
        )
        hist = samples if times is None else samples.sum(axis=0)
        inverse_volume = 1 / np.linalg.det(cell)
        stats["hist"] = (np.asarray(stats.get("hist", 0)) + hist).tolist()
        stats["inverse_volume"] = stats.get("inverse_volume", 0) + float(np.sum(inverse_volume))
        if times is not None:
            integrate_rdf(stats.setdefault("rdf_elapsed", {}), times, samples, inverse_volume)


def integrate_rdf(state, times, counts, inverse_volume):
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


def _msd_moment(state, name, shape):
    # A JSON round trip can represent an all-zero M2 or covariance as integers.
    return np.asarray(state[name], dtype=float) if name in state else np.zeros(shape)


def observe_msd(state, coords, cell, time, width, lag_count, unwrap, *, direction=None):
    """Use only origin pairs inside a complete frame block."""
    if not np.isfinite(coords).all():
        raise ValueError("nonfinite MSD coordinates or drift reference")
    checked_time = np.r_[state["last_time"], time] if "last_time" in state else time
    spacing = np.diff(checked_time)
    if len(spacing):
        dt = state.setdefault("dt", float(spacing[0]))
        tolerance = max(1e-7, 2 * float(np.spacing(np.float32(np.abs(checked_time).max()))))
        if (
            dt <= tolerance
            or np.any(spacing <= 0)
            or not np.allclose(spacing, dt, rtol=1e-5, atol=tolerance)
        ):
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
    mobile = coords.shape[1]
    if direction is not None:
        directional = state.setdefault("directional", {})
        mobile -= len(direction.get("drift_atoms", []))
        state["mobile_atoms"] = mobile
        directional_mean = _msd_moment(directional, "mean", (2, 3, lag_count))
        directional_m2 = _msd_moment(directional, "m2", directional_mean.shape)
        fit = direction.get("fit_ps")
        if fit is not None and "dt" in state:
            times = state["dt"] * np.arange(1, lag_count + 1)
            tolerance = state["dt"] * 1e-6
            fit_lags = (fit[0] - tolerance <= times) & (times <= fit[1] + tolerance)
            if fit_lags.sum() < 3 or fit[1] > times[-1] + tolerance:
                raise ValueError(
                    "MSD fit_ps requires three sampled lags within the available lag grid"
                )
            centered = times[fit_lags] - times[fit_lags].mean()
            slope_weights = centered / (centered @ centered)
            slope_mean = _msd_moment(directional, "slope_mean", (2, 3))
            slope_m2 = _msd_moment(directional, "slope_m2", slope_mean.shape)
            slope_adjacent = directional.get("slope_adjacent", {})
    for block in range(complete):
        block_slice = slice(block * width, (block + 1) * width)
        box = cell[block_slice]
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
            components = _directional_msd(lab, nonaffine, box, lag_count, mobile)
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
                fit_lags=times[fit_lags].tolist(),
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


def _directional_msd(lab, nonaffine, box, lag_count, mobile):
    normal = np.cross(box[:, 0], box[:, 1])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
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


def _observe_adjacent_msd(state, current):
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


def _msd_correlation(adjacent):
    last = np.asarray(adjacent["last"])
    result = np.full(last.shape, None)
    if adjacent.get("count", 0) >= 8:
        scale = np.sqrt(np.maximum(np.prod(adjacent["m2"], axis=0), 0))
        supported = scale > 0
        result[supported] = np.clip(
            np.asarray(adjacent["covariance"])[supported] / scale[supported], -1, 1
        )
    return result.tolist()


def _directional_report(state, count, direction, mobile, origins):
    mean = np.asarray(state["mean"])
    sem = np.sqrt(np.maximum(state["m2"], 0) / (count * (count - 1))) if count > 1 else None
    rows = {}
    slopes = state.get("slope_mean")
    if slopes is not None:
        from scipy.stats import t

        slopes = np.asarray(slopes)
        slope_ci = None
        if count > 1:
            radius = np.sqrt(np.maximum(state["slope_m2"], 0) / (count * (count - 1))) * t.ppf(
                0.975, count - 1
            )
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
        fit_lag_ps=state.get("fit_lags"),
        plane="Origin frame a cross b; parallel and normal squared displacement sum to total",
        uncertainty="Student t across complete blocks; overlapping origins within a block do not provide independent slopes",
    )


def report_msd(state, width, lag_count, *, direction=None):
    mean = np.asarray(state["mean"])
    count = state["blocks"]
    sem = (
        np.sqrt(np.maximum(np.asarray(state["m2"]), 0) / (count * (count - 1)))
        if count > 1
        else None
    )
    lags = np.arange(1, lag_count + 1)
    adjacent = state["adjacent"]
    pairs = adjacent.get("count", 0)
    correlation = _msd_correlation(adjacent)
    return dict(
        lag_ps=(lags * state["dt"]).tolist(),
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
            scope="Within blocks; wrapped coordinates can conceal extra crossings",
        ),
        adjacent_block_dependence=dict(
            lag_ps=float(lag_count * state["dt"]),
            pairs=pairs,
            lab=correlation[0],
            nonaffine=correlation[1],
            interpretation="Descriptive adjacent-block correlation at the longest lag; null for fewer than eight pairs or a constant series",
        ),
        uncertainty="SEM across complete disjoint origin blocks, conditional on block independence",
        **(
            {
                "directional": _directional_report(
                    state["directional"], count, direction, state["mobile_atoms"], width - lags
                )
            }
            if direction is not None
            else {}
        ),
    )
