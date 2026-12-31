"""Unit-explicit conversion of PLUMED scalar records and periodic ASE frames."""

import hashlib
import json
import math
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from chem_compute_md.lammps_images import VERSION as IMAGE_VERSION
from chem_compute_md.lammps_images import ImageColumns, box_origin_nm
from chem_compute_md.time_statistics import check_cadence, decimal_time_ps
from chem_compute_md.trajectory_state import json_state_numbers

COLVAR_CACHE_ROWS = 100_000


def _colvar_segment(spec, path, columns):
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("COLVAR exceeds 32 MiB")
    data = path.read_bytes()
    fields = None
    indices = []
    rows = []
    unit = spec["time_unit"]
    for line in data.decode().splitlines():
        words = line.split()
        if words[:2] == ["#!", "FIELDS"]:
            if (fields and fields != words[2:]) or len(set(words[2:])) != len(words[2:]):
                raise ValueError("invalid or changing COLVAR header")
            fields = words[2:]
            if any(key not in fields for key in columns):
                raise ValueError("COLVAR header does not declare all requested columns")
            indices = [fields.index(key) for key in columns]
        elif words and not words[0].startswith("#"):
            if not fields or len(words) != len(fields):
                raise ValueError("missing COLVAR header or incomplete record")
            time = decimal_time_ps(words[indices[0]], unit)
            rows.append([time, *(float(words[i]) for i in indices[1:])])
    if len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("invalid COLVAR values")
    data_matrix = np.array(rows)
    t = data_matrix[:, 0]
    if np.any(np.diff(t) <= 0):
        raise ValueError("time reset or uneven COLVAR sampling")
    return data_matrix, hashlib.sha256(data).hexdigest()


def _time_limits(request, first, last, name, dtype):
    lo, hi = request
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("invalid requested time range")
    if first > dtype(lo) or last < dtype(hi):
        raise ValueError(
            f"{name} covers [{first:g}, {last:g}] ps, outside requested time range "
            f"[{lo:g}, {hi:g}] ps"
        )


def colvar_data(spec, time_range_ps=None, period=None, cache=None):
    if spec["bias"].split(".")[-1] != "rbias":
        raise ValueError("need rbias = V-c(t), not instantaneous bias")
    data, identity = _colvar_series(
        spec, time_range_ps, bias=spec["bias"], period=period, cache=cache
    )
    _attach_colvar_sampling(data, identity, period, cache)
    w = data[:, 2] * {"kJ/mol": 1.0, "kcal/mol": 4.184}[spec["energy_unit"]]
    return dict(samples=data[:, 1].tolist(), rbias_kj_mol=w.tolist()), identity


def _same_cv(a: NDArray[np.float64], b: NDArray[np.float64], width: float | None) -> bool:
    if width is None:
        return bool(np.array_equal(a, b))
    delta = a - b
    delta -= width * np.rint(delta / width)
    return bool(np.all(np.abs(delta) <= width * 1e-9))


def _same_colvar_records(a, b, period):
    periods = period if isinstance(period, tuple) else (period,)
    for column, width in enumerate(periods, 1):
        if not _same_cv(a[:, column], b[:, column], width):
            return False
    return np.array_equal(a[:, 0], b[:, 0]) and np.array_equal(
        a[:, len(periods) + 1 :], b[:, len(periods) + 1 :]
    )


def _colvar_overlap(parts, segment, period):
    """Compare only the retained suffix that the restart claims to reproduce."""
    suffix = []
    start = segment[0, 0]
    for prior in reversed(parts):
        if prior[-1, 0] < start:
            break
        suffix.append(prior[np.searchsorted(prior[:, 0], start) :])
    offset = 0
    for prior in reversed(suffix):
        stop = offset + len(prior)
        if stop >= len(segment) or not _same_colvar_records(prior, segment[offset:stop], period):
            raise ValueError("conflicting or redundant COLVAR restart")
        offset = stop
    return offset


def _segment_identity(path):
    stat = path.stat()
    return [
        str(path.resolve()),
        *map(
            str,
            (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            ),
        ),
    ]


def _cached_colvar_segment(spec, path, columns, cache, identity):
    key = json.dumps([identity[0], columns, spec["time_unit"], "decimal_ps.v2"])
    entry = cache["previous"].get(key)
    reused = entry is not None and entry["identity"] == identity
    if reused:
        data, digest = np.asarray(entry["rows"], float), entry["sha256"]
    else:
        data, digest = _colvar_segment(spec, path, columns)
    if cache["remaining"] >= 0 and key not in cache["entries"]:
        cache["remaining"] -= len(data)
        if cache["remaining"] < 0:
            cache["entries"].clear()
        else:
            cache["entries"][key] = (
                entry
                if reused
                else dict(identity=identity, rows=json_state_numbers(data.tolist()), sha256=digest)
            )
    return data, digest, reused


def _colvar_series(spec, time_range_ps, bias=None, period=None, cache=None):
    paths = [Path(spec["path"]), *map(Path, spec.get("continuations", []))]
    identities = [_segment_identity(path) for path in paths]
    if sum(p.stat().st_size for p in paths) > 32 * 1024**2:
        raise ValueError("combined COLVAR exceeds 32 MiB")
    parts = []
    hashes = {}
    removed = 0
    reused = 0
    cvs = spec["cv"] if isinstance(spec["cv"], list) else [spec["cv"]]
    columns = ["time", *cvs, *([bias] if bias else [])]
    if len(set(columns)) != len(columns):
        raise ValueError("COLVAR time, CV and bias columns must be distinct")
    for path, identity in zip(paths, identities, strict=True):
        if cache is None:
            segment, digest = _colvar_segment(spec, path, columns)
        else:
            segment, digest, hit = _cached_colvar_segment(spec, path, columns, cache, identity)
            reused += int(hit)
        if digest in hashes:
            raise ValueError("reused COLVAR segment")
        hashes[digest] = None
        if parts and segment[0, 0] <= parts[-1][-1, 0]:
            overlap = _colvar_overlap(parts, segment, period)
            segment = segment[overlap:]
            removed += overlap
        parts.append(segment)
    for path, identity in zip(paths, identities, strict=True):
        if identity != _segment_identity(path):
            raise ValueError(f"COLVAR changed during read: {path.name}")
    data = np.concatenate(parts)
    t = data[:, 0]
    # Check the pre-trim clock, including cached segments and every seam.
    try:
        check_cadence(t, {})
    except ValueError as exc:
        raise ValueError(f"gap in COLVAR restart or uneven COLVAR sampling: {exc}") from exc
    if time_range_ps is not None:
        # A decimal boundary converted from fs or ns can round to the
        # adjacent float in ps. Apply the same allowance to coverage and
        # selection, never enough to include an extra sampling interval.
        lo, hi = time_range_ps
        dt = t[1] - t[0]
        left = min(2 * math.ulp(lo), dt / 8)
        right = min(2 * math.ulp(hi), dt / 8)
        _time_limits(time_range_ps, t[0] - left, t[-1] + right, "COLVAR", float)
        keep = (t >= lo - left) & (t <= hi + right)
        if keep.sum() < 2:
            raise ValueError("insufficient equilibrated samples")
        data = data[keep]
        t = data[:, 0]
    return data, dict(
        sha256=next(iter(hashes))
        if len(hashes) == 1
        else hashlib.sha256("".join(hashes).encode()).hexdigest(),
        segment_sha256=list(hashes),
        duplicates_removed=removed,
        cv=spec["cv"],
        cv_unit=spec.get("cv_unit"),
        time_unit=spec["time_unit"],
        time_range_ps=[float(t[0]), float(t[-1])],
        samples=len(t),
        **({"reused_segments": reused} if cache is not None else {}),
    )


def _colvar_sampling(times, values, digest, period):
    from chem_compute_md.sampling_diagnostics import MAX_ROWS, sampling_diagnostics

    if len(times) > MAX_ROWS:
        return dict(effective_samples=None, sampling_status="raw_statistics_limit_exceeded")
    if period:
        angle = 2 * np.pi * (values % period) / period
        trace = np.column_stack((times, np.sin(angle), np.cos(angle)))
        legends = {0: "cv_sine", 1: "cv_cosine"}
    else:
        trace = np.column_stack((times, values))
        legends = {0: "cv"}
    diagnostic = sampling_diagnostics(
        trace.tolist(),
        sample_count=len(times),
        source_sha256=digest,
        metadata={"xaxis": "Time (ps)", "yaxis": "Collective variable"},
        legends=legends,
    )
    estimates = [
        item["effective_sample_count"]
        for item in diagnostic["series"]
        if item["status"] == "estimated"
    ]
    return dict(
        effective_samples=min(estimates) if estimates else None,
        sampling_status=diagnostic.get("reason", diagnostic["status"]),
        sampling_observable="sine and cosine of periodic CV" if period else "CV",
    )


def colvar_restraint_windows(specs, time_range_ps, cv_unit, period=None, cache=None):
    if not cv_unit or time_range_ps is None:
        raise ValueError("COLVAR windows require CV units and a common equilibrated time range")
    rows, sources, seen = [], [], set()
    sampled: dict[tuple[float, float, int], list[NDArray[np.float64]]] = {}
    for spec in specs:
        data, source = _colvar_series(spec, time_range_ps, period=period, cache=cache)
        if seen.intersection(source["segment_sha256"]):
            raise ValueError("reused COLVAR segment across umbrella windows")
        seen.update(source["segment_sha256"])
        # A copy of the same selected CV may have different file hashes,
        # time units, wrapping and segment boundaries. Compare only repeats
        # of the same restraint; matching histograms alone say nothing.
        values = data[:, 1]
        prior = sampled.setdefault((spec["center"], spec["k"], len(values)), [])
        for previous in prior:
            if _same_cv(previous, values, period):
                raise ValueError(
                    f"reused COLVAR sample sequence at center {spec['center']}; "
                    "check independent replica sources"
                )
        prior.append(values)
        _attach_colvar_sampling(data, source, period, cache)
        rows.append({"center": spec["center"], "k": spec["k"], "samples": data[:, 1].tolist()})
        sources.append({**source, "path": spec["path"], "cv_unit": cv_unit})
    return rows, sources


def _attach_colvar_sampling(data, source, period, cache):
    key = json.dumps(
        [source[k] for k in ("sha256", "time_range_ps", "cv", "time_unit")]
        + [period, "common_period.v1"]
    )
    diagnostic = cache["previous_sampling"].get(key) if cache is not None else None
    if cache is not None:
        source["sampling_reused"] = diagnostic is not None
    if diagnostic is None:
        diagnostic = _colvar_sampling(data[:, 0], data[:, 1], source["sha256"], period)
    if cache is not None:
        cache["sampling"][key] = diagnostic
    source.update(diagnostic)


def colvar_surface(spec, names, time_range_ps, periods, cache, *, reweight=False):
    """Read both CVs from the same clock, including across restart files."""
    bias = spec["bias"] if reweight else None
    if bias and bias.split(".")[-1] != "rbias":
        raise ValueError("need rbias = V-c(t), not instantaneous bias")
    data, source = _colvar_series(
        spec | dict(cv=names), time_range_ps, bias=bias, period=periods, cache=cache
    )
    diagnostics = []
    for index, (name, period) in enumerate(zip(names, periods, strict=True), 1):
        evidence = source | dict(cv=name)
        _attach_colvar_sampling(data[:, [0, index]], evidence, period, cache)
        diagnostics.append(
            dict(
                cv=name,
                **{k: v for k, v in evidence.items() if k.startswith("sampling_")},
                effective_samples=evidence["effective_samples"],
            )
        )
    source.update(path=spec["path"], cv_diagnostics=diagnostics)
    if reweight:
        weight_scale = {"kJ/mol": 1.0, "kcal/mol": 4.184}[spec["energy_unit"]]
        return dict(samples=data[:, 1:3], rbias_kj_mol=data[:, 3] * weight_scale), source
    return dict(samples=data[:, 1:3]), source


def colvar_segment_cache(state):
    """Validate a caller-carried cache, or rebuild an absent/corrupt copy."""
    entries = state.get("entries", {})
    if not isinstance(entries, dict) or state.get("sha256") != _cache_digest(entries):
        entries = {}
    histograms = state.get("histograms", {})
    if not isinstance(histograms, dict) or state.get("histograms_sha256") != _cache_digest(
        histograms
    ):
        histograms = {}
    sampling = state.get("sampling", {})
    if not isinstance(sampling, dict) or state.get("sampling_sha256") != _cache_digest(sampling):
        sampling = {}
    return dict(
        previous=entries,
        entries={},
        remaining=COLVAR_CACHE_ROWS,
        previous_histograms=histograms,
        histograms={},
        previous_sampling=sampling,
        sampling={},
    )


def _cache_digest(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def export_colvar_segment_cache(cache):
    histograms = json_state_numbers(cache["histograms"])
    sampling = json_state_numbers(cache["sampling"])
    out = dict(
        histograms=histograms,
        histograms_sha256=_cache_digest(histograms),
        sampling=sampling,
        sampling_sha256=_cache_digest(sampling),
    )
    if cache["remaining"] < 0:
        return dict(status="sample_limit_exceeded", **out)
    entries = cache["entries"]
    return dict(entries=entries, sha256=_cache_digest(entries), **out)


def _shell_radii(cells):
    """Inscribed radii of the periodic Voronoi cells, including unreduced boxes."""
    from chem_compute_md.interface import _reduced_basis

    if not np.any(cells[:, ~np.eye(3, dtype=bool)]):
        return np.abs(cells.diagonal(axis1=1, axis2=2)).min(axis=1) / 2
    # The shortest lattice vector can be a linear combination of cell rows.
    return np.array(
        [np.linalg.norm(_reduced_basis(tuple(cell.flat)), axis=1).min() / 2 for cell in cells]
    )


def umbrella_atom_order(path, expected_sha256=None):
    """Bind GRO atom identifiers without requiring identical starting positions."""
    with path.open("rb") as stream:
        if path.suffix.lower() != ".gro":
            # AMBER uses the parameter file itself as the analysis topology.
            return expected_sha256 or hashlib.file_digest(stream, "sha256").hexdigest()
        header = stream.readline()
        count = stream.readline()
        contents = hashlib.sha256(header + count)
        order = hashlib.sha256()
        for _ in range(int(count)):
            line = stream.readline()
            if len(line) < 20:
                raise ValueError("incomplete GRO atom identifiers")
            # GRO has four five-column fields before coordinates, as in
            # workbench_adapter. Include residue and atom serials.
            order.update(line[:20])
            contents.update(line)
        for chunk in iter(lambda: stream.read(1024**2), b""):
            contents.update(chunk)
        if expected_sha256 and contents.hexdigest() != expected_sha256:
            raise ValueError("GRO topology changed during umbrella preparation")
        return order.hexdigest()


def interface_trajectory_digest(
    seed: int,
    clock: dict[str, float],
    stride: int,
    last: int,
    topology: str,
    segments: list[str],
    ensemble: str,
    elements: str | None,
    *,
    engine: str = "openmm",
) -> str:
    """Bind the ordered saved trajectory, independent of analysis stride and paths."""
    if (
        type(seed) is not int
        or not 0 < seed < 2**31
        or type(stride) is not int
        or stride < 1
        or type(last) is not int
        or not clock
        or not {"first_step", "max_step_gap", "dt_ps", "origin_ps"} <= clock.keys()
    ):
        raise ValueError(f"{engine} interface binding requires seed and complete sampling clock")
    payload = [
        f"{engine}.interface.v1",
        seed,
        clock["first_step"],
        clock["max_step_gap"],
        float(clock["dt_ps"]),
        float(clock["origin_ps"]),
        stride,
        last,
        topology,
        segments,
        ensemble,
        elements,
    ]
    return hashlib.sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()


def umbrella_window_digest(spec, hashes, order, ensemble):
    """Keep the restraint attached to its ordered files even after relocation."""
    if "distance_pair" not in spec or "temperature_k" not in spec:
        raise ValueError("OpenMM window requires its restrained pair and temperature")
    clock = spec.get("step_clock")
    if (
        not clock
        or "first_step" not in clock
        or "step_interval" not in spec
        or "expected_last_step" not in spec
    ):
        raise ValueError("OpenMM window requires its complete sampling clock and final step")
    # Preserve pre-seed receipts exactly. New receipts also bind the seed
    # because checkpoints can share a random stream without identical files.
    source = spec.get("openmm_source", {})
    if "seed" in source and (type(source["seed"]) is not int or not 0 < source["seed"] < 2**31):
        raise ValueError("invalid OpenMM seed")
    # Dropping the clock falls back to float32 XDR times, which can select
    # extra boundary frames even with unchanged trajectory files.
    return _cache_digest(
        [
            order,
            ensemble,
            sorted(spec["distance_pair"]),
            float(spec["temperature_k"]),
            float(spec["center"]),
            float(spec["k"]),
            hashes,
            spec["step_interval"],
            spec["expected_last_step"],
            clock["first_step"],
            clock["max_step_gap"],
            float(clock["dt_ps"]),
            float(clock["origin_ps"]),
            *([source["seed"]] if "seed" in source else []),
        ]
    )


def distance_windows(specs, topology, pair, time_range):
    import mdtraj as md

    from chem_compute_md.interface import _vectors
    from chem_compute_md.online import analysis_times
    from chem_compute_md.sampling_diagnostics import sampling_diagnostics
    from chem_compute_md.trajectory_stream import blocks, update_xdr_digest, xdr_discard_step

    if (
        not topology
        or not pair
        or len(pair) != 2
        or len(set(pair)) != 2
        or not time_range
        or len(time_range) != 2
        or not np.isfinite(time_range).all()
        or time_range[0] >= time_range[1]
    ):
        raise ValueError("require topology, distance pair and time range in ps")
    inputs = [Path(topology)] + [
        Path(name) for spec in specs for name in [spec["path"], *spec.get("continuations", [])]
    ]
    identities = [_segment_identity(path) for path in inputs]
    with inputs[0].open("rb") as stream:
        topology_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    pinned = [spec["openmm_source"] for spec in specs if "openmm_source" in spec]
    if pinned:
        if len(pinned) != len(specs):
            raise ValueError("OpenMM source required for every window when verifying an ensemble")
        order = umbrella_atom_order(inputs[0], topology_sha256)
        if any(pin["atom_order_sha256"] != order for pin in pinned):
            raise ValueError("analysis topology atom order differs from OpenMM window")
        ensemble = pinned[0]["ensemble_sha256"]
        if any(pin["ensemble_sha256"] != ensemble for pin in pinned):
            raise ValueError(
                "OpenMM ensemble mismatch: check topology sources, cutoff and pressure"
            )
    natoms = md.load_topology(topology).n_atoms
    if min(pair) < 0 or max(pair) >= natoms:
        raise ValueError("invalid distance pair")
    sources = []
    rows = []
    seen = set()
    seen_frames = set()
    for spec in specs:
        if "distance_pair" in spec and sorted(spec["distance_pair"]) != sorted(pair):
            raise ValueError("analysis distance_pair differs from umbrella restraint")
        paths = [Path(v).resolve() for v in [spec["path"], *spec.get("continuations", [])]]
        hashes = []
        for path in paths:
            with path.open("rb") as stream:
                part = hashlib.file_digest(stream, "sha256").hexdigest()
            if part in seen:
                raise ValueError("reused umbrella trajectory")
            seen.add(part)
            hashes.append(part)
        if "segment_sha256" in spec and spec["segment_sha256"] != hashes:
            raise ValueError("umbrella segment hashes differ from the ordered trajectory list")
        digest = (
            hashes[0] if len(hashes) == 1 else hashlib.sha256("".join(hashes).encode()).hexdigest()
        )
        batches = []
        history = []
        positions_digest, cells_digest = hashlib.sha256(), hashlib.sha256()
        clock = spec.get("step_clock")
        first_step = last_step = None
        first_saved = None
        shell_radius = math.inf
        outside = 0
        for xyz, t, steps, box in blocks(
            paths,
            natoms,
            256,
            spec.get("step_interval"),
            spec.get("expected_last_step"),
            history,
            step_clock=clock,
        ):
            if clock is None:
                keep = (t >= np.float32(time_range[0])) & (t <= np.float32(time_range[1]))
            else:
                if first_saved is None:
                    # Convert the two declared decimal endpoints only once. XDR times
                    # cannot resolve a boundary just inside or outside a saved step.
                    first_saved = int(steps[0])
                    origin = Fraction(str(clock["origin_ps"]))
                    dt = Fraction(str(clock["dt_ps"]))
                    start = xdr_discard_step(time_range[0], clock)
                    stop = math.floor((Fraction(str(time_range[1])) - origin) / dt)
                    # A decimal step time may need rounding for the JSON number.
                    # Accept that exact returned endpoint on a subsequent call.
                    if float(origin + (stop + 1) * dt) == time_range[1]:
                        stop += 1
                last_saved = int(steps[-1])
                keep = (steps >= start) & (steps <= stop)
            if not keep.any():
                continue
            # A resegmented copy can have entirely different file hashes. Hash
            # the selected coordinates and cells in separate streams so neither
            # the decoder's chunk size nor a restart boundary changes identity.
            # The validated clock makes a time interval a contiguous slice.
            indices = np.flatnonzero(keep)
            section = slice(indices[0], indices[-1] + 1)
            update_xdr_digest(positions_digest, xyz[section])
            update_xdr_digest(cells_digest, box[section])
            selected = steps[keep]
            if first_step is None:
                first_step = int(selected[0])
            last_step = int(selected[-1])
            cells = box[keep].astype(float)
            if not np.isfinite(cells).all() or np.any(np.linalg.det(cells) <= 0):
                raise ValueError("invalid periodic cell in umbrella trajectory")
            disp = xyz[keep, pair[0]].astype(float) - xyz[keep, pair[1]]
            distance = np.linalg.norm(_vectors(disp, cells), axis=1)
            radii = _shell_radii(cells)
            shell_radius = min(shell_radius, float(radii.min()))
            outside += int(np.count_nonzero(distance > radii))
            # XDR stores single-precision times. After blocks validates every
            # frame, avoid differencing rounded times for the uniform-grid test.
            times = t[keep] if clock is None else analysis_times(selected, clock)
            batches.append(np.column_stack([times, distance]))
        if "openmm_source" in spec:
            expected = umbrella_window_digest(spec, hashes, order, ensemble)
            if spec["openmm_source"]["window_sha256"] != expected:
                raise ValueError(
                    "OpenMM restraint or segment identity mismatch (includes sampling clock and seed)"
                )
        if clock is None:
            _time_limits(time_range, history[0][-2], history[-1][-1], paths[0].name, np.float32)
        else:
            _time_limits(
                time_range,
                float(origin + first_saved * dt),
                float(origin + last_saved * dt),
                paths[0].name,
                float,
            )
        if not batches or (len(batches) == 1 and len(batches[0]) < 2):
            raise ValueError("insufficient equilibrated window")
        identity = (positions_digest.digest(), cells_digest.digest())
        if identity in seen_frames:
            raise ValueError("reused umbrella trajectory: identical selected coordinates and cells")
        seen_frames.add(identity)
        points = np.concatenate(batches)
        diag = sampling_diagnostics(
            points,
            sample_count=len(points),
            source_sha256=digest,
            metadata={"xaxis": "Time (ps)", "yaxis": "Distance (nm)"},
            legends={0: "distance"},
        )
        stats = (diag["series"] or [{}])[0]
        rows.append(dict(center=spec["center"], k=spec["k"], samples=points[:, 1].tolist()))
        if "seed" in spec.get("openmm_source", {}):
            rows[-1]["openmm_seed"] = spec["openmm_source"]["seed"]
        sources.append(
            dict(
                spec,
                sha256=digest,
                topology_sha256=topology_sha256,
                openmm_source_checked="openmm_source" in spec,
                segment_sha256=hashes,
                sampling_time_basis="validated_step_clock" if clock is not None else "stored_time",
                duplicates_removed=sum(row[1] for row in history),
                samples=len(points),
                selected_step_range=[first_step, last_step],
                full_shell_radius_nm=shell_radius,
                frames_outside_full_shell=outside,
                time_range_ps=points[[0, -1], 0].tolist(),
                effective_samples=stats.get("effective_sample_count"),
                statistical_inefficiency=stats.get("statistical_inefficiency"),
                sampling_status=stats.get("reason", diag.get("reason", stats.get("status"))),
            )
        )
    for path, before in zip(inputs, identities, strict=True):
        if _segment_identity(path) != before:
            raise ValueError(f"umbrella source changed during analysis: {path.name}")
    return rows, sources


def _declared_grid(
    count: int, discard_ps: float, first_ps: Fraction, interval_ps: Fraction
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Return the retained times and lags on the same decimal grid as XDR."""
    from chem_compute_md.online import analysis_times, grid_start

    start = min(count, max(0, grid_start(discard_ps, first_ps, interval_ps)))
    indices = np.arange(start, count, dtype=np.int64)
    clock = {"origin_ps": first_ps, "dt_ps": interval_ps}
    times = analysis_times(indices, clock)
    return start, times, analysis_times(indices - start, clock, relative=True)


def _check_openmm_dcd(path):
    """Validate the periodic OpenMM DCDFile layout before decoding with MDAnalysis."""
    import struct

    # DCDFile.writeModel increments NSET before writing coordinates, while
    # MDAnalysis libdcd estimates n_frames by integer division of file size.
    # Restrict this layout check to OpenMM's signed little-endian header.
    with path.open("rb") as stream:
        header = stream.read(276)
    if header[:8] != struct.pack("<i4s", 84, b"CORD") or not header[100:].startswith(
        b"Created by OpenMM"
    ):
        return
    if len(header) != 276:
        raise ValueError("incomplete OpenMM DCD header")
    frames, first, interval, last = struct.unpack_from("<4i", header, 8)
    periodic = struct.unpack_from("<i", header, 48)[0]
    atoms = struct.unpack_from("<i", header, 268)[0]
    if periodic != 1 or atoms < 1 or frames < 1:
        raise ValueError("expected a nonempty periodic OpenMM DCD")
    # One cell of six float64 values and three float32 coordinate arrays.
    # Each of the four Fortran records has two int32 length markers.
    frame_bytes = 6 * 8 + 3 * atoms * 4 + 4 * 8
    if path.stat().st_size != len(header) + frames * frame_bytes:
        raise ValueError(f"OpenMM DCD length disagrees with {frames} declared frames")
    # DCDFile.writeModel updates NSTEP on append but normally leaves
    # ISTART/NSAVC unchanged. Check their internal relation only: DCDReporter
    # can use a relative start and may rescale all three fields on overflow.
    if interval < 1 or first + (frames - 1) * interval != last:
        raise ValueError("inconsistent OpenMM DCD header steps; check append cadence and origin")


def native_frames(
    paths, topology, spec, discard, stride, seed, options, analyze, *, paired=False, full=True
):
    from chem_compute_md.joint_blocks import bind_block_sources, observe_block_sources

    engine = spec["engine"]
    if "expected_id_type_sha256" in spec and engine not in ("lammps_real", "lammps_metal"):
        raise ValueError("expected_id_type_sha256 requires LAMMPS")
    if topology is None:
        if engine not in ("lammps_real", "lammps_metal") or spec.get("order_from_dump") is not True:
            raise ValueError("require an external topology or explicit LAMMPS order_from_dump")
        top = None
        topology = paths[0]
    else:
        import mdtraj as md

        top = md.load_topology(topology)
    sources = observe_block_sources(topology, paths) if options.get("joint_blocks") else None
    step = spec["step_interval"]
    first = spec["first_step"]
    dt = spec["dt"] * (0.001 if engine == "lammps_real" else 1.0)
    if dt <= 0 or step < 1 or not np.isfinite(dt):
        raise ValueError("invalid step interval or timestep")
    symbols = None
    removed = 0
    recorded_q: list[NDArray[np.float64]] | None = (
        [] if options.get("charge_profile", {}).get("lammps_q") else None
    )
    if engine == "openmm":
        if top is None or len(paths) != 1:
            raise ValueError("supply one OpenMM DCD with a declared step grid")
        path = Path(paths[0])
        if path.suffix.lower() != ".dcd":
            raise ValueError("OpenMM native input requires a DCD")
        from MDAnalysis.coordinates.DCD import DCDReader

        _check_openmm_dcd(path)
        x, cells = [], []
        with DCDReader(str(path)) as reader:
            if spec.get("check_header") and not np.isclose(
                reader.dt, dt * step, rtol=1e-5, atol=1e-10
            ):
                raise ValueError("DCD frame spacing differs from declared time grid")
            if len(reader) * top.n_atoms > 5_000_000:
                raise ValueError("DCD exceeds 5 million atom positions")
            for frame in reader:
                if frame.triclinic_dimensions is None or frame.n_atoms != top.n_atoms:
                    raise ValueError("periodic DCD with matching topology required")
                x.append(frame.positions * 0.1)
                cells.append(frame.triclinic_dimensions * 0.1)
        locations = [(path, i) for i in range(len(x))]
    elif engine in ("lammps_real", "lammps_metal"):
        x, cells, identity, locations, removed, type_evidence, image_path, symbols = _join_lammps(
            paths, top, spec, paired=paired, read_images=full, recorded_q=recorded_q
        )
    else:
        raise ValueError("unknown engine")
    target = options.pop("expected_last_step", None)
    if not x or (target is not None and first + (len(x) - 1) * step != target):
        raise ValueError("missing native frames or unexpected final step")
    if options.pop("step_interval", step) != step:
        raise ValueError("inconsistent native step interval")
    grid_dt = Fraction(str(spec["dt"])) / (1000 if engine == "lammps_real" else 1)
    start, times, lags = _declared_grid(len(x), discard, first * grid_dt, step * grid_dt)
    if recorded_q is not None:
        from .charge_profile import measured_lammps_charges

        options["charge_profile"] = measured_lammps_charges(
            options["charge_profile"], recorded_q[start::stride], identity,
            times[::stride], first + start * step, stride * step, engine,
        )
    if full and engine.startswith("lammps") and image_path is not None:
        _, lab, origins = image_path
        options["_lammps_lab_nm"] = np.asarray(lab[start:])
        options["_lammps_origins_nm"] = np.asarray(origins[start:])
    if "rdf_sites" in options or "msd_directional" in options:
        from .trajectory_sites import resolve_groups

        # LAMMPS element order has now been checked on every frame, even
        # when the topology carries a force-field atom name instead.
        resolve_groups(options, top, symbols)
    result = analyze(
        times_ps=times,
        boxes_nm=cells[start:],
        xyz_nm=x[start:],
        stride=stride,
        _step_lags_ps=lags,
        **options,
    )
    if result.get("detail") in ("rdf", "hydrogen", "msd"):
        result["source_format"] = "lammps-dump" if engine.startswith("lammps") else "openmm-dcd"
    if result.get("detail") == "hydrogen" and engine.startswith("lammps"):
        for bond in result["hydrogen_residence"]:
            bond["lammps_ids"] = [identity[j] for j in bond["triple"]]
    if result.get("detail") == "msd":
        from .msd_sites import summarize_sites

        block = result["block_msd"]
        summarize_sites(block, top, symbols)
        if engine.startswith("lammps") and "mobile_atom_indices" in block:
            block["lammps_ids"] = [identity[j] for j in block["mobile_atom_indices"]]
    if result.get("detail") == "rdf":
        from .trajectory_sites import site_summary

        radial = result["rdf"]
        if engine.startswith("lammps"):
            radial["lammps_ids"] = {
                key: [identity[j] for j in radial[key]] for key in ("reference", "neighbors")
            }
            turnover = radial.get("neighbor_exchange", {}).get("first_turnover")
            if turnover:
                for change in ("entering", "leaving"):
                    atom = turnover[f"example_{change}_atom"]
                    turnover[f"example_{change}_lammps_id"] = identity[atom]
                for side in ("before", "after"):
                    source_index = start + turnover[f"{side}_frame"]
                    turnover[f"{side}_step"] = first + source_index * step
        radial["site_summary"] = {
            key: site_summary(radial[key], top, symbols) for key in ("reference", "neighbors")
        }
    ordered_elements = symbols or []
    crop = result.get("shell", {}).get("representative")
    for snap in [*result.get("snapshots", []), *([crop] if crop else [])]:
        i = start + snap["frame"] * stride
        source_path, local_frame = locations[i]
        snap.update(
            source_frame=local_frame,
            joined_frame=i,
            source_path=str(source_path),
            topology=str(topology),
            atom_names=[
                top.atom(j).name if top is not None else ordered_elements[j]
                for j in snap["atom_indices"]
            ],
            atom_serials=[
                top.atom(j).serial if top is not None else identity[j] for j in snap["atom_indices"]
            ],
            step=first + i * step,
            seed=seed,
        )
    if engine.startswith("lammps"):
        if full:
            result["lammps_coordinates"] = dict(
                version=IMAGE_VERSION,
                encoding=image_path[0] if image_path else "wrapped",
                displacement="explicit" if image_path else "minimum_image",
            )
        if top is None:
            result["lammps_dump_order"] = dict(
                sorted_ids_sha256=hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                ordered_symbols_sha256=hashlib.sha256(
                    " ".join(ordered_elements).encode()
                ).hexdigest(),
                particles=len(identity),
                scope="Sorted positive IDs and checked dump element or declared type_symbols. No residue labels or connectivity inferred.",
            )
        result["lammps_ids"] = identity
        if result.get("snapshots"):
            result["snapshot_elements"] = symbols
        result["lammps_type_evidence"] = type_evidence
        if crop:
            crop["lammps_ids"] = [identity[j] for j in crop["atom_indices"]]
    if sources is not None:
        bind_block_sources(result, sources, first + np.arange(start, len(x)) * step, seed)
    return dict(seed=seed, duplicates_removed=removed, declared_time_grid=spec, **result)


def _same_lammps_image(
    previous: NDArray[np.float64], current: NDArray[np.float64], cell: NDArray[np.float64]
) -> bool:
    """Allow a wrapped Cartesian atom to be remapped when reading a restart.

    LAMMPS dump coordinates may be outside the box until the next neighbor
    rebuild. Only translated components can incur a second %g rounding.
    https://docs.lammps.org/dump.html
    """
    delta = current - previous
    if not np.isfinite(delta).all() or not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
        return False
    translation = np.rint(delta @ np.linalg.inv(cell)) @ cell
    if not np.any(translation):
        return False
    error = np.abs(delta - translation)
    if np.any((translation == 0) & (error != 0)) or np.any(error > 5e-6):
        return False
    # Dump values are in angstrom, while the interface uses nm. Predict
    # the less precise (larger magnitude) number at the default six digits.
    for i, j in zip(*np.where(error > 1e-13), strict=True):
        a, b, shift = previous[i, j], current[i, j], translation[i, j]
        observed, predicted = (a, b - shift) if abs(a) > abs(b) else (b, a + shift)
        if abs(float(f"{10 * predicted:.6g}") * 0.1 - observed) > 1e-13:
            return False
    return True


def lammps_id_type_sha256(ids: list[int], types: list[int]) -> str:
    """Bind types to ascending particle IDs, independently of input row order."""
    return hashlib.sha256(json.dumps([ids, types], separators=(",", ":")).encode()).hexdigest()


def _join_lammps(paths, top, spec, *, paired=False, read_images=True, recorded_q=None):
    from ase.io.lammpsrun import iread_lammps_dump_text

    first, stride = spec["first_step"], spec["step_interval"]
    types = spec.get("type_symbols")
    expected = spec.get(
        "topology_symbols",
        [
            a.name.capitalize()
            if a.element is None or a.element.symbol == "VS"
            else a.element.symbol
            for a in top.atoms
        ]
        if top is not None
        else None,
    )
    count = top.n_atoms if top is not None else None
    if count is not None and len(expected) != count:
        raise ValueError("topology_symbols must match atom count")
    x, cells, locations = [], [], []
    identity = None
    type_identity = None
    typed_frames = 0
    all_frames = 0
    removed = 0
    cartesian: list[bool] = []
    lab: list[NDArray[np.float64]] = []
    origins: list[NDArray[np.float64]] = []
    encoding = None
    remapped = 0
    for path in paths:
        source = Path(path)
        before = _segment_identity(source)
        previous_index = None
        initial_count = len(x)
        with source.open() as metadata, source.open() as stream:
            audited = _lammps_identities(
                metadata, count, types, read_images, spec, read_q=recorded_q is not None
            )
            decoded = iread_lammps_dump_text(
                stream,
                order=True,
                units=spec["engine"].split("_")[1],
                specorder=types,
            )
            for local, ((steps, ids, atom_types, wrapped, columns, values, charges), frame) in enumerate(
                zip(audited, decoded, strict=True)
            ):
                all_frames += 1
                if identity is not None and identity != ids:
                    raise ValueError("unstable LAMMPS atom IDs")
                identity = ids
                count = len(ids)
                if atom_types is not None:
                    typed_frames += 1
                    if type_identity is not None and atom_types != type_identity:
                        raise ValueError(f"LAMMPS atom types changed at step {steps}")
                    type_identity = atom_types
                index, remainder = divmod(steps - first, stride)
                if (
                    frame.info["timestep"] != steps
                    or not frame.pbc.all()
                    or remainder
                    or not 0 <= index <= len(x)
                    or (previous_index is not None and index != previous_index + 1)
                ):
                    raise ValueError("inconsistent LAMMPS steps or missing periodic boundary")
                previous_index = index
                symbols = frame.get_chemical_symbols()
                if top is None:
                    from ase.data import atomic_numbers

                    if not symbols or any(not atomic_numbers.get(s) for s in symbols):
                        raise ValueError("LAMMPS dump order requires physical element symbols")
                    if (
                        atom_types is not None
                        and types
                        and any(types[t - 1] != s for t, s in zip(atom_types, symbols, strict=True))
                    ):
                        raise ValueError("LAMMPS decoded elements disagree with type_symbols")
                    if expected is None:
                        expected = symbols
                    if symbols != expected:
                        raise ValueError("inconsistent LAMMPS elements in sorted dump ID order")
                elif symbols != expected:
                    for atom, actual, symbol in zip(top.atoms, symbols, expected, strict=True):
                        if actual != symbol:
                            raise ValueError(
                                f"element order does not match topology at ID {identity[atom.index]}: "
                                f"{actual} vs {atom.name} ({symbol})"
                            )
                positions = frame.positions * 0.1
                cell = frame.cell.array * 0.1
                if not np.isfinite(positions).all() or not np.isfinite(cell).all():
                    raise ValueError(f"nonfinite LAMMPS geometry at step {steps}")
                mode = columns.encoding if columns else None
                if x and encoding != mode:
                    raise ValueError(
                        "conflicting LAMMPS restart coordinate conventions or missing images"
                    )
                encoding = mode
                if columns:
                    origin = box_origin_nm(frame)
                    positions, unwrapped = columns.decode(values, positions, cell, origin)
                    if index < len(x):
                        if not np.array_equal(origins[index], origin) or not np.allclose(
                            lab[index], unwrapped, rtol=0, atol=1e-13
                        ):
                            raise ValueError("conflicting LAMMPS restart unwrapped positions")
                    else:
                        lab.append(unwrapped)
                        origins.append(origin)
                if index < len(x):
                    if recorded_q is not None and not np.array_equal(recorded_q[index], charges):
                        raise ValueError("conflicting LAMMPS restart q at shared step")
                    if not np.array_equal(cells[index], cell):
                        raise ValueError("conflicting LAMMPS restart overlap")
                    if not columns and not np.array_equal(x[index], positions):
                        if not (
                            wrapped and cartesian[index]
                            and _same_lammps_image(x[index], positions, cell)
                        ):
                            raise ValueError("conflicting LAMMPS restart overlap")
                        remapped += 1
                    removed += 1
                else:
                    if (len(x) + 1) * count > 5_000_000:
                        raise ValueError("dump exceeds 5 million atom positions")
                    x.append(positions)
                    cells.append(cell)
                    if recorded_q is not None:
                        recorded_q.append(charges)
                    cartesian.append(wrapped)
                    locations.append((path, local))
        if before != _segment_identity(source):
            raise ValueError(f"LAMMPS dump changed during analysis: {source.name}")
        if len(x) == initial_count:
            raise ValueError("empty or wholly repeated LAMMPS segment")
    evidence = dict(
        status="validated_constant"
        if typed_frames == all_frames
        else "partial"
        if typed_frames
        else "unavailable",
        typed_frames=typed_frames,
        checked_frames=all_frames,
        periodic_restart_frames=remapped,
    )
    if paired:
        # The topology labels can be force-field names. Use the symbols
        # checked against all dump frames in sorted atom-ID order.
        evidence["ordered_symbols_sha256"] = hashlib.sha256(" ".join(expected).encode()).hexdigest()
        if typed_frames == all_frames and type_identity is not None:
            evidence["ordered_types"] = type_identity
    if type_identity is not None:
        assert identity is not None  # all typed records have IDs
        evidence["ordered_types_sha256"] = hashlib.sha256(
            json.dumps(type_identity, separators=(",", ":")).encode()
        ).hexdigest()
        evidence["id_type_sha256"] = lammps_id_type_sha256(identity, type_identity)
    if "expected_id_type_sha256" in spec:
        if (
            typed_frames != all_frames
            or evidence.get("id_type_sha256") != spec["expected_id_type_sha256"]
        ):
            raise ValueError("LAMMPS dump must match prepared data IDs and types on every frame")
        evidence["prepared_id_types_matched"] = True
    image_path = (encoding, lab, origins) if encoding else None
    return x, cells, identity, locations, removed, evidence, image_path, expected


def _lammps_identities(stream, n_atoms, types, read_images, spec, *, read_q):
    timestep = None
    native_time = None
    number = None
    frames = 0
    for line in stream:
        if line.startswith("ITEM: TIMESTEP"):
            if timestep is not None:
                raise ValueError("truncated LAMMPS frame header")
            timestep = int(stream.readline())
            number = None
        elif line.strip() == "ITEM: UNITS":
            if stream.readline().strip() != spec["engine"].split("_")[1]:
                raise ValueError("LAMMPS unit style differs from declared native units")
        elif line.strip() == "ITEM: TIME":
            native_time = float(stream.readline())
        elif line.startswith("ITEM: NUMBER OF ATOMS"):
            number = int(stream.readline())
            if n_atoms is None:
                n_atoms = number
            if number <= 0 or number != n_atoms:
                raise ValueError("LAMMPS dump declared atom count differs from topology")
        elif line.startswith("ITEM: ATOMS"):
            if timestep is None or number is None:
                raise ValueError("incomplete LAMMPS frame header")
            frames += 1
            if frames * n_atoms > 5_000_000:
                raise ValueError("dump exceeds 5 million atom positions")
            cols = line.split()[2:]
            if (
                len(set(cols)) != len(cols)
                or "id" not in cols
                or ("element" not in cols and not ("type" in cols and types))
            ):
                raise ValueError("LAMMPS requires atom IDs and element or type_symbols")
            if native_time is not None and not math.isclose(
                native_time, timestep * spec["dt"], rel_tol=5e-6, abs_tol=1e-12
            ):
                raise ValueError("recorded LAMMPS time disagrees with declared native clock")
            native_time = None
            if read_q:
                if "q" not in cols:
                    raise ValueError("require q column on every LAMMPS dump frame")
                q_col = cols.index("q")
            q_by_id = {}
            id_col = cols.index("id")
            type_col = cols.index("type") if "type" in cols else None
            element_col = cols.index("element") if "element" in cols else None
            mapping = {}
            columns = ImageColumns.parse(cols) if read_images else None
            raw_images = {}
            for _ in range(n_atoms):
                row = stream.readline().split()
                if len(row) != len(cols):
                    raise ValueError("incomplete LAMMPS frame")
                key = int(row[id_col])
                if key <= 0 or key in mapping:
                    raise ValueError("unstable LAMMPS atom IDs")
                atom_type = int(row[type_col]) if type_col is not None else None
                if atom_type is not None and (atom_type <= 0 or (types and atom_type > len(types))):
                    raise ValueError("LAMMPS type missing from type_symbols")
                if (
                    types
                    and atom_type is not None
                    and element_col is not None
                    and row[element_col] != types[atom_type - 1]
                ):
                    raise ValueError(f"LAMMPS element conflicts with type_symbols at ID {key}")
                if columns:
                    raw_images[key] = columns.values(row)
                if read_q:
                    q_by_id[key] = float(row[q_col])
                    if not math.isfinite(q_by_id[key]):
                        raise ValueError("nonfinite LAMMPS q")
                mapping[key] = atom_type
            ids = sorted(mapping)
            wrapped = {"x", "y", "z"}.issubset(cols) and not set(cols).intersection(
                {"ix", "iy", "iz", "xu", "yu", "zu", "xs", "ys", "zs", "xsu", "ysu", "zsu"}
            )
            ordered_types = [mapping[key] for key in ids] if type_col is not None else None
            values = np.asarray([raw_images[i] for i in ids], dtype=float) if columns else None
            charges = np.asarray([q_by_id[i] for i in ids]) if read_q else None
            yield timestep, ids, ordered_types, wrapped, columns, values, charges
            timestep = None
    if timestep is not None:
        raise ValueError("truncated LAMMPS frame header")


def _check_frame_clock(info, fields, index, spec, seed):
    """Check AIMD and classical MD export labels before slicing."""
    observed = [
        key for key in ("aimd_step", "aimd_time_fs", "md_step", "md_time_ps") if key in info
    ]
    # The ML dynamics writer uses md_step and time_fs, not OpenMM's md_time_ps.
    if "md_step" in observed and "time_fs" in info:
        observed.append("time_fs")
    # Only interpret a generic seed as a replica label with the MD clock.
    if ("md_step" in info or "md_time_ps" in info) and "seed" in info:
        observed.append("seed")
    if fields is not None and fields != observed:
        raise ValueError(f"inconsistent AIMD frame clock fields at frame {index}")
    for field in ("aimd_step", "md_step"):
        if field not in observed:
            continue
        step = info[field]
        expected = spec["first_step"] + index * spec["step_interval"]
        if type(step) is bool or not isinstance(step, (int, np.integer)) or step != expected:
            raise ValueError(f"{field} at frame {index} disagrees with declared step {expected}")
    for field, unit in (("aimd_time_fs", "fs"), ("md_time_ps", "ps"), ("time_fs", "fs")):
        if field not in observed:
            continue
        time = info[field]
        scale = 1000 if unit == "fs" else 1
        interval = spec["frame_interval_fs"] * (scale / 1000)
        expected = spec.get("first_time_ps", 0) * scale + index * interval
        # Match the exporter precision and reject an unresolved time grid.
        if (
            type(time) is bool
            or not isinstance(time, (int, float, np.integer, np.floating))
            or not math.isfinite(time)
            or not math.isfinite(expected)
            or 8 * math.ulp(expected) > interval
            or abs(time - expected) > max(4 * math.ulp(expected), interval * 1e-5)
        ):
            raise ValueError(f"{field} at frame {index} disagrees with {expected:g} {unit}")
    if "seed" in observed:
        value = info["seed"]
        if (
            type(value) is bool or not isinstance(value, (int, np.integer))
            or value <= 0 or (seed is not None and value != seed)
        ):
            raise ValueError(f"invalid or inconsistent MD seed at frame {index}")
    return observed


def _interface_aimd_records(source, fmt):
    if fmt == "vasp-xdatcar":
        from ase.io.formats import open_with_compression

        from chem_compute_md.aimd_models import Segment
        from chem_compute_md.aimd_trajectory_sources import xdatcar_frames

        # The ordinary ASE reader discards configuration numbers and can
        # silently stop on malformed headers. Reuse the AIMD segment reader.
        try:
            segment = Segment(path=source, format="vasp_xdatcar")
            for row in xdatcar_frames(segment, opener=open_with_compression):
                yield row.symbols, row.positions, row.cell, {}, row.native_step, None
        except (EOFError, IndexError, ValueError) as exc:
            raise ValueError(f"incomplete or invalid XDATCAR: {exc}") from exc
        return

    from ase.io import iread

    identity = None
    frames = iread(source, index=":", format=fmt, do_not_split_by_at_sign=True)
    for index, frame in enumerate(frames):
        if not frame.pbc.all():
            raise ValueError("need consistent atom order and periodic boundary conditions")
        current = {}
        for name in ("id", "atom_id"):
            ids = frame.arrays.get(name)
            if ids is None:
                continue
            if (
                ids.shape != (len(frame),) or ids.dtype.kind not in "iuOU"
                or len(set(ids)) != len(frame)
                or (ids.dtype.kind in "OU" and not all(isinstance(i, str) and i.strip() for i in ids))
            ):
                raise ValueError(f"invalid or duplicate extxyz {name} at frame {index}")
            current[name] = ids.tolist()
        if index and current != identity:
            raise ValueError(f"inconsistent extxyz atom id order at frame {index}")
        identity = current
        serials = current.get("id", current.get("atom_id"))
        yield frame.get_chemical_symbols(), frame.positions, frame.cell.array, frame.info, None, serials


def aimd_frames(path, spec, discard, stride, seed, options, analyze, *, continuations=()):
    from chem_compute_md.joint_blocks import bind_block_sources, observe_block_sources

    paths = [path, *continuations]
    sources = observe_block_sources(path, paths) if options.get("joint_blocks") else None

    if continuations and any(Path(p).name.startswith("XDATCAR") for p in paths):
        raise ValueError("multiple AIMD paths require labeled MLMD extxyz segments")
    fmt = "vasp-xdatcar" if Path(path).name.startswith("XDATCAR") else "extxyz"
    interval = spec["frame_interval_fs"] * 0.001
    step = spec["step_interval"]
    first = spec["first_step"]
    if interval <= 0 or step <= 0 or not np.isfinite(interval):
        raise ValueError("positive frame and step intervals required")
    if options.pop("step_interval", step) != step:
        raise ValueError("inconsistent AIMD step interval")
    xyz = []
    cells = []
    symbols = None
    clock_fields = None
    markers = {}
    serials = None
    starts = []
    mlmd = None
    for source in paths:
        starts.append(len(xyz))
        records = _interface_aimd_records(Path(source), fmt)
        for labels, positions, cell, info, marker, frame_serials in records:
            if not xyz:
                serials = frame_serials
            elif frame_serials != serials:
                raise ValueError(f"inconsistent extxyz atom id order at frame {len(xyz)}")
            if marker is None:
                clock_fields = _check_frame_clock(info, clock_fields, len(xyz), spec, seed)
                full = all(key in info for key in (
                    "md_step", "time_fs", "trajectory_id", "parent_id", "model_sha256", "mlp_energy_ev"
                ))
                if continuations and not full:
                    raise ValueError("multiple AIMD paths require labeled MLMD extxyz segments")
                if full:
                    identity = {key: str(info[key]) for key in ("trajectory_id", "parent_id", "model_sha256")}
                    if not xyz:
                        mlmd = identity
                    if identity != mlmd:
                        raise ValueError(f"inconsistent MLMD trajectory, parent or model at frame {len(xyz)}")
                elif mlmd is not None:
                    raise ValueError(f"missing MLMD metadata at frame {len(xyz)}")
                if seed is None and "seed" in clock_fields:
                    seed = int(info["seed"])
            elif not markers:
                markers.update(first=marker, last=marker, interval=None)
                clock_fields = ["Direct configuration"]
            else:
                delta = marker - markers["last"]
                if delta not in (1, step) or (
                    markers["interval"] is not None and markers["interval"] != delta
                ):
                    raise ValueError(
                        f"XDATCAR configuration {marker} at frame {len(xyz)} "
                        f"does not follow {markers['last']} on a uniform grid"
                    )
                markers.update(last=marker, interval=delta)
            if symbols and labels != symbols:
                raise ValueError("need consistent atom order and periodic boundary conditions")
            symbols = labels
            if len(symbols) * (len(xyz) + 1) > 5000000:
                raise ValueError("AIMD frame limit exceeded")
            xyz.append(positions * 0.1)
            cells.append(cell * 0.1)
        if len(xyz) == starts[-1]:
            raise ValueError(f"empty AIMD trajectory segment: {source}")
    target = options.pop("expected_last_step", None)
    if target is not None and (not xyz or first + (len(xyz) - 1) * step != target):
        raise ValueError("AIMD frame count differs from the declared final step")
    start, times, lags = _declared_grid(
        len(xyz),
        discard,
        Fraction(str(spec.get("first_time_ps", 0))),
        Fraction(str(spec["frame_interval_fs"])) / 1000,
    )
    if "rdf_sites" in options or "msd_directional" in options:
        from .trajectory_sites import resolve_groups

        resolve_groups(options, None, symbols)
    result = analyze(
        times_ps=times,
        xyz_nm=xyz[start:],
        boxes_nm=cells[start:],
        stride=stride,
        _step_lags_ps=lags,
        **options,
    )
    if result.get("detail") == "msd":
        from .msd_sites import summarize_sites

        summarize_sites(result["block_msd"], None, symbols)
    if result.get("detail") == "rdf":
        from .trajectory_sites import site_summary

        radial = result["rdf"]
        radial["site_summary"] = {
            key: site_summary(radial[key], None, symbols) for key in ("reference", "neighbors")
        }
    crop = result.get("shell", {}).get("representative")
    for snap in [*result.get("snapshots", []), *([crop] if crop else [])]:
        i = start + snap["frame"] * stride
        segment = bisect_right(starts, i) - 1
        snap.update(
            source_frame=i - starts[segment],
            joined_frame=i,
            source_path=str(paths[segment]),
            topology=str(path),
            atom_names=[symbols[j] for j in snap["atom_indices"]],
            atom_serials=[serials[j] if serials is not None else None for j in snap["atom_indices"]],
            step=first + i * step,
            seed=seed,
        )
    if sources is not None:
        bind_block_sources(result, sources, first + np.arange(start, len(xyz)) * step, seed)
    if mlmd is not None:
        result["mlmd"] = dict(
            **mlmd, segment_start_frames=starts, checkpoint_chain_verified=False
        )
    if markers:
        result["xdatcar_markers"] = markers
    return dict(
        seed=seed, duplicates_removed=0, source_format=fmt, declared_time_grid=spec,
        frame_clock_fields=clock_fields,
        ordered_symbols_sha256=hashlib.sha256(" ".join(symbols).encode()).hexdigest(), **result
    )
