"""Unit-explicit conversion of PLUMED scalar records and periodic ASE frames."""

import hashlib
import json
from pathlib import Path

import numpy as np

COLVAR_CACHE_ROWS = 100_000


def _colvar_segment(spec, path, columns):
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("COLVAR exceeds 32 MiB")
    data = path.read_bytes()
    fields = None
    indices = []
    rows = []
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
            rows.append([float(words[i]) for i in indices])
    if len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("invalid COLVAR values")
    data_matrix = np.array(rows)
    t = data_matrix[:, 0]
    t *= dict(fs=0.001, ps=1.0, ns=1000.0)[spec["time_unit"]]
    if np.any(np.diff(t) <= 0) or not np.allclose(np.diff(t), t[1] - t[0]):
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


def _same_colvar_records(a, b, period):
    if period is None:
        return np.array_equal(a, b)
    distance = a[:, 1] - b[:, 1]
    distance -= period * np.rint(distance / period)
    return (
        np.all(np.abs(distance) <= period * 1e-9)
        and np.array_equal(a[:, 0], b[:, 0])
        and np.array_equal(a[:, 2:], b[:, 2:])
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
    key = json.dumps([identity[0], columns, spec["time_unit"]])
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
                entry if reused else dict(identity=identity, rows=data.tolist(), sha256=digest)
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
    columns = ["time", spec["cv"], *([bias] if bias else [])]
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
    if not np.allclose(np.diff(t), t[1] - t[0], atol=0):
        raise ValueError("gap in COLVAR restart")
    if time_range_ps is not None:
        _time_limits(time_range_ps, t[0], t[-1], "COLVAR", float)
        keep = (t >= time_range_ps[0]) & (t <= time_range_ps[1])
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
    for spec in specs:
        data, source = _colvar_series(spec, time_range_ps, period=period, cache=cache)
        if seen.intersection(source["segment_sha256"]):
            raise ValueError("reused COLVAR segment across umbrella windows")
        seen.update(source["segment_sha256"])
        _attach_colvar_sampling(data, source, period, cache)
        rows.append({"center": spec["center"], "k": spec["k"], "samples": data[:, 1].tolist()})
        sources.append({**source, "path": spec["path"], "cv_unit": cv_unit})
    return rows, sources


def _attach_colvar_sampling(data, source, period, cache):
    key = json.dumps([source[k] for k in ("sha256", "time_range_ps", "cv", "time_unit")] + [period])
    diagnostic = cache["previous_sampling"].get(key) if cache is not None else None
    if cache is not None:
        source["sampling_reused"] = diagnostic is not None
    if diagnostic is None:
        diagnostic = _colvar_sampling(data[:, 0], data[:, 1], source["sha256"], period)
    if cache is not None:
        cache["sampling"][key] = diagnostic
    source.update(diagnostic)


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
    histograms = cache["histograms"]
    sampling = cache["sampling"]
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


def distance_windows(specs, topology, pair, time_range):
    import mdtraj as md

    from chem_compute_md.interface import _vectors
    from chem_compute_md.sampling_diagnostics import sampling_diagnostics
    from chem_compute_md.trajectory_stream import blocks

    if (
        not topology
        or not pair
        or len(set(pair)) != 2
        or not time_range
        or time_range[0] >= time_range[1]
    ):
        raise ValueError("require topology, distance pair and time range in ps")
    natoms = md.load_topology(topology).n_atoms
    if min(pair) < 0 or max(pair) >= natoms:
        raise ValueError("invalid distance pair")
    sources = []
    rows = []
    seen = set()
    for spec in specs:
        paths = [Path(v).resolve() for v in [spec["path"], *spec.get("continuations", [])]]
        hashes = []
        for path in paths:
            with path.open("rb") as stream:
                part = hashlib.file_digest(stream, "sha256").hexdigest()
            if part in seen:
                raise ValueError("reused umbrella trajectory")
            seen.add(part)
            hashes.append(part)
        digest = (
            hashes[0] if len(hashes) == 1 else hashlib.sha256("".join(hashes).encode()).hexdigest()
        )
        points = []
        history = []
        for xyz, t, _, box in blocks(
            paths, natoms, 256, spec.get("step_interval"), spec.get("expected_last_step"), history
        ):
            keep = (t >= np.float32(time_range[0])) & (t <= np.float32(time_range[1]))
            if not keep.any():
                continue
            disp = xyz[keep, pair[0]] - xyz[keep, pair[1]]
            distance = np.linalg.norm(_vectors(disp, box[keep]), axis=1)
            points.extend(np.column_stack([t[keep], distance]).tolist())
        _time_limits(time_range, history[0][-2], history[-1][-1], paths[0].name, np.float32)
        if len(points) < 2:
            raise ValueError("insufficient equilibrated window")
        diag = sampling_diagnostics(
            points,
            sample_count=len(points),
            source_sha256=digest,
            metadata={"xaxis": "Time (ps)", "yaxis": "Distance (nm)"},
            legends={0: "distance"},
        )
        stats = (diag["series"] or [{}])[0]
        rows.append(dict(center=spec["center"], k=spec["k"], samples=[v for _, v in points]))
        sources.append(
            dict(
                **spec,
                sha256=digest,
                segment_sha256=hashes,
                duplicates_removed=sum(row[1] for row in history),
                samples=len(points),
                time_range_ps=[points[0][0], points[-1][0]],
                effective_samples=stats.get("effective_sample_count"),
                sampling_status=stats.get("reason", diag.get("reason", stats.get("status"))),
            )
        )
    return rows, sources


def native_frames(paths, topology, spec, discard, stride, seed, options, analyze):
    import mdtraj as md

    from chem_compute_md.joint_blocks import bind_block_sources, observe_block_sources

    sources = observe_block_sources(topology, paths) if options.get("joint_blocks") else None

    engine = spec["engine"]
    step = spec["step_interval"]
    first = spec["first_step"]
    dt = spec["dt"] * (0.001 if engine == "lammps_real" else 1.0)
    if dt <= 0 or step < 1 or not np.isfinite(dt):
        raise ValueError("invalid step interval or timestep")
    top = md.load_topology(topology)
    removed = 0
    if engine == "openmm":
        if len(paths) != 1:
            raise ValueError("supply one OpenMM DCD with a declared step grid")
        path = paths[0]
        if Path(path).suffix.lower() != ".dcd":
            raise ValueError("OpenMM native input requires a DCD")
        from MDAnalysis.coordinates.DCD import DCDReader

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
        x, cells, identity, locations, removed = _join_lammps(paths, top, spec)
    else:
        raise ValueError("unknown engine")
    target = options.pop("expected_last_step", None)
    if not x or (target is not None and first + (len(x) - 1) * step != target):
        raise ValueError("missing native frames or unexpected final step")
    if options.pop("step_interval", step) != step:
        raise ValueError("inconsistent native step interval")
    time = (first + step * np.arange(len(x))) * dt
    start = int(np.searchsorted(time, discard))
    result = analyze(
        times_ps=time[start:], boxes_nm=cells[start:], xyz_nm=x[start:], stride=stride, **options
    )
    crop = result.get("shell", {}).get("representative")
    for snap in [*result.get("snapshots", []), *([crop] if crop else [])]:
        i = start + snap["frame"] * stride
        source_path, local_frame = locations[i]
        snap.update(
            source_frame=local_frame,
            joined_frame=i,
            source_path=str(source_path),
            topology=str(topology),
            atom_names=[top.atom(j).name for j in snap["atom_indices"]],
            atom_serials=[top.atom(j).serial for j in snap["atom_indices"]],
            step=first + i * step,
            seed=seed,
        )
    if engine.startswith("lammps"):
        result["lammps_ids"] = identity
        if crop:
            crop["lammps_ids"] = [identity[j] for j in crop["atom_indices"]]
    if sources is not None:
        bind_block_sources(result, sources, first + np.arange(start, len(x)) * step, seed)
    return dict(seed=seed, duplicates_removed=removed, declared_time_grid=spec, **result)


def _join_lammps(paths, top, spec):
    from ase.io import iread

    first, stride = spec["first_step"], spec["step_interval"]
    types = spec.get("type_symbols")
    expected = spec.get(
        "topology_symbols",
        [
            a.name.capitalize()
            if a.element is None or a.element.symbol == "VS"
            else a.element.symbol
            for a in top.atoms
        ],
    )
    if len(expected) != top.n_atoms:
        raise ValueError("topology_symbols must match atom count")
    x, cells, locations = [], [], []
    identity = None
    removed = 0
    for path in paths:
        frame_count, identity = _lammps_identities(path, top.n_atoms, types, identity)
        previous_index = None
        initial_count = len(x)
        read = 0
        for local, frame in enumerate(
            iread(
                path,
                index=":",
                format="lammps-dump-text",
                order=True,
                units=spec["engine"].split("_")[1],
                specorder=types,
            )
        ):
            read += 1
            index, remainder = divmod(frame.info["timestep"] - first, stride)
            if (
                not frame.pbc.all()
                or remainder
                or index < 0
                or index > len(x)
                or (previous_index is not None and index != previous_index + 1)
            ):
                raise ValueError("inconsistent LAMMPS steps or missing periodic boundary")
            previous_index = index
            for atom, actual, symbol in zip(
                top.atoms, frame.get_chemical_symbols(), expected, strict=True
            ):
                if actual != symbol:
                    raise ValueError(
                        f"element order does not match topology at ID {identity[atom.index]}: "
                        f"{actual} vs {atom.name} ({symbol})"
                    )
            positions = frame.positions * 0.1
            cell = frame.cell.array * 0.1
            if index < len(x):
                if not np.array_equal(x[index], positions) or not np.array_equal(
                    cells[index], cell
                ):
                    raise ValueError("conflicting LAMMPS restart overlap")
                removed += 1
            else:
                if (len(x) + 1) * top.n_atoms > 5_000_000:
                    raise ValueError("dump exceeds 5 million atom positions")
                x.append(positions)
                cells.append(cell)
                locations.append((path, local))
        if read != frame_count:
            raise ValueError("LAMMPS reader and frame headers disagree")
        if len(x) == initial_count:
            raise ValueError("empty or wholly repeated LAMMPS segment")
    return x, cells, identity, locations, removed


def _lammps_identities(path, n_atoms, types, identity):
    with open(path) as stream:
        frames = 0
        timesteps = 0
        for line in stream:
            if line.startswith("ITEM: TIMESTEP"):
                timesteps += 1
            if not line.startswith("ITEM: ATOMS"):
                continue
            frames += 1
            if frames * n_atoms > 5_000_000:
                raise ValueError("dump exceeds 5 million atom positions")
            cols = line.split()[2:]
            if "id" not in cols or ("element" not in cols and not ("type" in cols and types)):
                raise ValueError("LAMMPS requires atom IDs and element or type_symbols")
            ids = []
            for _ in range(n_atoms):
                row = stream.readline().split()
                if len(row) != len(cols):
                    raise ValueError("incomplete LAMMPS frame")
                ids.append(int(row[cols.index("id")]))
                if types and "type" in cols and not 1 <= int(row[cols.index("type")]) <= len(types):
                    raise ValueError("LAMMPS type missing from type_symbols")
            if len(set(ids)) != n_atoms or (identity is not None and sorted(ids) != identity):
                raise ValueError("unstable LAMMPS atom IDs")
            identity = sorted(ids)
    if frames != timesteps:
        raise ValueError("truncated LAMMPS frame header")
    return frames, identity


def aimd_frames(path, spec, discard, stride, seed, options, analyze):
    from ase.io import iread

    from chem_compute_md.joint_blocks import bind_block_sources, observe_block_sources

    sources = observe_block_sources(path, [path]) if options.get("joint_blocks") else None

    source = Path(path)
    fmt = "vasp-xdatcar" if source.name.startswith("XDATCAR") else "extxyz"
    interval = spec["frame_interval_fs"] * 0.001
    step = spec["step_interval"]
    first = spec["first_step"]
    if interval <= 0 or step <= 0 or not np.isfinite(interval):
        raise ValueError("positive frame and step intervals required")
    xyz = []
    cells = []
    symbols = None
    for frame in iread(source, index=":", format=fmt):
        labels = frame.get_chemical_symbols()
        if not frame.pbc.all() or (symbols and labels != symbols):
            raise ValueError("need consistent atom order and periodic boundary conditions")
        symbols = labels
        if len(symbols) * (len(xyz) + 1) > 5000000:
            raise ValueError("AIMD frame limit exceeded")
        xyz.append(frame.positions * 0.1)
        cells.append(frame.cell.array * 0.1)
    times = spec.get("first_time_ps", 0) + np.arange(len(xyz)) * interval
    start = int(np.searchsorted(times, discard))
    result = analyze(
        times_ps=times[start:], xyz_nm=xyz[start:], boxes_nm=cells[start:], stride=stride, **options
    )
    crop = result.get("shell", {}).get("representative")
    for snap in [*result.get("snapshots", []), *([crop] if crop else [])]:
        i = start + snap["frame"] * stride
        snap.update(
            source_frame=i,
            joined_frame=i,
            source_path=str(path),
            topology=str(path),
            atom_names=[symbols[j] for j in snap["atom_indices"]],
            atom_serials=[None] * len(snap["atom_indices"]),
            step=first + i * step,
            seed=seed,
        )
    if sources is not None:
        bind_block_sources(result, sources, first + np.arange(start, len(xyz)) * step, seed)
    return dict(
        seed=seed, duplicates_removed=0, source_format=fmt, declared_time_grid=spec, **result
    )
