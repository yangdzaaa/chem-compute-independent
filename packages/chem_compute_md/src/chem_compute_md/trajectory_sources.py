"""Unit-explicit conversion of PLUMED scalar records and periodic ASE frames."""

import hashlib
from pathlib import Path

import numpy as np


def colvar_data(spec, time_range_ps=None):
    path = Path(spec["path"])
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("COLVAR exceeds 32 MiB")
    data = path.read_bytes()
    fields = None
    rows = []
    for line in data.decode().splitlines():
        words = line.split()
        if words[:2] == ["#!", "FIELDS"]:
            if (fields and fields != words[2:]) or len(set(words[2:])) != len(words[2:]):
                raise ValueError("invalid or changing COLVAR header")
            fields = words[2:]
        elif words and not words[0].startswith("#"):
            if not fields or len(words) != len(fields):
                raise ValueError("missing COLVAR header or incomplete record")
            rows.append(
                [float(words[fields.index(key)]) for key in ("time", spec["cv"], spec["bias"])]
            )
    if not spec["bias"].split(".")[-1] == "rbias":
        raise ValueError("need rbias = V-c(t), not instantaneous bias")
    if len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("invalid COLVAR values")
    t, x, w = np.array(rows).T
    t *= dict(fs=0.001, ps=1.0, ns=1000.0)[spec["time_unit"]]
    if np.any(np.diff(t) <= 0) or not np.allclose(np.diff(t), t[1] - t[0]):
        raise ValueError("time reset or uneven COLVAR sampling")
    w *= {"kJ/mol": 1.0, "kcal/mol": 4.184}[spec["energy_unit"]]
    if time_range_ps is not None:
        keep = (t >= time_range_ps[0]) & (t <= time_range_ps[1])
        if keep.sum() < 2:
            raise ValueError("insufficient equilibrated samples")
        t, x, w = t[keep], x[keep], w[keep]
    return dict(samples=x.tolist(), rbias_kj_mol=w.tolist()), dict(
        sha256=hashlib.sha256(data).hexdigest(),
        cv=spec["cv"],
        cv_unit=spec["cv_unit"],
        time_range_ps=[float(t[0]), float(t[-1])],
        samples=len(t),
    )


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
        path = Path(spec["path"]).resolve()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in seen:
            raise ValueError("reused umbrella trajectory")
        seen.add(digest)
        points = []
        for xyz, t, _, box in blocks([path], natoms, 256, None, None, []):
            keep = (t >= time_range[0]) & (t <= time_range[1])
            if not keep.any():
                continue
            disp = xyz[keep, pair[0]] - xyz[keep, pair[1]]
            distance = np.linalg.norm(_vectors(disp, box[keep]), axis=1)
            points.extend(np.column_stack([t[keep], distance]).tolist())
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
                samples=len(points),
                time_range_ps=[points[0][0], points[-1][0]],
                effective_samples=stats.get("effective_sample_count"),
                sampling_status=stats.get("reason", diag.get("reason", stats.get("status"))),
            )
        )
    return rows, sources


def aimd_frames(path, spec, discard, stride, seed, options, analyze):
    from ase.io import iread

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
    for snap in result.get("snapshots", []):
        i = start + snap["frame"] * stride
        snap.update(
            source_frame=i,
            joined_frame=i,
            source_path=str(path),
            topology=str(path),
            atom_names=symbols,
            atom_serials=[None] * len(symbols),
            step=first + i * step,
            seed=seed,
        )
    return dict(
        seed=seed, duplicates_removed=0, source_format=fmt, declared_time_grid=spec, **result
    )
