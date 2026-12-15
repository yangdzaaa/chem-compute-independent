"""Unit-explicit conversion of PLUMED scalar records and periodic ASE frames."""

import hashlib
from pathlib import Path

import numpy as np


def colvar_data(spec):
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
    return dict(samples=x.tolist(), rbias_kj_mol=w.tolist()), dict(
        sha256=hashlib.sha256(data).hexdigest(),
        cv=spec["cv"],
        cv_unit=spec["cv_unit"],
        time_range_ps=[float(t[0]), float(t[-1])],
        samples=len(t),
    )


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
