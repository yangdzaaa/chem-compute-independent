"""Read measured atomic currents from fixed-volume project LAMMPS dumps."""

from __future__ import annotations

import hashlib
import math
from array import array
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray

from .online import analysis_times, grid_start
from .thermo_log import _conversion
from .trajectory_stream import _identity

Array = NDArray[np.float64]


def fixed_charge_digest(order: Iterable[tuple[int, int]], charges: Array) -> str:
    """Compare project data to ordinary LAMMPS custom dumps at their default precision."""
    digest = hashlib.sha256()
    for (atom_id, atom_type), q in zip(order, charges, strict=True):
        digest.update(f"{atom_id} {atom_type} {q or 0:.6g}\n".encode("ascii"))
    return digest.hexdigest()


def _box(read: Callable[[], str]) -> Array:
    from ase.io.lammpsrun import construct_cell

    header = read().split()
    tags = header[3:-3]
    if (
        header[:3] != ["ITEM:", "BOX", "BOUNDS"]
        or header[-3:] != ["pp"] * 3
        or tags not in ([], ["xy", "xz", "yz"])
    ):
        raise ValueError("require periodic orthogonal or restricted triclinic LAMMPS box")
    bounds = np.asarray([read().split() for _ in range(3)], float)
    if bounds.shape != (3, 3 if tags else 2) or not np.isfinite(bounds).all():
        raise ValueError("invalid LAMMPS box bounds")
    assemble: Callable[[Array, Array], tuple[Array, Array]] = construct_cell
    cell, origin = assemble(bounds[:, :2].ravel(), bounds[:, 2] if tags else np.zeros(3))
    if np.any(np.diag(cell) <= 0):
        raise ValueError("invalid LAMMPS cell")
    return np.asarray(np.vstack([cell, origin]) * 0.1, dtype=float)


def _frames(
    handle: BinaryIO, update: Callable[[bytes], None], count: int, units: str
) -> Iterator[tuple[int, Array, list[tuple[int, int]], Array]]:
    def read() -> str:
        line = handle.readline()
        update(line)
        return line.decode("ascii")

    for line in iter(read, ""):
        if line.strip() == "ITEM: UNITS":
            if read().strip() != units:
                raise ValueError("dump units disagree with native clock")
            line = read()
        if line.strip() != "ITEM: TIMESTEP":
            raise ValueError("require standard custom dump with timestep records")
        step = int(read())
        if read().strip() != "ITEM: NUMBER OF ATOMS" or int(read()) != count:
            raise ValueError("atom count differs from declared full system")
        box = _box(read)
        header = read().split()
        fields = header[2:]
        names = ["id", "type", "q", "vx", "vy", "vz", "x", "y", "z"]
        if (
            header[:2] != ["ITEM:", "ATOMS"]
            or len(set(fields)) != len(fields)
            or not set(names) <= set(fields)
        ):
            raise ValueError("require custom dump id type x y z q vx vy vz")
        i, j, *columns = [fields.index(name) for name in names]
        atoms: dict[int, tuple[int, list[float]]] = {}
        for _ in range(count):
            row = read().split()
            if len(row) != len(fields):
                raise ValueError("truncated LAMMPS current frame")
            key, kind = int(row[i]), int(row[j])
            if min(key, kind) <= 0 or key in atoms:
                raise ValueError("invalid LAMMPS atom ID or type")
            atoms[key] = (kind, [float(row[k]) for k in columns])
        order = [(key, atoms[key][0]) for key in sorted(atoms)]
        values = np.array([atoms[key][1] for key, _ in order])
        if not np.isfinite(values).all():
            raise ValueError("invalid position, velocity or charge")
        yield step, box, order, values


def current_inputs(file: Callable[[str], Path], source: JsonDict) -> tuple[JsonDict, JsonDict]:
    """Join adjacent fixed-grid segments, retaining only current vectors and one boundary."""
    segments = [source, *source.get("continuations", [])]
    paths = [file(item["trajectory"]) for item in segments]
    stamps = [_identity(path) for path in paths]
    native = source["native"]
    units = native["engine"].removeprefix("lammps_")
    unit_ps = _conversion("Time", units)[1]
    dt = Fraction(str(native["dt"])) * Fraction(str(unit_ps))
    gap = native["step_interval"]
    count = source["particles"]
    first = native["first_step"]
    if not 2 <= count <= 250000 or dt <= 0 or gap < 1:
        raise ValueError("invalid LAMMPS particles or native clock")
    limit = min(250000, 5_000_000 // count)
    records = []
    current = array("d")
    groups: dict[str, array[float]] = {}
    members: dict[str, NDArray[np.int64]] = {}
    charges = None
    prepared = source.get("prepared_fixed_charge_sha256")
    previous = None
    box = None
    identity = None
    size = 0
    positions = 0
    for item, path in zip(segments, paths, strict=True):
        spec = item["native"]
        if spec != {**native, "first_step": spec["first_step"]}:
            raise ValueError("inconsistent LAMMPS segment clocks or units")
        rows = 0
        shared = False
        periodic = False
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for step, cell, order, values in _frames(handle, digest.update, count, units):
                if step != spec["first_step"] + rows * gap:
                    raise ValueError("missing or repeated LAMMPS dump step")
                rows += 1
                positions += count
                if positions > 5_000_000:
                    raise ValueError("LAMMPS dumps exceed 5 million particle records")
                if charges is None:
                    box, identity, charges = cell, order, values[:, 0].copy()
                    if not np.any(charges) or abs(math.fsum(charges)) > 1e-6:
                        raise ValueError("require a neutral system with nonzero charges")
                    if prepared and fixed_charge_digest(order, charges) != prepared:
                        raise ValueError(
                            "dump differs from prepared LAMMPS IDs, types or fixed charges"
                        )
                    if source.get("by_atom_type"):
                        types = np.asarray([v for _, v in order])
                        labels = np.unique(types)
                        if not 2 <= len(labels) <= 32:
                            raise ValueError("need 2-32 atom types for current decomposition")
                        members = {f"type_{k}": np.flatnonzero(types == k) for k in labels}
                        limit = min(limit, 1_000_000 // len(members))
                        groups = {name: array("d") for name in members}
                if order != identity or not np.array_equal(charges, values[:, 0]):
                    raise ValueError("atom IDs, types and charges must remain fixed")
                if box is None or not np.array_equal(cell, box):
                    raise ValueError("require a constant LAMMPS box")
                if rows == 1 and previous is not None and step == first + (size - 1) * gap:
                    # Reading a restart may move x,y,z into an equivalent
                    # image. Unlike positions, velocities must agree exactly.
                    from .trajectory_sources import _same_lammps_image

                    if not np.array_equal(values[:, :4], previous[:, :4]):
                        raise ValueError("inconsistent LAMMPS restart boundary velocities")
                    if not np.array_equal(values[:, 4:], previous[:, 4:]):
                        periodic = _same_lammps_image(
                            previous[:, 4:] * 0.1, values[:, 4:] * 0.1, cell[:3]
                        )
                        if not periodic:
                            raise ValueError("inconsistent LAMMPS restart boundary positions")
                    shared = True
                    continue
                if step != first + size * gap:
                    raise ValueError("missing or overlapping LAMMPS segment interval")
                if size >= limit:
                    raise ValueError(f"at most {limit} unique current samples for this system")
                # LAMMPS real: angstrom/fs. Metal: angstrom/ps.
                velocity = values[:, 1:4] * (0.1 / unit_ps)
                current.extend(charges @ velocity)
                for name, indices in members.items():
                    groups[name].extend(charges[indices] @ velocity[indices])
                previous = values
                size += 1
        if rows <= int(shared) or first + (size - 1) * gap != item["expected_last_step"]:
            raise ValueError("empty, repeated or incomplete LAMMPS segment")
        sha = digest.hexdigest()
        records.append(
            dict(
                source_sha256=sha,
                records=rows,
                shared_boundary=shared,
                periodic_restart=periodic,
                first_step=spec["first_step"],
                last_step=item["expected_last_step"],
            )
        )
    if stamps != [_identity(path) for path in paths]:
        raise ValueError("trajectory changed during current analysis")
    if charges is None or box is None:
        raise ValueError("no LAMMPS current samples")
    start = max(0, grid_start(source.get("production_start_ps", 0), first * dt, gap * dt))
    if start >= size:
        raise ValueError("start time excludes all current samples")
    times = analysis_times(np.arange(start, size), {"origin_ps": first * dt, "dt_ps": gap * dt})
    volume = float(np.linalg.det(box[:3]))

    def selected(a: array[float]) -> Array:
        return np.frombuffer(a, dtype=np.float64).reshape(size, 3)[start:]

    result: JsonDict = dict(
        time_ps=times, observable=selected(current), observable_unit="e_nm_ps", volume_nm3=volume
    )
    info: JsonDict = dict(
        native=native,
        source_format="lammps-dump",
        particles=count,
        net_charge_e=math.fsum(charges),
        current_history_sha256=hashlib.sha256(
            np.ascontiguousarray(np.frombuffer(current, dtype=np.float64), dtype="<f8")
        ).hexdigest(),
        ordered_charges_sha256=hashlib.sha256(charges.astype("<f8")).hexdigest(),
        ordered_ids_types_sha256=hashlib.sha256(str(identity).encode()).hexdigest(),
        segments=records,
        volume_nm3=volume,
        cell_nm=box[:3].tolist(),
        step_range=[first + start * gap, first + (size - 1) * gap],
        selected_rows=size - start,
        observed_window_ps=[float(times[0]), float(times[-1])],
        row_count=size,
        sample_interval_ps=float(gap * dt),
        velocity_unit="angstrom/fs" if units == "real" else "angstrom/ps",
        charge_unit="e",
        current_unit="e nm/ps",
        scope="All fixed charges times recorded velocities, not a current density. Time from step times dt; position images do not determine velocities. Check full-system selection, clock, equilibrium, ensemble and sampling separately.",
    )
    if prepared:
        info["prepared_fixed_charge_sha256"] = prepared
        info["prepared_charge_check"] = (
            "Sorted IDs, types and fixed charges matched data at six significant digits. "
            "Currents use measured dump values, unchanged and checked in every frame."
        )
    if groups:
        result["current_contributors"] = {key: selected(a) for key, a in groups.items()}
        info["contributor_basis"] = (
            "LAMMPS atom types, not molecules or self terms. Cross terms include both directions."
        )
    return result, info
