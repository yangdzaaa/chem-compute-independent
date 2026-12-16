"""Contiguous, source-bound displacement of AIMD atoms and declared molecules."""

import json
import math
from collections import Counter, defaultdict

import numpy as np
from ase.data import atomic_masses, atomic_numbers

from .aimd_models import DisplacementOptions
from .aimd_sampling_interface import _distances, _indices
from .aimd_trajectory import trajectory_metadata, trajectory_snapshot
from .aimd_vibrations import _cell_checks, _interval_displacement


def _molecules(request, active, symbols):
    offsets = {index: offset for offset, index in enumerate(active)}
    assigned = set()
    molecules = {}
    for name, atoms in request.molecules.items():
        indices = _indices(atoms, symbols).tolist()
        if (
            not name.strip()
            or len(name) > 80
            or not indices
            or not set(indices) <= offsets.keys()
            or assigned.intersection(indices)
        ):
            raise ValueError(
                "molecules require distinct active indices and a bounded nonempty name"
            )
        assigned.update(indices)
        molecules[name] = (indices, np.array([offsets[index] for index in indices]))
    return molecules


def _endpoint(row):
    return {
        key: row[key]
        for key in ("step", "time_fs", "segment", "native_step", "source_frame", "scf")
    }


def _measure(rows, request, active, symbols, pbc, molecules, masses, surface):
    check_cell = _cell_checks(pbc)
    remove_affine = request.coordinate_frame == "remove_cell_affine"
    groups = defaultdict(list)
    for offset, atom in enumerate(active):
        groups[symbols[atom]].append(offset)
    exclusions, affinity = Counter(), defaultdict(Counter)
    anchors = np.array([indices[0] for indices, _ in molecules.values()], dtype=int)
    previous = first_row = last_row = None
    total = np.zeros((len(active), 3))
    blocks = []
    block_count = used_intervals = intervals = 0
    maximum_span = 0.0

    def finish():
        nonlocal block_count, intervals, maximum_span
        if intervals:
            block_count += 1
            span = last_row["time_fs"] - first_row["time_fs"]
            maximum_span = max(span, maximum_span)
            if request.block_offset < block_count <= request.block_offset + request.block_limit:
                blocks.append(
                    dict(
                        first=_endpoint(first_row),
                        block_index=block_count - 1,
                        last=_endpoint(last_row),
                        duration_fs=span,
                        intervals=intervals,
                        elements={
                            name: dict(
                                atoms=len(indices),
                                mean_vector_angstrom=total[indices].mean(axis=0).tolist(),
                                mean_squared_angstrom2=float(
                                    np.square(total[indices]).sum(axis=1).mean()
                                ),
                            )
                            for name, indices in groups.items()
                        },
                        molecules={
                            name: dict(
                                center_of_mass_vector_angstrom=np.average(
                                    total[indices], axis=0, weights=masses[indices]
                                ).tolist(),
                                observed_anchor_layers=dict(affinity[name]),
                            )
                            for name, (_, indices) in molecules.items()
                        },
                    )
                )
        total.fill(0)
        affinity.clear()
        intervals = 0

    for row in rows:
        step, time = row["step"], row["time_fs"]
        if time is None or (
            row["scf"] != "converged" and (request.converged_only or row["scf"] != "unknown")
        ):
            exclusions["missing_time" if time is None else "scf_policy"] += 1
            finish()
            previous = None
            continue
        frame = json.loads(row["structure"])
        xyz = np.asarray(frame["positions_angstrom"])
        cell = np.asarray(frame["cell_angstrom"])
        point = (step, time, xyz[active], cell)
        change, reason = None, None
        if previous is not None:
            dt = time - previous[1]
            if row["gap_before"]:
                reason = "source_gap"
            elif dt <= 0 or (
                dt > request.max_interval_fs
                and not math.isclose(dt, request.max_interval_fs, rel_tol=1e-12)
            ):
                reason = "time_interval_outside_bound"
            else:
                change, reason = _interval_displacement(
                    previous,
                    point,
                    pbc,
                    request.max_displacement_angstrom,
                    remove_affine,
                    check_cell,
                )
        if reason:
            exclusions[reason] += 1
        if change is None:
            finish()
            first_row = row
        else:
            total += change
            intervals += 1
            used_intervals += 1
        if len(surface):
            for name, (_, distances) in zip(
                molecules, _distances(xyz, cell, pbc, anchors, surface), strict=True
            ):
                near = min(distances) <= request.surface_cutoff_angstrom
                affinity[name]["interface" if near else "outside"] += 1
        previous, last_row = point, row
    finish()
    return dict(
        status="ok" if used_intervals else "insufficient_contiguous_intervals",
        blocks=blocks,
        block_count=block_count,
        block_page=dict(
            offset=request.block_offset,
            count=block_count,
            limit=request.block_limit,
            next_offset=request.block_offset + request.block_limit
            if request.block_limit and request.block_offset + request.block_limit < block_count
            else None,
        ),
        contiguous_intervals=used_intervals,
        max_observed_block_duration_fs=maximum_span,
        exclusions=dict(exclusions),
    )


def analyze_aimd_displacement(store_path, options, *, check_source=None):
    request = DisplacementOptions.model_validate(options)
    with trajectory_snapshot(store_path, check_source=check_source) as connection:
        meta = trajectory_metadata(connection, extent=False)
        symbols = meta["symbols"]
        active = _indices(
            request.atoms if request.atoms is not None else range(len(symbols)), symbols
        )
        if not 0 < len(active) <= 2048:
            raise ValueError("displacement requires between 1 and 2048 active atoms")
        surface = _indices(request.surface_atoms, symbols)
        if np.intersect1d(active, surface).size:
            raise ValueError(
                "surface reference atoms must be excluded from active displacement atoms"
            )
        molecules = _molecules(request, active, symbols)
        if any(
            index not in active or mass <= 0 for index, mass in request.mass_overrides_amu.items()
        ):
            raise ValueError("mass overrides require positive masses for active atoms")
        masses = np.array(
            [
                request.mass_overrides_amu.get(atom, atomic_masses[atomic_numbers[symbols[atom]]])
                for atom in active
            ]
        )
        rows = connection.execute(
            "SELECT step, time_fs, segment, native_step, source_frame, structure, scf, gap_before "
            "FROM frames WHERE step BETWEEN ? AND ? ORDER BY step",
            request.sql_args(),
        )
        return dict(
            schema_version="chem.compute.md.aimd-displacement.v1",
            scientific_qualification="not_evaluated",
            settings=request.model_dump(mode="json"),
            molecule_identity={
                name: dict(
                    atom_indices=indices,
                    symbols=[symbols[index] for index in indices],
                    anchor_atom=indices[0],
                    masses_amu=masses[offsets].tolist(),
                )
                for name, (indices, offsets) in molecules.items()
            },
            source_segments=meta["segments"],
            **_measure(rows, request, active, symbols, meta["pbc"], molecules, masses, surface),
        )
