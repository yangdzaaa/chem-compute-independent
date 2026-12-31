"""Contiguous, source-bound displacement of AIMD atoms and declared molecules."""

import json
from collections import Counter, defaultdict
from itertools import pairwise
from typing import Any

import numpy as np
from ase.data import atomic_masses, atomic_numbers

from .aimd_lag import ObservedLagPairs, interval_exceeds
from .aimd_models import DisplacementOptions, MsdFitHandoff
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


def _fit_handoff(selection: MsdFitHandoff, bins: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass actual lags, not bin edges, to the separate descriptive fit."""
    selected = bins[selection.first_bin : selection.last_bin + 1]
    empty = [selection.first_bin + i for i, row in enumerate(selected) if not row["pairs"]]
    if empty:
        return dict(status="unavailable", reason="empty_lag_bins", empty_bins=empty)
    times = [row["mean_observed_lag_fs"] for row in selected]
    if any(right <= left for left, right in pairwise(times)):
        return dict(status="unavailable", reason="unresolved_observed_lags")
    return dict(
        status="prepared",
        tool="md_analysis_diffusion_from_msd",
        selection=selection.model_dump(),
        pairs_per_bin=[row["pairs"] for row in selected],
        interpretation="total_xyz_msd_equal_bin_fit_not_independent_pairs_or_diffusion_evidence",
        arguments=dict(
            time=times,
            msd=[row["element_msd_angstrom2"][selection.element] for row in selected],
            dimensions=3,
            time_unit="fs",
            msd_unit="angstrom^2",
            fit_start=times[0],
            fit_end=times[-1],
        ),
    )


class _LagMSD:
    """Accumulate observed lag bins without joining across trajectory gaps."""

    def __init__(self, edges, groups, natoms):
        self.edges = np.asarray(edges)
        self.groups = groups
        self.history = ObservedLagPairs(edges, natoms, "msd")
        self.pairs = np.zeros(len(edges) - 1, dtype=np.int64)
        self.lag_sum = np.zeros(len(self.pairs))
        self.msd_sum = {name: np.zeros(len(self.pairs)) for name in groups}

    def end_block(self):
        self.history.clear()

    def add(self, time, displacement):
        observed = self.history.append(time, displacement.copy())
        if observed is not None:
            bins, lags, origins = observed
            self.pairs += np.bincount(bins, minlength=len(self.pairs))
            self.lag_sum += np.bincount(bins, weights=lags, minlength=len(self.pairs))
            squared = np.square(displacement - origins).sum(axis=2)
            for name, atoms in self.groups.items():
                self.msd_sum[name] += np.bincount(
                    bins, weights=squared[:, atoms].mean(axis=1), minlength=len(self.pairs)
                )

    def report(self, fit: MsdFitHandoff | None) -> dict[str, Any]:
        result: dict[str, Any] = dict(
            weighting="equal_weight_per_observed_pair_within_each_contiguous_block",
            diffusion_coefficient_status="not_evaluated",
            bins=[
                dict(
                    lag_interval_fs=self.edges[index : index + 2].tolist(),
                    pairs=int(count),
                    mean_observed_lag_fs=float(self.lag_sum[index] / count) if count else None,
                    element_msd_angstrom2={
                        name: float(values[index] / count) if count else None
                        for name, values in self.msd_sum.items()
                    },
                )
                for index, count in enumerate(self.pairs)
            ],
        )
        if fit is not None:
            result["fit_handoff"] = _fit_handoff(fit, result["bins"])
        return result


def _measure(rows, request, active, symbols, pbc, molecules, masses, surface, reference, weights):
    check_cell = _cell_checks(pbc)
    remove_affine = request.coordinate_frame == "remove_cell_affine"
    groups = defaultdict(list)
    for offset, atom in enumerate(active):
        groups[symbols[atom]].append(offset)
    if request.msd_fit_handoff and request.msd_fit_handoff.element not in groups:
        raise ValueError("msd_fit_handoff element is not in the active atom selection")
    msd = (
        _LagMSD(request.msd_lag_edges_fs, groups, len(active)) if request.msd_lag_edges_fs else None
    )
    observed_atoms = np.concatenate((active, reference))
    exclusions, affinity = Counter(), defaultdict(Counter)
    anchors = np.array([indices[0] for indices, _ in molecules.values()], dtype=int)
    previous = first_row = last_row = None
    total = np.zeros((len(active), 3))
    drift = np.zeros(3)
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
                        **(
                            {"reference_displacement_angstrom": drift.tolist()}
                            if len(reference)
                            else {}
                        ),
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
        drift.fill(0)
        affinity.clear()
        intervals = 0
        if msd is not None:
            msd.end_block()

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
        point = (step, time, xyz[observed_atoms], cell)
        change, reason = None, None
        if previous is not None:
            dt = time - previous[1]
            if row["gap_before"]:
                reason = "source_gap"
            elif dt <= 0 or interval_exceeds(previous[1], time, request.max_interval_fs):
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
            active_change = change[: len(active)]
            if len(reference):
                shift = np.average(change[len(active) :], axis=0, weights=weights)
                drift += shift
                active_change = active_change - shift
            total += active_change
            intervals += 1
            used_intervals += 1
        if msd is not None:
            msd.add(time, total)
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
        **({"lag_msd": msd.report(request.msd_fit_handoff)} if msd is not None else {}),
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
        reference = _indices(request.drift_reference_atoms, symbols)
        if np.intersect1d(active, reference).size:
            raise ValueError(
                "drift reference atoms must be disjoint from active displacement atoms"
            )
        observed = set(active) | set(reference)
        if any(
            index not in observed or mass <= 0 for index, mass in request.mass_overrides_amu.items()
        ):
            raise ValueError(
                "mass overrides require positive masses for active or drift reference atoms"
            )

        def masses_for(indices):
            return np.array(
                [
                    request.mass_overrides_amu.get(
                        atom, atomic_masses[atomic_numbers[symbols[atom]]]
                    )
                    for atom in indices
                ]
            )

        masses = masses_for(active)
        weights = masses_for(reference)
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
            **(
                {
                    "drift_reference": dict(
                        atom_indices=reference.tolist(), masses_amu=weights.tolist()
                    )
                }
                if len(reference)
                else {}
            ),
            source_segments=meta["segments"],
            **_measure(
                rows,
                request,
                active,
                symbols,
                meta["pbc"],
                molecules,
                masses,
                surface,
                reference,
                weights,
            ),
        )
