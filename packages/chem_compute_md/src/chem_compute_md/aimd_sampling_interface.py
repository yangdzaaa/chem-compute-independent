"""PBC-aware oxygen coordination, residence and proton-transfer candidates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from ase.geometry import find_mic
from numpy.typing import ArrayLike, NDArray

from .aimd_models import InterfaceOptions
from .interface import _vectors


def _indices(indices, symbols, expected: Literal["O", "H"] | None = None):
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(symbols) for i in indices):
        raise ValueError("atom selections require unique, valid zero-based indices")
    if expected and any(symbols[i] != expected for i in indices):
        raise ValueError(f"expected {expected} at all selected indices")
    return np.asarray(indices, dtype=int)


def _images(
    displacements: NDArray[np.float64], cell: ArrayLike, pbc: Sequence[bool]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if all(pbc):
        vectors = _vectors(displacements, np.asarray(cell))
        return vectors, np.asarray(np.linalg.norm(vectors, axis=-1))
    # A tilted open vector can move ASE's wrapped starting point many
    # periodic repeats away from the nearest image. Let ASE complete only
    # the periodic subspace with orthogonal vectors before its local search.
    periodic_cell = np.where(np.asarray(pbc)[:, None], cell, 0.0)
    vectors, lengths = find_mic(displacements, periodic_cell, pbc)
    return vectors, np.asarray(lengths)


def _distances(positions, cell, pbc, first, second):
    # Vectorize the MIC in bounded tiles.
    batch_size = max(1, 2048 // len(second))
    for start in range(0, len(first), batch_size):
        indices = first[start : start + batch_size]
        displacements = positions[second][None, :, :] - positions[indices][:, None, :]
        _, distances = _images(displacements.reshape(-1, 3), cell, pbc)
        for index, row in zip(indices, distances.reshape(len(indices), -1), strict=True):
            yield int(index), row


class InterfaceAnalysis:
    def __init__(self, options: InterfaceOptions, symbols, pbc):
        self.options = options
        self.pbc = pbc
        self.surface = _indices(options.surface_atoms, symbols)
        self.oxygens = _indices(options.oxygen_atoms, symbols, "O")
        self.hydrogens = _indices(options.hydrogen_atoms, symbols, "H")
        if set(self.surface) & set(self.oxygens):
            raise ValueError("surface and tracked oxygen selections must be disjoint")
        axes = options.surface_cell_axes
        if axes is not None and (axes[0] == axes[1] or not all(pbc[index] for index in axes)):
            raise ValueError("surface area requires two distinct periodic cell axes")
        self.active = {}
        self.protons = {}
        self.residences = []
        self.transfers = []
        self.residence_count = 0
        self.transfer_count = 0
        self.uncertain_assignments = 0
        self.boundary = True
        self.last = None

    def _record_residence(self, atom, start, end, left, right):
        duration = end[1] - start[1] if end[1] is not None and start[1] is not None else None
        self.residence_count += 1
        if len(self.residences) < self.options.event_limit:
            self.residences.append(
                dict(
                    oxygen_atom=atom,
                    first_inside_step=start[0],
                    last_inside_step=end[0],
                    observed_span_fs=duration,
                    left_censored=left,
                    right_censored=right,
                )
            )

    def finish_block(self):
        for atom, (start, left) in self.active.items():
            self._record_residence(atom, start, self.last, left, True)
        self.active.clear()
        self.protons.clear()
        self.boundary = True
        self.last = None

    def _residence_frame(self, inside, current):
        for atom in sorted(self.active.keys() - inside):
            start, left = self.active.pop(atom)
            self._record_residence(atom, start, self.last, left, False)
        for atom in sorted(inside - self.active.keys()):
            self.active[atom] = (current, self.boundary)
        self.boundary = False
        self.last = current

    def _proton_frame(self, hydrogen, owner, step):
        stable, last_stable, candidate, first, count, unknown = self.protons.get(
            hydrogen, (None, None, None, None, 0, 0)
        )
        if owner is None:
            self.uncertain_assignments += 1
            if unknown >= self.options.transfer_max_unknown_frames:
                self.protons.pop(hydrogen, None)
            else:
                self.protons[hydrogen] = stable, last_stable, None, None, 0, unknown + 1
            return False
        if owner == stable:
            self.protons[hydrogen] = stable, step, None, None, 0, 0
            return False
        if owner != candidate:
            candidate, first, count = owner, step, 0
        count += 1
        if count < self.options.transfer_confirmation_frames:
            self.protons[hydrogen] = stable, last_stable, candidate, first, count, 0
            return False
        self.protons[hydrogen] = owner, step, None, None, 0, 0
        if stable is None:
            return False
        self.transfer_count += 1
        if len(self.transfers) < self.options.event_limit:
            self.transfers.append(
                dict(
                    hydrogen_atom=hydrogen,
                    donor_oxygen_atom=stable,
                    acceptor_oxygen_atom=owner,
                    last_donor_step=last_stable,
                    first_acceptor_step=first,
                    confirmed_step=step,
                )
            )
        return True

    def frame(self, positions, cell, step, time_fs, *, reset=False):
        if reset:
            self.finish_block()
        coordination = dict(
            (oxygen, int(np.count_nonzero(distances <= self.options.coordination_cutoff_angstrom)))
            for oxygen, distances in _distances(
                positions, cell, self.pbc, self.oxygens, self.surface
            )
        )
        inside = {atom for atom, count in coordination.items() if count}
        self._residence_frame(inside, (step, time_fs))
        owner_counts = dict.fromkeys(coordination, 0)
        confirmed = 0
        for hydrogen, values in _distances(positions, cell, self.pbc, self.hydrogens, self.oxygens):
            closest = int(np.argmin(values))
            distance = values[closest]
            second = np.partition(values, 1)[1] if len(values) > 1 else math.inf
            owner = None
            if distance <= self.options.oh_cutoff_angstrom and (
                second > distance
                and second - distance >= self.options.oh_assignment_margin_angstrom
            ):
                owner = int(self.oxygens[closest])
                owner_counts[owner] += 1
            confirmed += self._proton_frame(hydrogen, owner, step)
        counts = dict(
            interface_oxygen_count=len(inside),
            surface_coordination_sum=sum(coordination.values()),
            interfacial_water_count=sum(owner_counts[atom] == 2 for atom in inside)
            if len(self.hydrogens)
            else None,
            transfer_confirmations=confirmed if len(self.hydrogens) else None,
        )
        if self.options.surface_cell_axes is not None:
            first, second = self.options.surface_cell_axes
            area = float(np.linalg.norm(np.cross(cell[first], cell[second])))
            counts.update(
                interface_oxygen_per_angstrom2=len(inside) / area,
                interfacial_water_per_angstrom2=(
                    counts["interfacial_water_count"] / area if len(self.hydrogens) else None
                ),
            )
        return counts

    def result(self):
        self.finish_block()
        return dict(
            settings=self.options.model_dump(mode="json"),
            residence_definition="selected oxygen within cutoff of any surface atom at consecutive saves",
            residence_duration_definition="elapsed time between first and last observed inside frames",
            proton_definition="nearest unique selected oxygen within O-H cutoff, with persistent reassignment",
            residence_count=self.residence_count,
            residences=self.residences,
            transfer_count=self.transfer_count if len(self.hydrogens) else None,
            transfer_candidates=self.transfers,
            ambiguous_hydrogen_assignments=self.uncertain_assignments
            if len(self.hydrogens)
            else None,
            transfer_interpretation="geometric_candidate_without_electronic_or_mechanistic_validation",
        )
