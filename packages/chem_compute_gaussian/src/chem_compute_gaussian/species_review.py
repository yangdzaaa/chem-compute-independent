"""Compare a molecular trajectory to one independently pinned, ordered reference."""

from __future__ import annotations

import hashlib
import io
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chem_compute_core.runtime_support import object_schema

from .state_values import explicit_state

if TYPE_CHECKING:
    from ase import Atoms

Record = dict[str, Any]
_INDEX = {"type": "integer", "minimum": 0, "maximum": 127}
REFERENCE_SCHEMA = object_schema({
    "path": {"type": "string", "minLength": 1, "description": "Single XYZ within project_root."},
    "sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
    "atom_map": {
        "type": "array", "items": _INDEX, "minItems": 1, "maxItems": 128, "uniqueItems": True,
        "description": "Zero-based reference index to physical row of the candidate, shared across frames.",
    },
    "charge": {"type": "integer"}, "multiplicity": {"type": "integer", "minimum": 1},
    "measures": {"type": "array", "maxItems": 16, "items": object_schema({
        "atoms": {"type": "array", "items": _INDEX, "minItems": 2, "maxItems": 4, "uniqueItems": True},
        "max_abs_delta": {"type": "number", "minimum": 0, "description": "Angstrom for distances, degrees otherwise."},
    }, required=["atoms"])},
}, required=["path", "sha256", "atom_map", "charge", "multiplicity"])


def _measure(atoms: Atoms, sites: list[int]) -> float:
    # ASE's dihedral is in [0, 360). Linear torsions have no direction.
    methods: dict[int, Callable[..., float]] = {
        2: atoms.get_distance, 3: atoms.get_angle, 4: atoms.get_dihedral,
    }
    value = float(methods[len(sites)](*sites))
    if not math.isfinite(value):
        raise ValueError("undefined_internal_coordinate")
    return value


def connectivity(numbers: list[int], expected: list[list[int]], frame: Atoms, scale: float) -> Record:
    """Retain the common IRC classification, separating H moves from anchor changes."""
    from chem_compute_core.molecular_irc import molecular_bonds, species_changes

    observed = frame.numbers.tolist()
    if observed != numbers:
        return species_changes(numbers, expected, observed, [])
    bonds = molecular_bonds(numbers, frame.positions, scale)
    return _bond_changes(numbers, expected, bonds)


def _bond_changes(numbers: list[int], expected: list[list[int]], bonds: list[list[int]]) -> Record:
    from chem_compute_core.molecular_irc import species_changes

    change = species_changes(numbers, expected, numbers, bonds)
    change["observed_bonds"] = bonds
    if change["status"] == "same_connectivity":
        return change

    def owners(edges: list[list[int]]) -> dict[int, list[int]]:
        contacts: dict[int, list[int]] = {}
        for i, j in edges:
            if numbers[i] == 1:
                contacts.setdefault(i, []).append(j)
            if numbers[j] == 1:
                contacts.setdefault(j, []).append(i)
        return contacts

    before, after = owners(expected), owners(bonds)
    transfers = []
    for h, original in before.items():
        current = after.get(h, [])
        if (len(original) == len(current) == 1 and original != current
                and numbers[original[0]] != 1 and numbers[current[0]] != 1):
            transfers.append({"hydrogen": h, "donor": original[0], "acceptor": current[0]})
    if transfers:
        change["hydrogen_transfers"] = transfers
        if change["status"] == "attachment_changed":
            change["status"] = "proton_transfer_suspected"
    return change


class SpeciesReference:
    def __init__(self, root: Path, spec: Record, state: tuple[int, int], scale: float):
        from ase.data import chemical_symbols
        from chem_compute_core.molecular_irc import molecular_bonds
        from chem_compute_core.project_structure_io import (
            declared_state,
            particle_columns,
            read_xyz_record,
        )

        path = (root / spec["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in {".xyz", ".extxyz"}:
            raise ValueError("invalid_identity_reference_path")
        if path.stat().st_size > 1 << 20:
            raise ValueError("identity_reference_too_large")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != spec["sha256"].lower():
            raise ValueError("identity_reference_sha256_mismatch")
        atoms, _ = read_xyz_record(content, None)
        numbers = atoms.numbers.tolist()
        if any(atoms.pbc) or atoms.constraints or not 1 <= len(numbers) <= 128 or min(numbers) < 1:
            raise ValueError("invalid_identity_reference_geometry")
        self.requested = dict(charge=state[0], multiplicity=state[1])
        if explicit_state(spec) != state or not declared_state(atoms).items() <= self.requested.items():
            raise ValueError("identity_reference_state_mismatch")
        electrons = sum(numbers) - state[0]
        if electrons < state[1] - 1 or (electrons - state[1] + 1) % 2:
            raise ValueError("identity_reference_electron_parity_mismatch")
        self.mapping: list[int] = spec["atom_map"]
        if any(type(i) is not int for i in self.mapping) or sorted(self.mapping) != list(range(len(numbers))):
            raise ValueError("identity_reference_map_not_bijective")
        self.scale = scale
        self.atoms = atoms
        self.columns = particle_columns(atoms)
        self.bonds = molecular_bonds(numbers, atoms.positions, scale)
        self.measures: list[Record] = []
        for request in spec.get("measures", []):
            sites = request["atoms"]
            if (not 2 <= len(sites) <= 4 or any(type(i) is not int or not 0 <= i < len(atoms) for i in sites)
                    or len(set(sites)) != len(sites)):
                raise ValueError("invalid_internal_coordinate_sites")
            limit = request.get("max_abs_delta")
            if "max_abs_delta" in request and (type(limit) not in (int, float) or not 0 <= limit <= sys.float_info.max):
                raise ValueError("invalid_internal_coordinate_tolerance")
            try:
                value = _measure(atoms, sites)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError("undefined_reference_coordinate") from exc
            self.measures.append(dict(atoms=sites, reference=value, unit="angstrom" if len(sites) == 2 else "degree",
                                      max_abs_delta=limit))
        self.summary = dict(reference_path=str(path), reference_sha256=digest, atom_map=self.mapping,
                            reference_elements=[chemical_symbols[i] for i in numbers], reference_bonds=self.bonds,
                            reference_state=self.requested, bond_scale=scale, index_base=0,
                            reaction_balance="not_assessed", target_graph_eligible=False)

    def compare(self, frame: Atoms, *, native: bool = False) -> Record:
        from chem_compute_core.project_structure_io import declared_state, particle_columns

        if any(frame.pbc) or frame.constraints:
            raise ValueError("periodic_or_constrained_frame")
        same_count = len(frame) == len(self.atoms)
        ordered = frame[self.mapping] if same_count else frame
        issues: list[str] = []
        columns = particle_columns(ordered)
        if (same_count and (columns or not native)
                and any(columns.get(key) != ids for key, ids in self.columns.items())):
            issues.append("ordered_atom_id_missing_or_changed")
        observed = declared_state(frame)
        if not observed.items() <= self.requested.items():
            issues.append("frame_state_mismatch")
        if "ordered_atom_id_missing_or_changed" in issues:
            return dict(status="mapping_unverified", blockers=issues, excluded_from_target=True,
                        balanced=sorted(frame.numbers) == sorted(self.atoms.numbers))
        change = connectivity(self.atoms.numbers.tolist(), self.bonds, ordered, self.scale)
        if change["status"] != "same_connectivity":
            issues.append(str(change["status"]))
        measures = []
        if same_count and ordered.numbers.tolist() == self.atoms.numbers.tolist():
            for item in self.measures:
                sites = item["atoms"]
                try:
                    value = _measure(ordered, sites)
                except (ValueError, ZeroDivisionError):
                    measures.append({**item, "observed": None, "delta": None})
                    issues.append("undefined_internal_coordinate")
                    continue
                delta = value - item["reference"]
                if len(sites) == 4:
                    delta = (delta + 180) % 360 - 180
                measures.append({**item, "observed": value, "delta": delta})
                if item["max_abs_delta"] is not None and abs(delta) > item["max_abs_delta"]:
                    issues.append("geometry_outside_tolerance")
        return dict(**change, measures=measures, blockers=list(dict.fromkeys(issues)), declared_state=observed,
                    excluded_from_target=bool(issues))

    def review(self, content: bytes) -> Record:
        from ase.io import read
        from chem_compute_core.molecular_irc import species_changes
        from chem_compute_core.project_structure_declarations import xyz_header
        from chem_compute_core.project_structure_io import read_xyz_record, xyz_frame_offsets

        frames: list[Record] = []
        previous: list[list[int]] | None = None
        for i, (start, end) in enumerate(xyz_frame_offsets(content)):
            if i >= 128:
                raise ValueError("identity_review_frame_limit")
            block = content[start:end]
            try:
                atoms, _ = read_xyz_record(block, None)
                result = self.compare(atoms)
            except (ValueError, IndexError, OverflowError) as exc:
                result = dict(status="unverified", excluded_from_target=True, blockers=[str(exc)])
                # Removing an atom can break electron parity before the normal
                # reader returns. Recover only the composition, never a geometry
                # that could be selected for calculation.
                if str(exc) == "invalid_electronic_state":
                    damaged = read(io.StringIO(block.decode()), format="extxyz", properties_parser=xyz_header)
                    if not isinstance(damaged, list) and len(damaged) != len(self.atoms):
                        change = species_changes(self.atoms.numbers.tolist(), self.bonds, damaged.numbers.tolist(), [])
                        result.update(change)
            current = result.get("observed_bonds")
            if previous is not None and current is not None and previous != current:
                transition = _bond_changes(self.atoms.numbers.tolist(), previous, current)
                transition.pop("observed_bonds")
                result["change_from_previous"] = dict(**transition, from_frame=i - 1)
            # An unreadable frame or a lost mapping interrupts the sequence.
            previous = current
            frames.append(dict(**result, frame_index=i, target_graph_eligible=False,
                               frame_sha256=hashlib.sha256(block).hexdigest()))
        if not frames:
            raise ValueError("identity_review_empty")
        return {**self.summary, "frames": frames, "excluded_count": sum(f["excluded_from_target"] for f in frames)}
