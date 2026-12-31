"""Bind a SMILES graph to ordered XYZ candidates before rendering quantum inputs."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from .molecular_analysis import identity
from .molecular_irc import _rmsd

if TYPE_CHECKING:
    from ase import Atoms
    from rdkit.Chem.rdchem import Mol


def _bonds(molecule: Mol) -> set[tuple[int, int]]:
    return {
        (
            min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
        )
        for bond in molecule.GetBonds()
    }


def _check_frame(
    atoms: Atoms,
    order: list[int],
    molecule: Mol,
    canonical: str,
    numbers: list[int],
    charge: int,
    multiplicity: int,
) -> Atoms:
    from rdkit import Chem

    from .project_structure_io import bound_sd_record, read_sd_record

    if (
        len(atoms) != len(numbers)
        or any(type(j) is not int for j in order)
        or sorted(order) != list(range(len(numbers)))
    ):
        raise ValueError("candidate_atom_mapping_invalid")
    if bound := bound_sd_record(atoms):
        block, info = bound
        if info["coordinate_dimension"] != 3:
            raise ValueError("candidate_requires_3d_geometry")
        if info["charge"]["value"] != charge or info["spin_multiplicity"]["value"] not in (
            None,
            multiplicity,
        ):
            raise ValueError("candidate_electronic_state_mismatch")
        # Same-element permutations can change bond order and isotope ownership
        # while preserving the unlabelled distance graph.
        source = Chem.RenumberAtoms(read_sd_record(block)[0], order)
        expected_graph = Chem.Mol(molecule)
        for mol in (source, expected_graph):
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(atom.GetIdx() + 1)
        if Chem.MolToSmiles(source, isomericSmiles=True) != Chem.MolToSmiles(
            expected_graph, isomericSmiles=True
        ):
            raise ValueError("candidate_declared_graph_mismatch")
    atoms = atoms[order]
    if (
        atoms.numbers.tolist() != numbers
        or any(atoms.pbc)
        or not np.isfinite(atoms.positions).all()
    ):
        raise ValueError("candidate_atom_mapping_invalid")
    # read_xyz_record already resolves native ensemble spin into multiplicity.
    # Generic XYZ spin has no unique convention and may denote S or 2S.
    for key, expected in (
        ("charge", charge),
        ("multiplicity", multiplicity),
    ):
        declared = atoms.info.get(key, expected)
        if (
            isinstance(declared, (bool, np.bool_))
            or not isinstance(declared, (int, float, np.integer, np.floating))
            or declared != expected
        ):
            raise ValueError("candidate_electronic_state_mismatch")

    test = Chem.Mol(molecule)
    conformer = Chem.Conformer(len(numbers))
    for atom_index, xyz in enumerate(atoms.positions):
        conformer.SetAtomPosition(atom_index, xyz.tolist())
    test.AddConformer(conformer)
    check_xyz_graph(test, canonical)
    return atoms


def check_xyz_graph(molecule: Mol, canonical: str | None = None) -> None:
    """Check ordered connectivity and declared stereo before embedding can replace the input."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    measured = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(molecule))
    if measured is None:
        raise ValueError("candidate_connectivity_unavailable")
    try:
        rdDetermineBonds.DetermineConnectivity(measured)
    except (RuntimeError, ValueError) as exc:
        raise ValueError("candidate_connectivity_unavailable") from exc
    if _bonds(measured) != _bonds(molecule):
        raise ValueError("candidate_connectivity_changed")

    test = Chem.Mol(molecule)
    Chem.AssignStereochemistryFrom3D(test, replaceExistingTags=True)
    if canonical is not None:
        consistent = Chem.MolToSmiles(Chem.RemoveHs(test), isomericSmiles=True) == canonical
    else:
        # Preparation permits an unspecified centre, but not its opposite
        # when the supplied SMILES already fixes the stereochemistry.
        consistent = test.HasSubstructMatch(molecule, useChirality=True)
    if not consistent:
        raise ValueError("candidate_stereochemistry_changed")


def candidates(
    raw: bytes, parameters: dict[str, Any], *, single_frame: bool = False,
) -> Iterator[dict[str, Any]]:
    from rdkit import Chem

    from .project_structure_io import read_xyz_record, xyz_frame_offsets

    mol = Chem.MolFromSmiles(parameters["smiles"])
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("invalid_smiles")
    if any(str(s.specified) == "Unspecified" for s in Chem.FindPotentialStereo(mol)):
        raise ValueError("explicit_stereochemistry_required")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    mol = Chem.AddHs(mol)
    z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    q, m = parameters["charge"], parameters["multiplicity"]
    if (
        type(q) is not int
        or q != Chem.GetFormalCharge(mol)
        or type(m) is not int
        or not 1 <= m <= sum(z) - q + 1
        or (sum(z) - q - m + 1) % 2
    ):
        raise ValueError("smiles_charge_or_multiplicity_mismatch")
    threshold = None if single_frame else parameters["rmsd_angstrom"]
    if not single_frame and (
        threshold is None or type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0
    ):
        raise ValueError("positive_rmsd_required")
    kept: list[tuple[str, int, list[list[float]]]] = []
    maps = parameters.get("atom_maps")
    degeneracies = parameters.get("degeneracies")
    skip_invalid = parameters.get("skip_invalid_frames", False)
    if type(skip_invalid) is not bool:
        raise ValueError("skip_invalid_frames_requires_boolean")
    count = 0
    for i, (start, end) in enumerate(xyz_frame_offsets(raw)):
        if single_frame and i:
            raise ValueError("one_optimized_geometry_required")
        count += 1
        if maps is not None and i >= len(maps):
            raise ValueError("per_frame_metadata_count_mismatch")
        if degeneracies is not None and (
            i >= len(degeneracies) or type(degeneracies[i]) is not int or degeneracies[i] < 1
        ):
            raise ValueError("positive_degeneracy_per_frame_required")
        order = list(range(len(z))) if maps is None else maps[i]
        try:
            atoms, metadata = read_xyz_record(raw[start:end], 0)
            atoms = _check_frame(atoms, order, mol, canonical, z, q, m)
        except (TypeError, ValueError) as exc:
            if not skip_invalid:
                raise
            yield dict(frame_index=i, status="blocked", reason=str(exc))
            continue
        coords = atoms.positions.tolist()
        candidate_id = identity([canonical, q, m, z, coords])
        row: dict[str, Any] = dict(
            frame_index=i,
            atom_map=order,
            degeneracy=degeneracies[i] if degeneracies is not None else None,
            candidate_id=candidate_id,
            smiles=canonical,
            atomnos=z,
            charge=q,
            multiplicity=m,
        )
        if "declared_native_frame" in metadata:
            row["declared_native_frame"] = metadata["declared_native_frame"]
        for previous, previous_frame, other in kept:
            distance = 0.0 if candidate_id == previous else _rmsd(z, coords, other)
            if threshold is not None and distance < threshold:
                row["rmsd_angstrom"] = distance
                row["duplicate_of"] = previous
                row["duplicate_of_frame_index"] = previous_frame
                break
        else:
            kept.append((candidate_id, i, coords))
            row["coordinates"] = "\n".join(
                f"{s} {x:.10f} {y:.10f} {v:.10f}"
                for s, (x, y, v) in zip(atoms.symbols, coords, strict=True)
            )
        yield row
    if not count:
        raise ValueError("no_candidates")
    if any(v is not None and len(v) != count for v in (maps, degeneracies)):
        raise ValueError("per_frame_metadata_count_mismatch")
