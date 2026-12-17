"""Bind a SMILES graph to ordered XYZ candidates before rendering quantum inputs."""

import io
import math
import re

import numpy as np

from .molecular_analysis import identity
from .molecular_irc import _rmsd


def _bonds(molecule):
    return {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for bond in molecule.GetBonds()
    }


def _check_frame(atoms, order, molecule, canonical, numbers, charge, multiplicity):
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    if (
        len(atoms) != len(numbers)
        or any(type(j) is not int for j in order)
        or sorted(order) != list(range(len(numbers)))
    ):
        raise ValueError("candidate_atom_mapping_invalid")
    atoms = atoms[order]
    if atoms.numbers.tolist() != numbers or any(atoms.pbc) or not np.isfinite(atoms.positions).all():
        raise ValueError("candidate_atom_mapping_invalid")
    if atoms.info.get("charge", charge) != charge or atoms.info.get("spin", multiplicity) != multiplicity:
        raise ValueError("candidate_electronic_state_mismatch")

    test = Chem.Mol(molecule)
    conformer = Chem.Conformer(len(numbers))
    for atom_index, xyz in enumerate(atoms.positions):
        conformer.SetAtomPosition(atom_index, xyz.tolist())
    test.AddConformer(conformer)
    measured = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(test))
    if measured is None:
        raise ValueError("candidate_connectivity_unavailable")
    try:
        rdDetermineBonds.DetermineConnectivity(measured)
    except (RuntimeError, ValueError) as exc:
        raise ValueError("candidate_connectivity_unavailable") from exc
    if _bonds(measured) != _bonds(molecule):
        raise ValueError("candidate_connectivity_changed")

    Chem.AssignStereochemistryFrom3D(test, replaceExistingTags=True)
    if Chem.MolToSmiles(Chem.RemoveHs(test), isomericSmiles=True) != canonical:
        raise ValueError("candidate_stereochemistry_changed")
    return atoms


def candidates(raw, parameters):
    from ase.io import iread
    from rdkit import Chem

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
    threshold = parameters["rmsd_angstrom"]
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("positive_rmsd_required")
    kept = []
    maps = parameters.get("atom_maps")
    degeneracies = parameters.get("degeneracies")
    skip_invalid = parameters.get("skip_invalid_frames", False)
    if type(skip_invalid) is not bool:
        raise ValueError("skip_invalid_frames_requires_boolean")
    count = 0
    for i, atoms in enumerate(iread(io.StringIO(raw.decode()), format="extxyz", index=":")):
        count += 1
        if maps is not None and i >= len(maps):
            raise ValueError("per_frame_metadata_count_mismatch")
        if degeneracies is not None and (
            i >= len(degeneracies) or type(degeneracies[i]) is not int or degeneracies[i] < 1
        ):
            raise ValueError("positive_degeneracy_per_frame_required")
        order = list(range(len(z))) if maps is None else maps[i]
        try:
            atoms = _check_frame(atoms, order, mol, canonical, z, q, m)
        except (TypeError, ValueError) as exc:
            if not skip_invalid:
                raise
            yield dict(frame_index=i, status="blocked", reason=str(exc))
            continue
        coords = atoms.positions.tolist()
        candidate_id = identity([canonical, q, m, z, coords])
        row = dict(
            frame_index=i,
            atom_map=order,
            degeneracy=degeneracies[i] if degeneracies is not None else None,
            candidate_id=candidate_id,
            smiles=canonical,
            atomnos=z,
            charge=q,
            multiplicity=m,
        )
        native_sha = atoms.info.get("native_ensemble_sha256")
        native_index = atoms.info.get("native_frame_index")
        if (
            isinstance(native_sha, str) and re.fullmatch("sha256:[a-f0-9]{64}", native_sha)
            and isinstance(native_index, (int, np.integer)) and not isinstance(native_index, bool) and native_index >= 0
        ):
            row["declared_native_frame"] = {"ensemble_sha256": native_sha[7:], "frame_index": int(native_index)}
        for previous, other in kept:
            distance = _rmsd(z, coords, other)
            if distance < threshold:
                row["rmsd_angstrom"] = distance
                row["duplicate_of"] = previous
                break
        else:
            kept.append((candidate_id, coords))
            row["coordinates"] = "\n".join(
                f"{s} {x:.10f} {y:.10f} {v:.10f}"
                for s, (x, y, v) in zip(atoms.symbols, coords, strict=True)
            )
        yield row
    if not count:
        raise ValueError("no_candidates")
    if any(v is not None and len(v) != count for v in (maps, degeneracies)):
        raise ValueError("per_frame_metadata_count_mismatch")
