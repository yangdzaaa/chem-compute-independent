"""Bind a SMILES graph to ordered XYZ candidates before rendering quantum inputs."""

import io
import math

import numpy as np

from .molecular_analysis import identity
from .molecular_irc import _rmsd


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
    for i, atoms in enumerate(iread(io.StringIO(raw.decode()), format="extxyz", index=":")):
        order = list(range(len(z)))
        if maps is not None:
            if (
                i >= len(maps)
                or len(atoms) != len(z)
                or any(type(j) is not int for j in maps[i])
                or sorted(maps[i]) != order
            ):
                raise ValueError("candidate_atom_mapping_invalid")
            order = maps[i]
            atoms = atoms[order]
        if degeneracies is not None and (
            i >= len(degeneracies) or type(degeneracies[i]) is not int or degeneracies[i] < 1
        ):
            raise ValueError("positive_degeneracy_per_frame_required")
        if atoms.numbers.tolist() != z or any(atoms.pbc) or not np.isfinite(atoms.positions).all():
            raise ValueError("candidate_atom_mapping_invalid")
        if atoms.info.get("charge", q) != q or atoms.info.get("spin", m) != m:
            raise ValueError("candidate_electronic_state_mismatch")
        test = Chem.Mol(mol)
        conf = Chem.Conformer(len(z))
        for j, xyz in enumerate(atoms.positions):
            conf.SetAtomPosition(j, xyz.tolist())
        test.AddConformer(conf)
        Chem.AssignStereochemistryFrom3D(test, replaceExistingTags=True)
        if Chem.MolToSmiles(Chem.RemoveHs(test), isomericSmiles=True) != canonical:
            raise ValueError("candidate_stereochemistry_changed")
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
    if not kept:
        raise ValueError("no_candidates")
    if any(v is not None and len(v) != i + 1 for v in (maps, degeneracies)):
        raise ValueError("per_frame_metadata_count_mismatch")
