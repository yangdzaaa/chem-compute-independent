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
    for i, atoms in enumerate(iread(io.StringIO(raw.decode()), format="extxyz", index=":")):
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
            candidate_id=candidate_id,
            smiles=canonical,
            atomnos=z,
            charge=q,
            multiplicity=m,
        )
        for previous, other in kept:
            if _rmsd(z, coords, other) < threshold:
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
