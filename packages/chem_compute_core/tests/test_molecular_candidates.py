import pytest
from chem_compute_core.molecular_candidates import candidates
from rdkit import Chem
from rdkit.Chem import AllChem


def test_stereo_duplicate_identity_and_state():
    p = dict(smiles="C[C@H](O)F", charge=0, multiplicity=1, rmsd_angstrom=0.1)
    mol = Chem.AddHs(Chem.MolFromSmiles(p["smiles"]))
    AllChem.EmbedMolecule(mol, randomSeed=22)
    raw = Chem.MolToXYZBlock(mol).encode()
    a, b = list(candidates(raw + raw, p))
    assert b["duplicate_of"] == a["candidate_id"]
    for bad in [
        dict(smiles="C[C@@H](O)F"),
        dict(smiles="CC(O)F"),
        dict(charge=1),
        dict(multiplicity=2),
    ]:
        with pytest.raises(ValueError):
            list(candidates(raw, {**p, **bad}))


def test_rotated_reordered_and_mirrored_frames():
    import numpy as np

    p = dict(smiles="C[C@H](O)F", charge=0, multiplicity=1, rmsd_angstrom=0.01)
    mol = Chem.AddHs(Chem.MolFromSmiles(p["smiles"]))
    AllChem.EmbedMolecule(mol, randomSeed=22)
    raw = Chem.MolToXYZBlock(mol).encode()
    conf = mol.GetConformer()
    for i, (x, y, z) in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(i, (-y + 5, x - 3, z + 1))
    order = list(reversed(range(mol.GetNumAtoms())))
    rotated = Chem.MolToXYZBlock(Chem.RenumberAtoms(mol, order)).encode()
    a, b = list(candidates(raw + rotated, dict(p, atom_maps=[list(reversed(order)), order])))
    assert b["duplicate_of"] == a["candidate_id"]
    for i, v in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(i, v * np.array([-1, 1, 1]))
    with pytest.raises(ValueError, match="stereochemistry"):
        list(candidates(Chem.MolToXYZBlock(mol).encode(), p))
    with pytest.raises(ValueError, match="mapping"):
        list(candidates(raw, dict(p, atom_maps=[[0] * len(order)])))


def test_mapped_stereo_and_spin():
    from chem_compute_core.molecular_irc import check_spin, stereo_sign

    z = [6, 1, 9, 17, 35]
    rec = dict(
        last_angstrom=[[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]],
        bonds=[[0, j] for j in range(1, 5)],
    )
    before = stereo_sign(z, rec, 0)
    rec["last_angstrom"] = [[-x, y, v] for x, y, v in rec["last_angstrom"]]
    assert stereo_sign(z, rec, 0) == -before
    assert check_spin(dict(state=[2, 5], s2=6.01), 0.05)["expected"] == 6
    with pytest.raises(ValueError):
        check_spin(dict(state=[2, 5], s2=6.4), 0.05)
