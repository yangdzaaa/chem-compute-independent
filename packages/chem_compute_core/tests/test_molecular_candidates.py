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
