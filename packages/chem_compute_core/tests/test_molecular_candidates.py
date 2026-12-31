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


def test_connectivity_failure_can_be_isolated_from_other_frames():
    params = dict(smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.1)
    good = b"3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
    broken = good.replace(b"H 0.96", b"H 7.96")
    with pytest.raises(ValueError, match="candidate_connectivity_changed"):
        list(candidates(good + broken, params))
    first, failed, last = candidates(good + broken + good, dict(params, skip_invalid_frames=True))
    assert failed == {"frame_index": 1, "status": "blocked", "reason": "candidate_connectivity_changed"}
    assert last["duplicate_of"] == first["candidate_id"]


def test_native_frame_inventory_does_not_imply_statistical_degeneracy():
    digest = "1" * 64
    raw = (
        '3\nnative_ensemble_sha256="sha256:' + digest + '" native_frame_index=4 charge=0 spin=1\n'
        'O 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n'
    ).encode()
    (row,) = candidates(raw, dict(smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.1))
    assert row["declared_native_frame"] == {"ensemble_sha256": digest, "frame_index": 4}
    assert row["degeneracy"] is None


def test_followup_checks_exactly_one_geometry_without_a_deduplication_threshold():
    params = dict(smiles="[OH]", charge=0, multiplicity=2)
    frame = b"2\nOH\nO 0 0 0\nH 0.97 0 0\n"
    only, = candidates(frame, params, single_frame=True)
    original, = candidates(frame, dict(params, rmsd_angstrom=0.1))
    assert only == original
    with pytest.raises(ValueError, match="one_optimized_geometry_required"):
        list(candidates(frame + frame, params, single_frame=True))


def test_reviewed_native_frame_numbers_and_charge_survive_a_filtered_ensemble():
    import hashlib

    from chem_compute_core.molecular_candidates import reviewed_candidates

    def frame(i, d, *, charge=1, units="angstrom"):
        return (
            f'2\nnative_ensemble_sha256="sha256:{"7" * 64}" native_frame_index={i} '
            f'charge={charge} spin=3 units={units}\nO 0 0 0\nH {d} 0 0\n'
        ).encode()

    params = dict(smiles="[OH+]", charge=1, multiplicity=3, rmsd_angstrom=0.005, skip_invalid_frames=True)
    raw = frame(9, 0.97) + frame(12, 1.0, charge=-1) + frame(15, 1.01, units="bohr") + frame(31, 1.03)
    digest = hashlib.sha256(raw).hexdigest()
    rows, meta = reviewed_candidates(raw, digest, dict(params, review_only=True))
    assert meta["selection"]["frame_indices"] == [0, 3]
    assert rows[1]["reason"] == "candidate_electronic_state_mismatch" and rows[2]["status"] == "blocked"
    meta["selection"]["frame_indices"] = [3]
    selected, _ = reviewed_candidates(raw, digest, dict(params, selection=meta["selection"]))
    assert selected[0]["frame_index"] == 3
    assert selected[0]["declared_native_frame"] == {"ensemble_sha256": "7" * 64, "frame_index": 31}
    assert "screening_energy" not in selected[0] and selected[0]["degeneracy"] is None
    with pytest.raises(ValueError, match="candidate_review_revision_mismatch"):
        reviewed_candidates(raw, digest, dict(params, selection=meta["selection"], rmsd_angstrom=0.01))
    ambiguous = raw + frame(31, 1.04)
    with pytest.raises(ValueError, match="duplicate_declared_native_frame"):
        reviewed_candidates(ambiguous, hashlib.sha256(ambiguous).hexdigest(), dict(params, review_only=True))


def test_xtb_review_preserves_printed_energy_without_using_it_as_thermal_evidence():
    import hashlib

    from chem_compute_core.molecular_candidates import reviewed_candidates

    def read(comment, unit):
        raw = f"2\n{comment}\nO 0 0 0\nH 0.97 0 0\n".encode()
        params = dict(smiles="[OH]", charge=0, multiplicity=2, rmsd_angstrom=0.01,
                      review_only=True, screening_energy_unit=unit)
        return reviewed_candidates(raw, hashlib.sha256(raw).hexdigest(), params)[0][0]

    row = read("energy: -4.152D+00 Eh gnorm: 0.003 xtb: synthetic", "hartree")
    assert row["screening_energy"] == {"printed": "-4.152D+00", "unit": "hartree",
                                       "value": -4.152, "unit_source": "printed"}
    assert "g_hartree" not in row and "weight" not in row
    for comment, unit in (("-4.0 eV", "hartree"), ("frame 12", "eV"), ("-1e999", "hartree"), ("-4.0", "Bohr")):
        with pytest.raises(ValueError, match="native_screening_energy"):
            read(comment, unit)
