"""Public RDKit construction to a verified, selected set of Gaussian and ORCA decks."""

import hashlib
import itertools

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from chem_compute_core.molecular_candidates import candidates
from chem_compute_core.project_structure_io import read_sd_record
from rdkit import Chem
from rdkit.Chem import AllChem


@pytest.fixture(scope="module")
def modeling(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("modeling")
    root = tmp_path / "project"
    root.mkdir()
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(root),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    )
    ids = itertools.count(2)

    def invoke(server, tool, **arguments):
        receipt = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(server=server, tool=tool, arguments=arguments),
            next(ids),
        )
        assert receipt["call_status"] == "ok", receipt
        result = receipt["result"]
        return result.get("result", result)

    try:
        initialize_mcp(process)
        yield root, invoke
    finally:
        process.communicate(timeout=20)


def test_from_smiles_and_mmff_sd_selection_to_both_decks(modeling):
    root, invoke = modeling

    def prepare(path, engine, **options):
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            operation="conformer_inputs",
            project_root=str(root),
            engine=engine,
            source_path=path,
            output_stem="ethanol-" + engine,
            parameters=dict(smiles="CCO", charge=0, multiplicity=1, rmsd_angstrom=0.01, **options),
        )

    parent, refined = root / "initial.mol", root / "refined.sdf"
    built = invoke(
        "structure",
        "structure_from_smiles",
        smiles="CCO",
        optimize=False,
        output_path=str(parent),
    )
    assert built["status"] == "ok", built
    selected = invoke(
        "structure", "structure_mmff_optimize", input_path=str(parent), output_path=str(refined)
    )
    assert selected["status"] == "ok", selected
    preview = prepare(parent.name, "gaussian", review_only=True)
    assert preview["status"] == "complete", preview
    assert preview["candidates"][0]["atomnos"] == [6, 6, 8] + [1] * 6
    raw = refined.read_bytes()
    mol = read_sd_record(raw)[0]
    foreign = Chem.AddHs(Chem.MolFromSmiles("COC"))
    assert AllChem.EmbedMolecule(foreign, randomSeed=23) == 0
    foreign = Chem.RenumberAtoms(foreign, [0, 2, 1, 3, 4, 5, 6, 7, 8])
    wrong = Chem.MolToMolBlock(foreign).encode() + b"$$$$\n"
    damaged = b"invalid\n$$$$\n"
    source = root / "mixed.sdf"
    source.write_bytes(wrong + damaged + raw + raw)
    for engine, settings in [
        ("gaussian", dict(route="# HF/def2-SVP Opt", nprocshared=1, memory="512MB")),
        ("orca", dict(keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512)),
    ]:
        review = prepare(source.name, engine, skip_invalid_frames=True, review_only=True)
        assert review["status"] == "partial", review
        assert review["selection"]["frame_indices"] == [2]
        other, broken, good, repeat = review["candidates"]
        assert other["reason"] == "candidate_declared_graph_mismatch"
        assert broken["reason"] == "invalid_molecular_geometry"
        assert good["frame_sha256"] == hashlib.sha256(raw).hexdigest()
        assert (
            good["sd_record"]["declared_parent"]["source_sha256"]
            == hashlib.sha256(parent.read_bytes()).hexdigest()
        )
        assert repeat["duplicate_of_frame_index"] == 2
        assert not list(root.glob("ethanol-" + engine + "*"))
        result = prepare(
            source.name,
            engine,
            skip_invalid_frames=True,
            selection=review["selection"],
            **settings,
        )
        (row,) = result["candidates"]
        assert row["frame_index"] == 2 and row["candidate_id"] == good["candidate_id"]
        deck = (root / row["artifact"]["path"]).read_text()
        assert row["candidate_id"] in deck
        state = "0 1" if engine == "gaussian" else "* xyz 0 1"
        coordinates = deck.split(state + "\n")[1].splitlines()[:9]
        for line, xyz in zip(coordinates, mol.GetConformer().GetPositions(), strict=True):
            assert list(map(float, line.split()[1:])) == pytest.approx(xyz)
    source.write_bytes(raw + damaged + wrong + raw)
    stale = prepare(
        source.name, engine, skip_invalid_frames=True, selection=review["selection"], **settings
    )
    assert stale["blockers"] == ["candidate_review_revision_mismatch"]


def _sd(smiles, *, dimension=3, **fields):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if dimension == 3:
        assert AllChem.EmbedMolecule(mol, randomSeed=34) == 0
    else:
        AllChem.Compute2DCoords(mol)
    extra = "".join(f">  <{k}>\n{v}\n\n" for k, v in fields.items())
    return (Chem.MolToMolBlock(mol) + extra + "$$$$\n").encode()


def test_sd_atoms_are_not_neutralized_flattened_or_given_an_unrequested_spin():
    p = dict(smiles="C[NH2+]", charge=1, multiplicity=2, rmsd_angstrom=0.01)
    raw = _sd(p["smiles"], multiplicity=2)
    (positive,) = candidates(raw, p, sd=True)
    assert positive["charge"] == 1 and positive["multiplicity"] == 2
    with pytest.raises(ValueError, match="electronic_state"):
        list(candidates(_sd(p["smiles"], multiplicity=4), p, sd=True))
    with pytest.raises(ValueError, match="3d_geometry"):
        list(candidates(_sd(p["smiles"], dimension=2), p, sd=True))
    with pytest.raises(ValueError, match="electronic_state"):
        list(candidates(_sd("CN"), p, sd=True))
    with pytest.raises(ValueError, match="isotopes"):
        list(candidates(_sd("[13CH3][NH2+]"), dict(p, smiles="[13CH3][NH2+]"), sd=True))


def test_sd_atom_order_reuses_the_requested_non_self_inverse_map():
    settings = dict(smiles="CCO", charge=0, multiplicity=1, rmsd_angstrom=0.01)
    original = _sd("CCO")
    mol = read_sd_record(original)[0]
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(i + 10)
    moved = Chem.RenumberAtoms(mol, [1, 2, 0, *range(3, 9)])
    block = Chem.MolToMolBlock(moved).encode()
    with pytest.raises(ValueError, match="graph_mismatch"):
        list(candidates(block, settings, sd=True))
    order = [2, 0, 1, *range(3, 9)]
    (row,) = candidates(block, dict(settings, atom_maps=[order]), sd=True)
    (expected,) = candidates(original, settings, sd=True)
    assert row["candidate_id"] == expected["candidate_id"]
    assert row["atom_map"] == order
    assert row["sd_record"]["atom_map_numbers"][:3] == [11, 12, 10]


def test_sd_atom_ids_neither_create_nor_erase_real_chirality():
    mol = read_sd_record(_sd("C[C@H](O)F"))[0]
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(i + 1)
    block = Chem.MolToMolBlock(mol).encode()
    settings = dict(charge=0, multiplicity=1, rmsd_angstrom=0.01)
    (row,) = candidates(block, dict(settings, smiles="C[C@H](O)F"), sd=True)
    assert row["smiles"] == "C[C@H](O)F"
    with pytest.raises(ValueError, match=r"graph_mismatch|stereochemistry"):
        list(candidates(block, dict(settings, smiles="C[C@@H](O)F"), sd=True))


def test_rdkit_search_exports_every_converged_record_for_model_review(modeling):
    from chem_compute_core.project_structure_io import sd_frame_offsets

    root, invoke = modeling
    target = root / "search.sdf"
    tool = "structure_conformer_search"
    settings = dict(smiles="CCCC", num_conformers=6)
    report = invoke(
        "structure", tool, **settings, output_path=str(target), write_converged_sdf=True
    )
    assert report["status"] == "ok", report
    raw = target.read_bytes()
    assert report["output_sha256"] == hashlib.sha256(raw).hexdigest()
    accepted = [row for row in report["conformers"] if row["converged"]]
    assert len(accepted) == len(list(sd_frame_offsets(raw))) > 1
    accepted.sort(key=lambda row: (row["energy"], row["conformer_id"]))
    assert accepted[0]["conformer_id"] == report["selected_conformer_id"]
    request = dict(
        operation="conformer_inputs",
        source_path=target.name,
        project_root=str(root),
        engine="orca",
        output_stem="search-deck",
        parameters=dict(
            smiles="CCCC",
            charge=0,
            multiplicity=1,
            rmsd_angstrom=0.05,
            review_only=True,
            expected_sha256=report["output_sha256"],
            symmetry_aware=True,
        ),
    )
    review = invoke("visualization", "visualization_molecular_analysis", **request)
    assert review["status"] == "complete", review
    for i, (candidate, row) in enumerate(zip(review["candidates"], accepted, strict=True)):
        tag = candidate["sd_record"]["declared_rdkit_screening"]
        assert candidate["frame_index"] == i == row["output_frame_index"]
        assert tag["conformer_id"] == row["conformer_id"]
        assert tag["force_field"] == report["force_field"]
        assert tag["relative_energy_kcal_mol"] == pytest.approx(row["energy"] - report["energy"])
        assert candidate["degeneracy"] is None
    assert review["selection"]["frame_indices"][0] == 0
    params = request["parameters"]
    del params["review_only"]
    params.update(
        selection=dict(review["selection"], frame_indices=[0]),
        keywords="B3LYP def2-SVP Opt",
        nprocs=1,
        maxcore_mb=512,
    )
    output = invoke("visualization", "visualization_molecular_analysis", **request)
    (first,) = output["candidates"]
    assert first["candidate_id"] in (root / first["artifact"]["path"]).read_text()
    target.write_bytes(raw + b"\n")
    assert (
        invoke("visualization", "visualization_molecular_analysis", **request)["status"]
        == "blocked"
    )
    default = root / "best.sdf"
    old = invoke("structure", tool, **settings, output_path=str(default))
    assert old["status"] == "ok"
    assert len(list(sd_frame_offsets(default.read_bytes()))) == 1


def test_force_field_ensemble_skips_lower_unconverged_energy_but_keeps_original_ids(
    tmp_path, monkeypatch
):
    from chem_compute_core.project_structure_io import sd_frame_offsets
    from test_rdkit_molecular_tools import worker

    class ForceField:
        def __init__(self, index):
            self.index = index

        def Minimize(self, **_):
            return [1, 0, 0][self.index]

        def CalcEnergy(self):
            return [-100, 4, 2][self.index]

    monkeypatch.setattr(
        AllChem, "MMFFGetMoleculeForceField", lambda *args, **kw: ForceField(kw["confId"])
    )
    path = tmp_path / "trial.sdf"
    api = worker()
    args = dict(smiles="CCCC", num_conformers=3, output_path=str(path), write_converged_sdf=True)
    result = api.run_request("conformer_search", args)
    assert result["status"] == "ok", result
    assert result["selected_conformer_id"] == 2 and result["sd_frame_count"] == 2
    assert [row.get("output_frame_index") for row in result["conformers"]] == [None, 1, 0]
    raw = path.read_bytes()
    assert len(list(sd_frame_offsets(raw))) == 2
    p = dict(smiles="CCCC", charge=0, multiplicity=1, rmsd_angstrom=0.1)
    review = list(candidates(raw, p, sd=True))
    tags = [row["sd_record"]["declared_rdkit_screening"] for row in review]
    assert [row["conformer_id"] for row in tags] == [2, 1]
    assert [row["relative_energy_kcal_mol"] for row in tags] == [0, 2]
    assert all(row["reference_conformer_id"] == 2 for row in tags)
    bad = tmp_path / "discarded.xyz"
    assert (
        api.run_request("conformer_search", dict(args, output_path=str(bad)))["status"] == "BLOCK"
    )
    assert not bad.exists()


def test_symmetry_review_avoids_repeating_methyl_label_permutations(modeling):
    root, invoke = modeling
    raw = _sd("CCCC")
    molecule = read_sd_record(raw)[0]
    permutation = [*range(molecule.GetNumAtoms())]
    permutation[4:7] = (6, 4, 5)
    moved = Chem.RenumberAtoms(molecule, permutation)
    source = root / "methyl.sdf"
    source.write_bytes(raw + Chem.MolToMolBlock(moved).encode() + b"$$$$\n")
    params = dict(smiles="CCCC", charge=0, multiplicity=1, rmsd_angstrom=0.01, review_only=True)

    def submit():
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            operation="conformer_inputs",
            project_root=str(root),
            engine="gaussian",
            source_path=source.name,
            output_stem="methyl",
            parameters=params,
        )

    assert submit()["selection"]["frame_indices"] == [0, 1]
    params["symmetry_aware"] = True
    checked = submit()
    assert checked["selection"]["frame_indices"] == [0], checked
    a, b = checked["candidates"]
    assert b["duplicate_of"] == a["candidate_id"]
    assert b["duplicate_atom_map"] == permutation
    assert b["rmsd_angstrom"] < 0.001
    assert a["degeneracy"] is None and b["degeneracy"] is None
    del params["review_only"]
    params.update(
        selection=checked["selection"], route="# HF/def2-SVP Opt", nprocshared=1, memory="512MB"
    )
    params["symmetry_aware"] = False
    assert submit()["blockers"] == ["candidate_review_revision_mismatch"]
    params["symmetry_aware"] = True
    (selected,) = submit()["candidates"]
    assert selected["candidate_id"] == a["candidate_id"]
    assert len(list(root.glob("methyl-*.gjf"))) == 1
