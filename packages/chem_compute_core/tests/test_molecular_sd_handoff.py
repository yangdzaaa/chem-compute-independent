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
    yield from _modeling_session(tmp_path_factory.mktemp("modeling"))


@pytest.fixture
def structured_modeling(tmp_path):
    # Creating 03_计算 activates the managed layout; keep legacy flat-project cases independent.
    yield from _modeling_session(tmp_path)


def _modeling_session(tmp_path):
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
        if server == "compute" and tool == "chem_compute_research_orchestrate":
            return call_mcp_tool(process, tool, dict(arguments, project_root=str(root)), next(ids))
        if server == "project":
            assert tool == "chem_compute_project_prepare" and arguments["execute"] is False
            return call_mcp_tool(process, tool, arguments, next(ids))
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


def test_mirror_review_is_separate_from_duplicates_and_fixed_stereo(modeling):
    root, invoke = modeling

    def pair(smiles, environment, *, symmetry=True):
        mol = read_sd_record(_sd(smiles))[0]
        xyz = mol.GetConformer().GetPositions()
        # First record, translated proper rotation, exact copy, inversion.
        def frame(points):
            mol.GetConformer().SetPositions(points)
            return Chem.MolToXYZBlock(mol)

        path = root / "mirror.xyz"
        path.write_text(frame(xyz) + frame(xyz * [-1, -1, 1] + 2) + frame(xyz) + frame(-xyz))
        options = {} if environment is None else dict(mirror_environment=environment)
        return invoke(
            "visualization", "visualization_molecular_analysis", project_root=str(root),
            operation="conformer_inputs", engine="pyscf", source_path=path.name,
            parameters=dict(smiles=smiles, charge=0, multiplicity=1, rmsd_angstrom=.01,
                            symmetry_aware=symmetry, review_only=True, preview_scene=options),
        )

    prior = pair("CCCO", None)
    gas = pair("CCCO", "isolated_gas")
    first, rotated, copy, inverted = gas["candidates"]
    assert gas["selection"] == prior["selection"]
    assert gas["selection"]["frame_indices"] == [0, 3]
    assert copy["duplicate_of"] == rotated["duplicate_of"] == first["candidate_id"]
    assert all(c["degeneracy"] is None for c in gas["candidates"])
    assert "duplicate_of" not in inverted and "pyscf_start" in inverted
    fit = gas["mirror_review"]
    assert fit["mirror_candidate"] and fit["frame_indices"] == [0, 3]
    assert fit["improper_rmsd_angstrom"] < 1e-5 < .01 < fit["proper_rmsd_angstrom"]
    assert sorted(fit["improper_left_to_right"]) == list(range(len(first["atomnos"])))
    assert not fit["energy_equivalence_inferred"] and not fit["degeneracy_inferred"]
    chiral = pair("CCCO", "chiral_or_external_field")["mirror_review"]
    assert chiral["mirror_candidate"] and chiral["next_action"] != fit["next_action"]
    assert pair("CCCO", "unknown", symmetry=False)["status"] == "blocked"
    opposite = pair("C[C@H](O)F", "isolated_gas")
    assert opposite["status"] == "blocked" and "stereochemistry" in str(opposite["blockers"])


def test_preview_conformer_scene_aligns_physical_indices_torsion_and_written_input(modeling):
    from rdkit.Chem import rdMolTransforms

    root, invoke = modeling
    raw = _sd("CCCC")
    molecule = read_sd_record(raw)[0]
    blocks = []
    for angle in (180, 60, -60):
        rdMolTransforms.SetDihedralDeg(molecule.GetConformer(), 0, 1, 2, 3, angle)
        blocks.append(Chem.MolToMolBlock(molecule).encode() + b"$$$$\n")
    (root / "isomers.sdf").write_bytes(blocks[0] + blocks[0] + blocks[1] + blocks[2])
    options = dict(
        smiles="CCCC",
        charge=0,
        multiplicity=1,
        review_only=True,
        rmsd_angstrom=0.05,
        preview_scene=dict(frame_indices=[3, 0], coordinate=[0, 1, 2, 3]),
    )

    def call(**args):
        return invoke(
            "visualization", "visualization_molecular_analysis", project_root=str(root), **args
        )

    request = dict(
        operation="conformer_inputs",
        engine="orca",
        source_path="isomers.sdf",
        parameters=options,
        output_stem="isomer",
    )
    checked = call(**request)
    assert checked["status"] == "complete", checked
    assert not list(root.glob("isomer-*.inp"))
    scene = checked["scene"]
    assert scene["measurements"] == [[0, 1, 2, 3]] and len(scene["bonds"]) == 13
    assert scene["source"]["review_sha256"] == checked["selection"]["review_sha256"]
    assert scene["source"]["source_sha256"] == checked["source_sha256"]
    rows = scene["source"]["frame_sources"]
    assert [r["frame_index"] for r in rows] == checked["selection"]["frame_indices"] == [3, 0]
    assert [r["coordinate"] for r in rows] == pytest.approx([300, 180], abs=0.05)
    assert scene["source"]["coordinate_unit"] == "degree"
    assert rows[0]["frame_sha256"] == hashlib.sha256(blocks[2]).hexdigest()
    assert checked["candidates"][3]["scene_index"] == 0
    assert (
        "scene_index" not in checked["candidates"][1]
        and "scene_index" not in checked["candidates"][2]
    )
    save = call(operation="save", path="staggered.json", document=scene)
    assert save["status"] == "saved", save
    restored = call(operation="load", path="staggered.json")["document"]
    assert restored["frames"] == scene["frames"]
    result = call(
        operation="render", path="staggered.json", output_stem="staggered", formats=["svg"]
    )
    assert result["status"] == "exported" and (root / "staggered.svg").stat().st_size > 500
    assert f"{rows[0]['coordinate']:.3f} °" in (root / "staggered.svg").read_text()
    options["preview_scene"]["frame_indices"] = [1]
    assert call(**request)["status"] == "blocked"
    options.update(review_only=False, keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512)
    assert call(**request)["status"] == "blocked" and not list(root.glob("isomer-*.inp"))
    del options["preview_scene"]
    options["selection"] = checked["selection"]
    outputs = call(**request)["candidates"]
    assert [row["frame_index"] for row in outputs] == [3, 0]
    for i, row in enumerate(outputs):
        text = (root / row["artifact"]["path"]).read_text()
        assert rows[i]["candidate_id"] in text
        lines = text.split("* xyz 0 1\n")[1].splitlines()[:14]
        for line, expected in zip(lines, scene["frames"][i], strict=True):
            assert list(map(float, line.split()[1:])) == pytest.approx(expected)


def test_selection_conflict_on_later_deck_does_not_leave_partial_batch(modeling):
    from rdkit.Chem import rdMolTransforms

    root, invoke = modeling
    molecule = read_sd_record(_sd("CCCC"))[0]
    source = root / "batch.sdf"
    with source.open("wb") as stream:
        for angle in (180, 60):
            rdMolTransforms.SetDihedralDeg(molecule.GetConformer(), 0, 1, 2, 3, angle)
            stream.write(Chem.MolToMolBlock(molecule).encode() + b"$$$$\n")

    def prepare(**options):
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            source_path=source.name,
            engine="gaussian",
            output_stem="batch",
            parameters=dict(
                smiles="CCCC",
                charge=0,
                multiplicity=1,
                rmsd_angstrom=0.05,
                nprocshared=1,
                memory="512MB",
                **options,
            ),
        )

    selection = prepare(review_only=True)["selection"]
    assert selection["frame_indices"] == [0, 1]
    route = "# HF/def2-SVP Opt"
    prior = prepare(selection={**selection, "frame_indices": [1]}, route=route)["candidates"][0]
    existing = root / prior["artifact"]["path"]
    expected = existing.read_bytes()
    conflict = prepare(selection=selection, route="# B3LYP/def2-SVP Opt")
    assert conflict["status"] == "blocked", conflict
    assert conflict["blockers"] == ["conformer_input_path_conflict:" + existing.name]
    assert list(root.glob("batch-*.gjf")) == [existing] and existing.read_bytes() == expected
    retry = prepare(selection=selection, route=route)
    assert retry["status"] == "complete"
    assert retry["candidates"][1]["artifact"]["reused"]
    assert len(list(root.glob("batch-*.gjf"))) == 2


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_freeze_selected_measurement_on_reordered_candidate(modeling, engine):
    from chem_compute_gaussian.toolkit import audit_modredundant_scan_lines
    from chem_compute_orca.inputs import audit_input

    root, invoke = modeling
    mol = read_sd_record(_sd("CCCO"))[0]
    moved = Chem.RenumberAtoms(mol, [1, 2, 0, *range(3, 12)])
    source = root / ("propanol-" + engine + ".sdf")
    source.write_bytes(Chem.MolToMolBlock(moved).encode() + b"$$$$\n")
    settings = dict(
        smiles="CCCO",
        charge=0,
        multiplicity=1,
        rmsd_angstrom=0.01,
        atom_maps=[[2, 0, 1, *range(3, 12)]],
    )

    def prepare(stem, **options):
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            source_path=source.name,
            engine=engine,
            output_stem=stem + "-" + engine,
            parameters={**settings, **options},
        )

    reviewed = prepare("checked", review_only=True, preview_scene={"coordinate": [0, 1, 2, 3]})
    scene = reviewed["scene"]
    settings["selection"] = reviewed["selection"]
    gauss = engine == "gaussian"
    if gauss:
        settings.update(
            route="# HF/def2-SVP Opt=(Tight,ModRedundant) SCRF=(PCM,Solvent=Water)",
            nprocshared=1,
            memory="512MB",
        )
    else:
        settings.update(keywords="HF def2-SVP TightOpt CPCM(Water)", nprocs=1, maxcore_mb=512)
    selected = prepare("held", freeze_coordinates=scene["measurements"])
    assert selected["status"] == "complete", selected
    row = selected["candidates"][0]
    deck = (root / row["artifact"]["path"]).read_text()
    if gauss:
        assert deck.endswith("\n\nD 1 2 3 4 F\n\n")
        assert not audit_modredundant_scan_lines(deck)
    else:
        assert "{ D 0 1 2 3 C }" in deck
        audit = audit_input(deck)
        assert (
            not audit["blockers"]
            and audit["optimization_requested"]
            and audit["constraints_requested"]
        )
    assert "Water" in deck
    (constraint,) = row["frozen_coordinates"]
    assert constraint["deck_atom_indices"] == [0, 1, 2, 3]
    assert constraint["source_atom_indices"] == [2, 0, 1, 3]
    assert constraint["value"] == pytest.approx(scene["source"]["frame_sources"][0]["coordinate"])
    assert constraint["unit"] == "degree"
    bad_route = {"route": "# HF/def2-SVP Opt"} if gauss else {"keywords": "HF def2-SVP SP"}
    conflict = prepare("held", freeze_coordinates=[[1, 2]])
    assert conflict["blockers"] == ["conformer_input_path_conflict:" + row["artifact"]["path"]]
    assert (root / row["artifact"]["path"]).read_text() == deck
    for options in [
        {"freeze_coordinates": [[0, 0]]},
        {"freeze_coordinates": [[0, 12]]},
        {"freeze_coordinates": [[0, 1], [1, 0]]},
        {"freeze_coordinates": [[0, 1]], **bad_route},
        {"freeze_coordinates": [[0, 1]], "modredundant": "B 1 2 F"},
    ]:
        blocked = prepare("badhold", **options)
        assert blocked["status"] == "blocked", blocked
    assert not list(root.glob("badhold-" + engine + "-*"))


def test_gaussian_native_modredundant_freeze_not_discarded(modeling):
    root, invoke = modeling
    (root / "water.sdf").write_bytes(_sd("O"))

    def make(stem, **options):
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            source_path="water.sdf",
            engine="gaussian",
            output_stem=stem,
            parameters=dict(
                smiles="O",
                charge=0,
                multiplicity=1,
                rmsd_angstrom=0.01,
                route="#p HF/def2-SVP Opt=ModRedundant",
                nprocshared=1,
                memory="512MB",
                **options,
            ),
        )

    result = make("waterbend", modredundant="A 2 1 3 F")
    assert result["status"] == "complete", result
    row = result["candidates"][0]
    assert (root / row["artifact"]["path"]).read_text().endswith("\n\nA 2 1 3 F\n\n")
    assert row["frozen_coordinates"][0]["deck_atom_indices"] == [1, 0, 2]
    for bad in ({}, {"modredundant": "A 2 1 4 F"}, {"modredundant": "B 1 2 S 4 0.1"}):
        assert make("invalid-freeze", **bad)["status"] == "blocked"
    assert not list(root.glob("invalid-freeze-*.gjf"))


def test_batch_gaussian_checkpoint_names_pass_local_plan_and_prevent_aliases(modeling):
    from rdkit.Chem import rdMolTransforms

    root, invoke = modeling
    mol = read_sd_record(_sd("CCCC"))[0]
    source = root / "geometry-mix.sdf"
    with source.open("wb") as stream:
        for angle in (180, 60):
            rdMolTransforms.SetDihedralDeg(mol.GetConformer(), 0, 1, 2, 3, angle)
            stream.write(Chem.MolToMolBlock(mol).encode() + b"$$$$\n")

    def write(stem, **args):
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            source_path=source.name,
            engine="gaussian",
            output_stem=stem,
            parameters=dict(
                smiles="CCCC",
                charge=0,
                multiplicity=1,
                rmsd_angstrom=0.05,
                route="#p HF/STO-3G Opt",
                nprocshared=1,
                memory="512MB",
                **args,
            ),
        )

    checked = write("draft", review_only=True)
    selection = checked["selection"]
    result = write("rotamer", checkpoint=True, selection=selection)
    assert result["status"] == "complete", result
    assert len(result["candidates"]) == 2
    for idx, row in enumerate(result["candidates"]):
        path = root / row["artifact"]["path"]
        expected = path.with_suffix(".chk")
        preview = invoke(
            "project",
            "chem_compute_project_prepare",
            project_root=str(root),
            task_id="rotamer-" + str(idx),
            engine="gaussian",
            backend="local",
            task_family="opt",
            input_path=path.name,
            receipt_detail="full",
            execute=False,
            resources=dict(nodes=1, ntasks=1, mem="512M", partition="local", walltime="00:10:00"),
        )
        assert preview["status"] == "planned" and preview["prepare_executed"] is False, preview
        assert preview["input_identity"][path.name]["sha256"] == row["artifact"]["sha256"]
        assert "%chk=" + expected.name in path.read_text().splitlines()
        assert row["checkpoint_output"] == expected.name and not expected.exists()
        assert preview["input_audit"]["checkpoint_output"] == expected.name, preview

    for kwargs in (
        {"checkpoint": "all.chk"},
        {"checkpoint": "../up.chk"},
        {"old_checkpoint": "reuse.chk"},
    ):
        failed = write("unusable", **kwargs)
        assert failed["status"] == "blocked" and not list(root.glob("unusable-*.gjf")), failed
    first = dict(selection, frame_indices=[1])
    saved = write("separate", checkpoint="separate.chk", selection=first)["candidates"][0]
    assert "%chk=separate.chk" in (root / saved["artifact"]["path"]).read_text().splitlines()
    occupied = root / ("conflict-" + saved["candidate_id"][:16] + ".chk")
    occupied.write_bytes(b"original")
    failed = write("conflict", checkpoint=True)
    assert failed["status"] == "blocked" and occupied.read_bytes() == b"original"
    assert not list(root.glob("conflict-*.gjf"))
    plain = write("plain", selection=first)["candidates"][0]
    assert "%chk" not in (root / plain["artifact"]["path"]).read_text().lower()


def test_gaussian_missing_route_or_resources_do_not_trigger_defaults(modeling):
    root, invoke = modeling
    (root / "chloromethane.sdf").write_bytes(_sd("CCl"))

    def generate(stem, **settings):
        options = dict(
            smiles="CCl",
            charge=0,
            multiplicity=1,
            rmsd_angstrom=0.05,
            nprocshared=1,
            memory="512MB",
            route="#p B3LYP/GenECP Opt",
        )
        options.update(settings)
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            engine="gaussian",
            source_path="chloromethane.sdf",
            parameters=options,
            output_stem=stem,
        )

    for invalid in [
        {"route": ""},
        {"nprocshared": 0, "route": "# HF/STO-3G Opt"},
        {"nprocshared": 1.9, "route": "# HF/STO-3G Opt"},
        {"memory": "", "route": "# HF/STO-3G Opt"},
        {"memory": "512MB\n%chk=unwanted.chk", "route": "# HF/STO-3G Opt"},
    ]:
        assert generate("missing", **invalid)["status"] == "blocked"
    assert not list(root.glob("missing-*.gjf"))


def test_gaussian_custom_basis_and_ecp_reach_prepare_preview(modeling):
    root, invoke = modeling
    (root / "ch3cl.sdf").write_bytes(_sd("CCl"))
    basis = "C H 0\n6-31G(d)\n****\nCl 0\nLANL2DZ\n****"
    ecp = "Cl 0\nLANL2DZ"

    def make(stem, **extra):
        options = dict(
            smiles="CCl",
            charge=0,
            multiplicity=1,
            rmsd_angstrom=0.05,
            nprocshared=1,
            memory="512MB",
            route="#p B3LYP/GenECP Opt",
            basis_block=basis,
            ecp_block=ecp,
            checkpoint=True,
        )
        options.update(extra)
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            source_path="ch3cl.sdf",
            engine="gaussian",
            output_stem=stem,
            parameters=options,
        )

    result = make("mixed")
    assert result["status"] == "complete", result
    row = result["candidates"][0]
    deck = root / row["artifact"]["path"]
    assert deck.read_text().endswith("\n\n" + basis + "\n\n" + ecp + "\n\n")
    pre = invoke(
        "project",
        "chem_compute_project_prepare",
        project_root=str(root),
        task_id="mixed",
        engine="gaussian",
        backend="local",
        task_family="opt",
        input_path=deck.name,
        receipt_detail="full",
        execute=False,
        resources=dict(nodes=1, ntasks=1, mem="512M", partition="local", walltime="00:10:00"),
    )
    assert pre["status"] == "planned" and pre["prepare_executed"] is False, pre
    assert pre["input_identity"][deck.name]["sha256"] == row["artifact"]["sha256"]
    plain = make("general", route="#p HF/Gen Opt", ecp_block=None)
    assert plain["status"] == "blocked"  # do not silently discard an extra section
    for args in [
        {"basis_block": ""},
        {"ecp_block": None},
        {"basis_block": basis[:-4]},
        {"route": "# HF/STO-3G Opt"},
        {"route": "# HF/Gen Opt"},
        {"basis_block": basis + "\n--Link1--\n****"},
        {"ecp_block": "@other"},
    ]:
        failed = make("badcards", **args)
        assert failed["status"] == "blocked", failed
    assert not list(root.glob("badcards-*.gjf"))


def test_orca_deck_template_preserves_blocks_units_and_original_labels(modeling):
    from ase.units import Bohr
    from chem_compute_orca.inputs import inspect_input
    from rdkit.Chem import rdMolTransforms

    root, invoke = modeling
    source = root / "alcohols.sdf"
    mol = read_sd_record(_sd("CCCO"))[0]
    # Template uses deck order. SD records use a three-cycle.
    atoms = mol.GetAtoms()
    coords = "\r\n".join(
        atom.GetSymbol()
        + "  "
        + " ".join(f"{v / Bohr:.12f}" for v in point)
        + f"  # original site {i}"
        for i, (atom, point) in enumerate(
            zip(atoms, mol.GetConformer().GetPositions(), strict=True)
        )
    )
    header = (
        "# a user note\r\n! HF def2-SVP Opt Freq Bohrs CPCM(Water)\r\n"
        "%maxcore 256\r\n%pal nprocs 2 end\r\n%scf\r\n  MaxIter 250\r\nend\r\n"
        "%freq\r\n  Temp 298.15, 350.00\r\nend\r\n"
    )
    old = "a" * 64
    template = root / "custom.inp"
    template.write_bytes(
        (header + "# " + old + "\r\n* xyz 0 1\r\n" + coords + "\r\n*\r\n").encode()
    )
    original = template.read_bytes()
    with source.open("wb") as stream:
        for angle in (180, 60):
            rdMolTransforms.SetDihedralDeg(mol.GetConformer(), 0, 1, 2, 3, angle)
            moved = Chem.RenumberAtoms(mol, [1, 2, 0, *range(3, 12)])
            stream.write(Chem.MolToMolBlock(moved).encode() + b"$$$$\n")
    order = [2, 0, 1, *range(3, 12)]

    def create(stem, **kwargs):
        options = dict(
            smiles="CCCO", charge=0, multiplicity=1, atom_maps=[order, order], rmsd_angstrom=0.01
        )
        options.update(kwargs)
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            source_path=source.name,
            engine="orca",
            output_stem=stem,
            parameters=options,
        )

    review = create(
        "pick", review_only=True, preview_scene={}, template_source={"path": template.name}
    )
    assert review["status"] == "complete", review
    assert not list(root.glob("pick-*.inp"))
    assert review["template_audit"]["nprocs"] == 2
    assert review["template_audit"]["maxcore_mb"] == 256

    def pin():
        return {
            "path": template.name,
            "expected_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        }

    ref = review["template_source"]
    assert ref == pin()
    out = create("copy", template_source=ref, selection=review["selection"])
    assert out["status"] == "complete", out
    assert out["template_source"] == ref
    assert len(out["candidates"]) == 2 and template.read_bytes() == original
    for index, row in enumerate(out["candidates"]):
        path = root / row["artifact"]["path"]
        deck = path.read_bytes().decode()
        assert deck.startswith(header + "# " + row["candidate_id"] + "\r\n* xyz 0 1\r\n")
        assert old not in deck and deck.count("# original site") == 12
        parsed = inspect_input(deck)
        for (_, position), xyz in zip(
            parsed["atoms"], review["scene"]["frames"][index], strict=True
        ):
            assert [v * Bohr for v in position] == pytest.approx(xyz)
        pre = invoke(
            "project",
            "chem_compute_project_prepare",
            project_root=str(root),
            task_id="copy-" + str(index),
            engine="orca",
            backend="local",
            task_family="opt_freq",
            input_path=path.name,
            execute=False,
            receipt_detail="full",
            resources=dict(nodes=1, ntasks=2, mem="1G", partition="local", walltime="00:10:00"),
        )
        assert pre["status"] == "planned" and not pre["prepare_executed"], pre
        assert pre["input_identity"][path.name]["sha256"] == row["artifact"]["sha256"]
        audit = pre["input_audit"]
        assert (
            audit["input_length_unit"] == "bohr"
            and audit["frequency_requested"]
            and audit["optimization_requested"]
        )
        assert audit["solvent_requests"] == [{"model": "CPCM", "solvent": "Water"}]
    assert create("badcopy", template_source=ref, nprocs=1)["status"] == "blocked"
    swapped = coords.splitlines()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    for wrong in [
        original.replace(b"* xyz 0 1", b"* xyz 0 3"),
        original.replace(coords.encode(), "\r\n".join(swapped).encode()),
        original.replace(b"\r\nO  ", b"\r\nN  "),
        original.replace(b"! HF def2-SVP Opt Freq Bohrs CPCM(Water)", b"! # no keywords"),
        b'%moinp "old.gbw"\r\n' + original.replace(b"! HF", b"! MOREAD HF"),
        b'%base "all"\r\n' + original,
        original + b"$new_job\r\n" + original,
    ]:
        assert wrong != original
        template.write_bytes(wrong)
        assert create("badcopy", template_source=pin())["status"] == "blocked"
    template.write_bytes(original + b"# annotation\r\n")
    assert create("badcopy", template_source=ref)["blockers"] == [
        "candidate_template_revision_mismatch"
    ]
    assert not list(root.glob("badcopy-*.inp"))
    template.write_bytes(original.replace(("# " + old + "\r\n").encode(), b""))
    options = dict(review["selection"], frame_indices=[0])
    fresh = create("untagged", template_source=pin(), selection=options)
    (child,) = fresh["candidates"]
    assert ("# " + child["candidate_id"] + "\r\n* xyz").encode() in (
        root / child["artifact"]["path"]
    ).read_bytes()


def test_gaussian_template_preserves_cards_and_regenerates_checkpoint_for_each_candidate(modeling):
    from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter

    root, invoke = modeling
    template = root / "water-master.com"
    route = "#p HF/Gen Opt=(ModRedundant,Tight)\r\n SCRF=(PCM,Solvent=Water) Units=Bohr"
    cards = "A 2 1 3 F\r\n\r\nO H 0\r\nSTO-3G\r\n****\r\n\r\n"
    old = "a" * 64
    deck = (
        "%chk=reference.chk\r\n%nprocshared=1\r\n%mem=512MB\r\n"
        + route
        + "\r\n\r\nUser title\r\n"
        + old
        + "\r\n\r\n0 1\r\nO 0.0 0.0 0.0\r\nH 0.0 0.0 1.8\r\nH 1.7 0.0 -0.55\r\n\r\n"
        + cards
    ).encode()
    template.write_bytes(deck)
    existing = root / "reference.chk"
    existing.write_bytes(b"not a real checkpoint")
    source = root / "water-frame.xyz"
    source.write_text(
        "".join(f"3\nwater\nO 0 0 0\nH 0 0 {z}\nH 0.9 0 -0.3\n" for z in (0.96, 1.04))
    )

    def make(stem, **options):
        params = dict(
            smiles="O",
            charge=0,
            multiplicity=1,
            rmsd_angstrom=0.002,
            template_source={"path": template.name},
        )
        params.update(options)
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            project_root=str(root),
            operation="conformer_inputs",
            engine="gaussian",
            source_path=source.name,
            parameters=params,
            output_stem=stem,
        )

    review = make("check", review_only=True, preview_scene={})
    assert review["status"] == "complete", review
    assert review["template_audit"]["template_checkpoint"] == "reference.chk"
    expected = review["template_source"]
    assert expected == {"path": template.name, "expected_sha256": hashlib.sha256(deck).hexdigest()}
    output = make("replayed", template_source=expected, selection=review["selection"])
    assert output["status"] == "complete", output
    assert len(output["candidates"]) == 2 and template.read_bytes() == deck
    adapter = GaussianWorkbenchAdapter()
    for i, row in enumerate(output["candidates"]):
        path = root / row["artifact"]["path"]
        raw = path.read_bytes()
        assert raw.startswith(("%chk=" + path.stem + ".chk\r\n").encode())
        assert raw.endswith(cards.encode()) and route.encode() in raw and old.encode() not in raw
        assert ("User title\r\n" + row["candidate_id"] + "\r\n\r\n0 1").encode() in raw
        observed = adapter.read_structure(path.name, raw)
        for found, truth in zip(observed["positions"], review["scene"]["frames"][i], strict=True):
            assert found == pytest.approx(truth)
        pre = invoke(
            "project",
            "chem_compute_project_prepare",
            project_root=str(root),
            engine="gaussian",
            backend="local",
            task_family="opt",
            task_id="replay-" + str(i),
            input_path=path.name,
            receipt_detail="full",
            execute=False,
            resources=dict(nodes=1, ntasks=1, mem="512M", partition="local", walltime="00:10:00"),
        )
        assert pre["status"] == "planned" and not pre["prepare_executed"], pre
        assert pre["input_audit"]["checkpoint_output"] == row["checkpoint_output"]
    assert existing.read_bytes() == b"not a real checkpoint"
    assert make("badplay", template_source=expected, route="# HF/Gen Opt")["status"] == "blocked"
    for bad in [
        b"%oldchk=reference.chk\r\n" + deck,
        deck.replace(b"0 1\r\nO", b"0 3\r\nO"),
        deck.replace(b"HF/Gen", b"HF/ChkBasis"),
        deck.replace(b"HF/Gen", b"HF/GenECP"),
        deck.split(b"O H 0")[0],
        deck.replace(b"A 2 1 3 F\r\n\r\n", b""),
        deck.replace(b"HF/Gen", b"HF/Gen Guess=Read"),
        deck + b"--Link1--\r\n" + deck,
        deck.replace(b"STO-3G", b"@other"),
    ]:
        template.write_bytes(bad)
        assert make("badplay", review_only=True)["status"] == "blocked"
    assert not list(root.glob("badplay-*.gjf"))
    bare = deck.replace(b"%chk=reference.chk\r\n", b"").replace((old + "\r\n").encode(), b"")
    template.write_bytes(bare)
    out = make(
        "bare",
        template_source=dict(path=template.name, expected_sha256=hashlib.sha256(bare).hexdigest()),
        selection=dict(review["selection"], frame_indices=[1]),
    )
    (plain,) = out["candidates"]
    body = (root / plain["artifact"]["path"]).read_text()
    assert "%chk" not in body and "checkpoint_output" not in plain
    assert "User title\n" + plain["candidate_id"] + "\n\n0 1" in body


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_labelled_extxyz_constraints_follow_explicit_rows_after_scene_rotation(modeling, engine):
    from chem_compute_core.project_structure_io import read_xyz_record

    root, invoke = modeling
    stem = "water-id-" + engine
    source = root / (stem + ".extxyz")
    header = "3\nProperties=species:S:1:pos:R:3:id:I:1:atom_id:S:1\n"
    source.write_text(
        header
        + "O 0 0 0 8 OX\nH 0.971 0 0 13 HA\nH -0.27 0.94 0 14 HB\n"
        + header
        + "H 1.06 0.73 0 14 HB\nO 2 1 0 8 OX\nH 2 2.02 0 13 HA\n"
    )

    def call(**arguments):
        return invoke(
            "visualization", "visualization_molecular_analysis", project_root=str(root), **arguments
        )

    request = dict(
        operation="conformer_inputs", engine=engine, source_path=source.name, output_stem=stem
    )
    config = dict(
        smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.001, atom_maps=[[0, 1, 2], [1, 2, 0]]
    )
    preview = dict(
        config, review_only=True, preview_scene={"coordinate": [0, 1], "frame_indices": [1, 0]}
    )
    assert call(**request, parameters=dict(preview, symmetry_aware=True))["blockers"] == [
        "symmetry_review_requires_unlabelled_atoms"
    ]
    reviewed = call(**request, parameters=preview)
    scene = reviewed["scene"]
    records = scene["source"]["frame_sources"]
    assert records[0]["source_atom_columns"] == {"id": [14, 8, 13], "atom_id": ["HB", "OX", "HA"]}
    assert [r["coordinate"] for r in records] == pytest.approx([1.02, 0.971])
    saved = call(operation="save", path=stem + ".json", document=scene)
    exported = call(
        operation="export_data", format="xyz", path=saved["path"], output_path=stem + "-new.extxyz"
    )
    payload = (root / exported["path"]).read_bytes()
    for i, order in enumerate(([1, 2, 0], [0, 1, 2])):
        frame, _ = read_xyz_record(payload, i)
        assert frame.arrays["source_index"].tolist() == order
        assert frame.arrays["id"].tolist() == [8, 13, 14]
        assert frame.arrays["atom_id"].tolist() == ["OX", "HA", "HB"]
        assert frame.positions.tolist() == scene["frames"][i]
    deck = (
        dict(nprocshared=1, memory="512MB", route="# HF/def2-SVP Opt=ModRedundant")
        if engine == "gaussian"
        else dict(nprocs=1, maxcore_mb=512, keywords="HF def2-SVP Opt")
    )
    settings = dict(deck, freeze_coordinates=scene["measurements"])
    first = call(**request, parameters=dict(config, selection=reviewed["selection"], **settings))
    hold = first["candidates"][0]["frozen_coordinates"][0]
    assert hold["source_atom_indices"] == [1, 2]
    assert hold["source_atom_columns"] == {"id": [8, 13], "atom_id": ["OX", "HA"]}
    replay = dict(exported["candidate_preview_template"], engine=engine, output_stem=stem + "-copy")
    review = call(**replay)
    replay["parameters"].update(review_only=False, selection=review["selection"], **settings)
    second = call(**replay)
    for i, (a, b) in enumerate(zip(first["candidates"], second["candidates"], strict=True)):
        assert (root / a["artifact"]["path"]).read_bytes() == (
            root / b["artifact"]["path"]
        ).read_bytes()
        constraint = b["frozen_coordinates"][0]
        assert constraint["source_atom_indices"] == [0, 1]
        assert constraint["source_atom_columns"]["atom_id"] == ["OX", "HA"]
        assert constraint["source_atom_columns"]["source_index"] == records[i]["atom_map"][:2]
        assert constraint["value"] == pytest.approx(records[i]["coordinate"])


def test_extxyz_parent_indices_are_not_particle_labels():
    header = "3\nProperties=species:S:1:pos:R:3:source_index:I:1\n"
    raw = (
        header
        + "O 0 0 0 1\nH 0.971 0 0 2\nH -0.27 0.94 0 0\n"
        + header
        + "O 0 0 0 1\nH -0.27 0.94 0 0\nH 0.971 0 0 2\n"
    ).encode()
    config = dict(smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.001)
    first, second = candidates(raw, config)
    assert "duplicate_of" not in second
    assert first["atom_map"] == second["atom_map"] == [0, 1, 2]
    rep, duplicate = candidates(raw, dict(config, symmetry_aware=True))
    assert duplicate["duplicate_of"] == rep["candidate_id"]
    assert duplicate["duplicate_atom_map"] == [0, 2, 1]
    assert duplicate["source_atom_columns"]["source_index"] == [1, 0, 2]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_symmetry_does_not_remove_distinct_frozen_methyl_torsions(modeling, engine):
    from ase import Atoms

    root, invoke = modeling
    raw = _sd("CCCC")
    mol = read_sd_record(raw)[0]
    order = list(range(mol.GetNumAtoms()))
    order[4:7] = [6, 4, 5]
    swapped = Chem.RenumberAtoms(mol, order)
    source = root / ("torsions-" + engine + ".sdf")
    source.write_bytes(raw + Chem.MolToMolBlock(swapped).encode() + b"$$$$\n")
    params = dict(smiles="CCCC", charge=0, multiplicity=1, rmsd_angstrom=0.01, symmetry_aware=True)

    def run(name, **settings):
        return invoke(
            "visualization",
            "visualization_molecular_analysis",
            operation="conformer_inputs",
            engine=engine,
            source_path=source.name,
            project_root=str(root),
            output_stem=name + "-" + engine,
            parameters=dict(params, **settings),
        )

    if engine == "gaussian":
        setup = dict(route="# HF/def2-SVP Opt=ModRedundant", memory="512MB", nprocshared=1)
        torsion = dict(modredundant="D 5 1 2 3 F")
    else:
        setup = dict(keywords="HF def2-SVP Opt", nprocs=1, maxcore_mb=512)
        torsion = dict(freeze_coordinates=[[4, 0, 1, 2]])
    free = run("before", review_only=True)
    assert free["selection"]["frame_indices"] == [0]
    specific = run("specific", **setup, **torsion)
    assert specific["status"] == "complete", specific
    for row, structure in zip(specific["candidates"], [mol, swapped], strict=True):
        atoms = Atoms(
            numbers=[a.GetAtomicNum() for a in structure.GetAtoms()],
            positions=structure.GetConformer().GetPositions(),
        )
        (freeze,) = row["frozen_coordinates"]
        assert freeze["value"] == pytest.approx(atoms.get_dihedral(4, 0, 1, 2))
        assert freeze["source_atom_indices"] == [4, 0, 1, 2]
        assert (root / row["artifact"]["path"]).exists()
    fixed = run("skeleton", **setup, freeze_coordinates=[[0, 1, 2, 3]])
    assert fixed["candidates"][1]["duplicate_atom_map"] == order
    assert "artifact" not in fixed["candidates"][1]
    complete_group = run("all-h", **setup, freeze_coordinates=[[0, 4], [5, 0], [0, 6]])
    assert complete_group["candidates"][1]["duplicate_atom_map"] == order
    assert "artifact" not in complete_group["candidates"][1]
    chosen = run("chosen", **setup, **torsion, selection=free["selection"])
    assert [row["frame_index"] for row in chosen["candidates"]] == [0]


def test_noncanonical_aspirin_search_to_multiple_orca_inputs(modeling):
    root, invoke = modeling
    target = root / "screening" / "aspirin.sdf"
    smiles = "O=C(O)c1ccccc1OC(C)=O"
    result = invoke(
        "structure", "structure_conformer_search", smiles=smiles, num_conformers=24,
        output_path=str(target), write_converged_sdf=True,
    )
    receipt = result["output_receipt"]
    assert receipt["project_relative_path"] == "screening/aspirin.sdf"
    preview = result["candidate_preview_parameters"]
    assert preview["smiles"] == smiles != result["canonical_smiles"]
    assert preview["expected_sha256"] == receipt["sha256"]
    assert "multiplicity" not in preview and "rmsd_angstrom" not in preview
    params = dict(preview, multiplicity=1, rmsd_angstrom=0.15, symmetry_aware=True)

    def review(options, path=receipt["project_relative_path"]):
        return invoke(
            "visualization", "visualization_molecular_analysis", project_root=str(root),
            operation="conformer_inputs", engine="orca", source_path=path,
            output_stem="aspirin-deck", parameters=options,
        )

    assert review(params, result["output_path"])["blockers"] == ["project_relative_path_required"]
    assert review(params, "../aspirin.sdf")["blockers"] == ["project_relative_path_required"]
    wrong = review(dict(params, smiles=result["canonical_smiles"]))
    assert wrong["blockers"] == ["candidate_declared_graph_mismatch"]
    checked = review(params)
    selected = checked["selection"]
    indices = selected["frame_indices"]
    assert 1 < len(indices) < checked["frame_count"]
    assert not list(root.glob("aspirin-deck*.inp"))
    del params["review_only"]
    params.update(selection=selected, keywords="B3LYP def2-SVP Opt", nprocs=1, maxcore_mb=512)
    prepared = review(params)
    assert prepared["status"] == "complete" and not prepared["scientifically_qualified"]
    assert [row["frame_index"] for row in prepared["candidates"]] == indices
    for row in prepared["candidates"]:
        deck = root / row["artifact"]["path"]
        assert row["candidate_id"] == checked["candidates"][row["frame_index"]]["candidate_id"]
        assert row["candidate_id"] in deck.read_text()
        assert hashlib.sha256(deck.read_bytes()).hexdigest() == row["artifact"]["sha256"]
    target.write_bytes(target.read_bytes() + b"\n")
    assert review(params)["blockers"] == ["candidate_source_revision_mismatch"]


def test_ring_component_screening_preview_preserves_product_order(modeling):
    root, invoke = modeling
    initial, product, frames = (root / name for name in ("open.sdf", "ring.sdf", "ring3d.sdf"))
    with Chem.SDWriter(str(initial)) as writer:
        writer.write(Chem.MolFromSmiles("[O-]CCCCBr"))
    result = invoke(
        "structure", "structure_build_reaction_complex",
        fragment_paths=[str(initial)], output_path=str(product),
        assembly=dict(reaction_smarts="[O-:1][C:2][C:3][C:4][C:5][Br:6]>>[O+0:1]1[C:2][C:3][C:4][C:5]1.[Br-:6]"),
    )
    candidate, = result["candidates"]
    assert candidate["canonical_smiles"] == "C1CCOC1.[Br-]"
    result = invoke(
        "structure", "structure_conformer_search", input_path=str(product), component_index=0,
        num_conformers=8, write_converged_sdf=True, output_path=str(frames),
    )
    assert result["formal_charge"] == 0 and result["output_to_source"][:5] == [0, 1, 2, 3, 4]

    def review(**settings):
        return invoke(
            "visualization", "visualization_molecular_analysis", project_root=str(root),
            operation="conformer_inputs", engine="orca", source_path=frames.name,
            output_stem="ring-opt", parameters=dict(multiplicity=1, rmsd_angstrom=0.05, **settings),
        )

    wrong = review(review_only=True, smiles=result["canonical_smiles"], charge=0)
    assert wrong["blockers"] == ["candidate_declared_graph_mismatch"]
    preview = result["candidate_preview_parameters"]
    assert preview["smiles"] != result["canonical_smiles"]
    assert preview["expected_sha256"] == result["output_receipt"]["sha256"]
    checked = review(**preview)
    selected = checked["selection"]
    assert 1 < len(selected["frame_indices"]) < checked["frame_count"], selected
    assert not list(root.glob("ring-opt*.inp"))
    frames.write_bytes(frames.read_bytes() + b"\n")
    assert review(**preview)["blockers"] == ["candidate_source_revision_mismatch"]


def test_smiles_question_to_local_screen_and_quantum_fragments(structured_modeling):
    root, invoke = structured_modeling

    def ask(question, **scope):
        return invoke("compute", "chem_compute_research_orchestrate", research_question=question,
                      available_resources=dict(backend="local", **scope), execute=True)

    question = "只有乙醇的 SMILES: CCO,想找低能构象,怎么算,结果能说明什么?"
    plan = ask(question)
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    handoff = plan["analysis_handoff"]
    search = handoff["search_template"]
    assert search["arguments"]["smiles"] == "CCO" and "output_path" not in search["arguments"]
    assert "analysis_handoff" not in ask(question, smiles="COC")
    assert "analysis_handoff" not in ask("SMILES: CCO, SMILES: COC,找低能构象")
    assert "analysis_handoff" not in ask("找低能构象,SMILES: CCO.O")
    assert "analysis_handoff" not in ask("SMILES: CCO,用机器学习筛选构象")
    aromatic = ask("SMILES 是 Cc1ccccc1,如何筛选构象?")
    assert aromatic["analysis_handoff"]["search_template"]["arguments"]["smiles"] == "Cc1ccccc1"
    # A SMILES alone is not a vibrational result. Reuse the same search;
    # do not propose an IR curve or a population from the MMFF order.
    single = ask("SMILES: CO,希望得到一支可追溯的 O-H 红外峰,还缺什么?")
    assert not single["side_effects_executed"] and not single["plan"]["steps"]
    assert single["analysis_handoff"]["search_template"]["arguments"]["smiles"] == "CO"
    assert "plan_dipoles" in single["analysis_handoff"]["next_action"]
    assert "analysis_handoff" not in ask("SMILES: CO,已有日志和实验,为什么红外峰不同?")
    question_ir = "只给乙醇 SMILES: CCO,哪种构象常见,能不能和红外峰对应?"
    ir_plan = ask(question_ir)
    assert not ir_plan["side_effects_executed"] and not ir_plan["plan"]["steps"]
    ir = ir_plan["analysis_handoff"]
    assert not ir["population_inferred"] and not ir["ir_peaks_available"]
    assert "优化末帧" in ir["next_action"] and "自由能" in ir["next_action"]
    assert ir["search_template"] == search and ir["candidate_preview"] == handoff["candidate_preview"]
    assert "analysis_handoff" not in ask(question_ir, smiles="COC")
    assert "analysis_handoff" not in ask("SMILES: CCO,禁止筛选,哪种构象常见,怎么对应红外峰?")
    alternative = ask("SMILES: CCCO,室温下构象比例,怎么对应 IR 峰?")
    assert alternative["analysis_handoff"]["search_template"]["arguments"]["smiles"] == "CCCO"
    # Separate synthetic control: position alone triggers the spectrum tool's
    # explicit warning; this is NOT a computed peak for any screened molecule.
    spectrum = ir["ir_template"]
    assert "peaks" not in spectrum["arguments"]
    warning = invoke(spectrum["server"], spectrum["tool"], **spectrum["arguments"],
                     peaks=[dict(frequency=1000)], x_min=990, x_max=1010)
    assert warning["missing_intensity_unit_height_preview"]["count"] == 1
    search = ir["search_template"]
    target = root / "03_计算" / "ethanol-screen.sdf"
    result = invoke(search["server"], search["tool"], **search["arguments"], output_path=str(target))
    assert result["energy_scope"] == "converged_force_field_screening_not_gibbs"
    preview = handoff["candidate_preview"]
    assert "engine" not in preview["arguments"]
    settings = dict(result["candidate_preview_parameters"], multiplicity=1, rmsd_angstrom=.15, symmetry_aware=True)
    checked = invoke(preview["server"], preview["tool"], **preview["arguments"], project_root=str(root),
                     source_path=result["output_receipt"]["project_relative_path"], engine="pyscf", parameters=settings)
    indices = checked["selection"]["frame_indices"]
    assert 1 < len(indices) < checked["frame_count"]
    for i in indices:
        fragment = checked["candidates"][i]["pyscf_start"]
        assert fragment["charge"] == fragment["spin"] == 0 and len(fragment["atom"]) == 9

    # No quantum logs here: replay only the pinned representatives, not a ranking.
    scope = dict(engine="pyscf", source_path=result["output_receipt"]["project_relative_path"],
                 parameters=dict(settings, preview_scene={"coordinate": [0, 1, 2, 8]}))
    conflict = "同样三个构象,初筛和量化排序相反,我该信哪个,还差什么?"
    followup = ask(conflict, **scope)
    assert not followup["plan"]["steps"] and not followup["side_effects_executed"]
    handoff = followup["analysis_handoff"]
    assert not handoff["comparison_performed"] and "search_template" not in handoff
    assert "只有摘要" in handoff["next_action"]
    replay = handoff["candidate_preview"]

    def recheck():
        return invoke(replay["server"], replay["tool"], **replay["arguments"], project_root=str(root))

    recovered = recheck()
    assert recovered["selection"] == checked["selection"]
    frames = recovered["scene"]["source"]["frame_sources"]
    assert [r["frame_index"] for r in frames] == indices
    assert all(r["sd_record"]["declared_rdkit_screening"] and r["coordinate"] is not None for r in frames)
    replay["arguments"]["parameters"]["expected_sha256"] = "0" * 64
    assert recheck()["blockers"] == ["candidate_source_revision_mismatch"]
    scope["parameters"]["review_only"] = False
    assert "analysis_handoff" not in ask(conflict, **scope)


def test_minimum_and_vibrations_from_one_smiles(structured_modeling):
    root, invoke = structured_modeling

    def ask(question, **scope):
        return invoke("compute", "chem_compute_research_orchestrate", research_question=question,
                      available_resources=dict(backend="local", **scope), execute=True)

    question = "只有甲醇 SMILES: CO,如何验证优化后是不是极小值,再看振动峰?"
    plan = ask(question)
    assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
    handoff = plan["analysis_handoff"]
    assert "优化末帧" in handoff["next_action"] and "无强度" in handoff["next_action"]
    assert "analysis_handoff" not in ask(question, smiles="C=O")
    assert "analysis_handoff" not in ask("SMILES: CO,不要优化,只给我振动频率")
    search = handoff["search_template"]
    assert search["arguments"]["num_conformers"] == 1
    result = invoke(search["server"], search["tool"], **search["arguments"],
                    output_path=str(root / "03_计算" / "start.sdf"))
    preview = handoff["candidate_preview"]
    settings = dict(result["candidate_preview_parameters"], multiplicity=1, rmsd_angstrom=.15, symmetry_aware=True)
    checked = invoke(preview["server"], preview["tool"], **preview["arguments"], project_root=str(root),
                     source_path=result["output_receipt"]["project_relative_path"], engine="pyscf", parameters=settings)
    index, = checked["selection"]["frame_indices"]
    start = checked["candidates"][index]["pyscf_start"]
    assert start["charge"] == start["spin"] == 0 and len(start["atom"]) == 6

    # A specified bond stretch asks for a wavenumber, not necessarily an IR intensity.
    goal = "只给乙醇 SMILES: CCO,想看看 O\u2013H 伸缩在哪,能先算个便宜的参考吗?"
    reference = ask(goal)
    assert not reference["side_effects_executed"] and not reference["plan"]["steps"]
    preview = reference["analysis_handoff"]
    assert preview["search_template"]["arguments"]["smiles"] == "CCO"
    assert "stretch_comparison" in preview["next_action"] and "plan_dipoles" not in preview["next_action"]
    other = ask("SMILES: CN 想查 N-H 键伸缩频率")["analysis_handoff"]
    assert other["search_template"]["arguments"]["smiles"] == "CN"
    assert "analysis_handoff" not in ask("SMILES: CCO,已有日志,如何比较 O-H 伸缩?")
    assert "analysis_handoff" not in ask("SMILES: CCO,想算材料拉伸时的伸缩率")

    # Formula alone does not distinguish ethanol from dimethyl ether.
    question = "手上只有乙醇分子式\uff0c想估计常温气相下 O-H 伸缩峰在哪里\uff0c哪些现有结果能用\uff1f"
    unknown = ask("只有分子式 C2H6O\uff0c想看 O-H 伸缩峰")
    assert "analysis_handoff" not in unknown and "available_resources.smiles" in unknown["next_action"]
    assert not unknown["side_effects_executed"] and "异构体" in unknown["next_action"]
    assert "analysis_handoff" not in ask("分子式 C2H6O\uff0c比较已有日志的 O-H 伸缩峰", smiles="CCO")
    # Agent resolves the explicit chemical name, not the molecular formula.
    named = ask(question, smiles="CCO")
    assert not named["side_effects_executed"] and not named["plan"]["steps"]
    handoff = named["analysis_handoff"]
    assert "先查项目" in handoff["next_action"] and "不代表常温谱" in handoff["next_action"]
    graph = handoff["graph_check"]
    assert graph["graph_formula"] == "C2H6O" and not graph["chemical_name_verified"]
    assert graph["declared_formula"] is None and not graph["issues"]
    assert graph["target_bonds"] == [{"elements": ["O", "H"], "atom_pairs": [[2, 8]]}]
    labelled = question.replace("分子式", "分子式 C2H6O")
    assert ask(labelled, smiles="CCO")["analysis_handoff"]["graph_check"]["declared_formula"] == "C2H6O"
    for goal, smiles, formula, issues in (
        (question, "COC", "C2H6O", ["target_bond_absent"]),
        (labelled, "COC", "C2H6O", ["target_bond_absent"]),
        (labelled, "CC", "C2H6", ["formula_mismatch", "target_bond_absent"]),
        (labelled, "CO", "CH4O", ["formula_mismatch"]),
    ):
        conflict = ask(goal, smiles=smiles)
        assert conflict["planning_status"] == "needs_information" and "analysis_handoff" not in conflict
        assert conflict["graph_check"]["graph_formula"] == formula and conflict["graph_check"]["issues"] == issues
        assert not conflict["side_effects_executed"] and not conflict["plan"]["steps"]
    search = handoff["search_template"]
    assert search["arguments"]["num_conformers"] == 20
    result = invoke(search["server"], search["tool"], **search["arguments"],
                    output_path=str(root / "03_计算" / "alcohol.sdf"))
    assert result["energy_scope"] == "converged_force_field_screening_not_gibbs"
    preview = handoff["candidate_preview"]
    settings = dict(result["candidate_preview_parameters"], multiplicity=1, rmsd_angstrom=.15, symmetry_aware=True)

    def candidates(**overrides):
        return invoke(preview["server"], preview["tool"], **preview["arguments"], project_root=str(root),
                      source_path=result["output_receipt"]["project_relative_path"], engine="orca",
                      output_stem="03_计算/oh", parameters=dict(settings, **overrides))

    checked = candidates()
    indices = checked["selection"]["frame_indices"]
    assert 1 < len(indices) < checked["frame_count"]
    decks = candidates(selection=checked["selection"], review_only=False,
                       keywords="B3LYP def2-SVP TightSCF Opt Freq NoAutoStart", nprocs=1, maxcore_mb=512)
    assert not decks["scientifically_qualified"]
    for index, row in zip(indices, decks["candidates"], strict=True):
        assert row["candidate_id"] == checked["candidates"][index]["candidate_id"]
        artifact = row["artifact"]
        plan = invoke("project", "chem_compute_project_prepare", project_root=str(root), task_id=f"oh-{index}",
                      engine="orca", backend="local", task_family="opt_freq", input_path=artifact["path"],
                      execute=False, receipt_detail="full",
                      resources=dict(nodes=1, ntasks=1, mem="1G", partition="local", walltime="00:20:00"))
        assert plan["status"] == "planned" and not plan["prepare_executed"]
        assert plan["input_identity"][(root / artifact["path"]).name]["sha256"] == artifact["sha256"]
        audit = plan["input_audit"]
        assert audit["frequency_requested"] and audit["optimization_requested"] and not audit["solvent_requests"]
        assert (audit["atom_count"], audit["charge"], audit["multiplicity"]) == (9, 0, 1)


def test_mixed_archives_only_handoff_keeps_structure_and_frame_separate(structured_modeling):
    """One archived Gaussian log; ORCA and both coordinate files are synthetic."""
    from pathlib import Path

    root, invoke = structured_modeling
    logs = dict(a="one.log", b="two.out", c="CONTCAR", d="frame.extxyz")
    archive = Path(__file__).parent / "fixtures/reference_state_calibration/h2_thermo_41472.log"
    (root / logs["a"]).write_bytes(archive.read_bytes())
    (root / logs["b"]).write_text(
        "! HF def2-SVP SP\nTotal Charge Charge .... 0\nMultiplicity Mult .... 2\n"
        "CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n O 0 0 0\n H 0.97 0 0\n\n"
        " *** SCF CONVERGED AFTER 5 CYCLES ***\nFINAL SINGLE POINT ENERGY -75.0\n****ORCA TERMINATED NORMALLY****\n"
    )
    (root / logs["c"]).write_text("Al\n1\n5 0 0\n0 5 0\n0 0 5\nAl\n1\nDirect\n0 0 0\n")
    (root / logs["d"]).write_text(
        '3\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        "O 0 0 0\nH 0.95 0 0\nH -0.24 0.93 0\n"
    )
    before = {path: (root / path).read_bytes() for path in logs.values()}
    question = "只用现有输出说明哪个问题能回答、哪份证据还缺,不启动新计算"

    def route(goal, sources):
        plan = invoke("compute", "chem_compute_research_orchestrate", research_question=goal,
                      available_resources={"local_outputs": sources}, execute=True)
        assert not plan["side_effects_executed"] and not plan["plan"]["steps"]
        return plan.get("analysis_handoff", {})

    handoff = route(question, logs)
    assert handoff["inventory_only"] and not handoff["comparison_performed"]
    rows = invoke(handoff["server"], handoff["tool"], **handoff["summary_request"], project_root=str(root))["rows"]
    assert {r["path"]: r["engine"] for r in rows} == {"one.log": "gaussian", "two.out": "orca"}
    for label, atoms in (("c", 1), ("d", 3)):
        item = handoff["independent_sources"][label]
        invocation = item["structure_request"]
        result = invoke(invocation["server"], invocation["tool"], **invocation["arguments"])
        assert result["side_effect_level"] == "P0_readonly" and not result["output_refs"]
        assert result["periodic"] and result["atom_count"] == atoms
        assert item["expected_sha256"] == result["identity_record"]["source_sha256"]
    assert "收敛" in handoff["next_action"] and "采样" in handoff["next_action"]
    documented = route("只使用现有 VASP、Gaussian 和 MD 输出,重建哪一条机理证据已经足够、哪一条仍缺失;本轮不提交新作业。", logs)
    assert [s["engine"] for s in documented["summary_request"]["parameters"]["sources"]] == ["gaussian"]
    assert "reason" in documented["independent_sources"]["b"]
    blocked = route(question, dict(logs, d="../frame.extxyz"))
    assert "structure_request" not in blocked["independent_sources"]["d"]
    assert not route(question + ",不要读取日志", logs)
    assert before == {path: (root / path).read_bytes() for path in logs.values()}
