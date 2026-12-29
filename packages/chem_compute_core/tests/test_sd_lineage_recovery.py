"""SD declarations and source rows through graph, preparation and adsorption boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chem_compute_core.project_structure_io import sd_atoms
from test_modeling_offline_handoffs import _example, _router
from test_structure_direct_records import _sdf

PARENT = dict(source_sha256="a" * 64, source_frame="0", output_to_source="[0,1]")
RECORD = dict(source_sha256="b" * 64, record_sha256="c" * 64, frame=0)
SOURCES = json.dumps([RECORD])


def _info(**tags):
    return sd_atoms(_sdf("CO", **tags).encode(), None)[1]


@pytest.mark.parametrize("tag", ["formal_charge", "TOTAL_CHARGE", "Net_Charge"])
def test_charge_declarations_must_match_ctab(tag):
    with pytest.raises(ValueError, match="declared_charge_disagrees_with_graph"):
        _info(charge="0", **{tag: "1"})
    assert _info(charge="0", **{tag: "0"})["charge"]["value"] == 0


def test_spin_annotations_are_distinct_from_explicit_multiplicity():
    with pytest.raises(ValueError, match="conflicting_sd_spin"):
        _info(multiplicity="1", spin="2")
    info = _info(spin="0", spin_multiplicity="1", supplier_spin="quintet")
    assert info["spin_multiplicity"]["value"] == 1
    info = _info(spin="2")
    assert info["spin_multiplicity"]["value"] is None and info["sd_spin"] == "2"
    assert "sd_spin" not in _info(spin_density="0.7", energy_spin="0", partial_charge="-1.2")
    assert _info(spin="SiNgLeT", multiplicity="1")["sd_spin"] == "SiNgLeT"
    assert _info(spin="user_defined", multiplicity="1")["sd_spin"] == "user_defined"
    with pytest.raises(ValueError, match="conflicting_sd_spin"):
        _info(spin="triplet", multiplicity="1")


def test_sd_declarations_do_not_use_python_digit_separators():
    for fields, error in [
        ({"donor_idx0": "0_1"}, "invalid_donor_idx0"),
        ({"total_charge": "_0_"}, "invalid_declared_charge"),
        ({"multiplicity": "0_1"}, "invalid_multiplicity"),
    ]:
        with pytest.raises(ValueError, match=error):
            _info(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        dict(source_sha256="x", source_frame="0"),
        dict(output_to_source="[0]"),
        dict(source_component_index="1"),
        dict(PARENT, source_records=SOURCES),
        dict(PARENT, output_to_source="[true,0]"),
        dict(PARENT, output_to_source="[0,0]"),
        dict(PARENT, output_to_source="[0,null]"),
        dict(PARENT, source_frame="-1"),
        dict(PARENT, source_frame="0.0"),
        dict(PARENT, source_frame="1_0"),
        dict(PARENT, source_component_index="1_0"),
        dict(PARENT, output_to_source="[0,1,2]"),
        dict(PARENT, output_to_source="[44,9]"),
    ],
)
def test_explicit_conformer_map_must_be_complete(fields):
    with pytest.raises(ValueError, match="invalid_conformer_parent_mapping"):
        _info(**fields)
    assert _info(**PARENT)["declared_parent"]["output_to_source"] == [0, 1]


def test_component_subset_and_partial_ctab_labels_are_not_global_row_numbers():
    info = _info(**dict(PARENT, source_component_index="1", output_to_source="[4,2]"))
    assert info["declared_parent"]["output_to_source"] == [4, 2]
    with pytest.raises(ValueError, match="invalid_conformer_parent_mapping"):
        sd_atoms(_sdf("[H][H]", **dict(PARENT, output_to_source="[null,null]")).encode(), None)
    _, info = sd_atoms(
        _sdf("[CH3:7]O", source_name="vendor", parent_compound="other").encode(), None
    )
    assert "declared_parent" not in info
    assert [p["atom_map_number"] for p in info["atom_properties"]] == [7, 0]


@pytest.mark.parametrize(
    "sources,rows",
    [
        (SOURCES, "[[0,0],[0,0]]"),
        (SOURCES, "[[0,0],[1,0]]"),
        (SOURCES, "[[0,0],[0,5]]"),
        (SOURCES, "[[0,0],[0,false]]"),
        (SOURCES, "[[0,0],null]"),
        (SOURCES, "[0,1]"),
        (SOURCES, "not-json"),
        ("[]", "[[0,0],[0,1]]"),
        (json.dumps([dict(RECORD, frame=True)]), "[[0,0],[0,1]]"),
        (json.dumps([dict(RECORD, record_sha256="broken")]), "[[0,0],[0,1]]"),
        (json.dumps([dict(RECORD, source_sha256="broken")]), "[[0,0],[0,1]]"),
    ],
)
def test_assembly_records_have_independent_row_spaces(sources, rows):
    with pytest.raises(ValueError, match="invalid_assembly_parent_mapping"):
        _info(source_records=sources, output_to_source=rows)
    info = _info(source_records=json.dumps([RECORD, RECORD]), output_to_source="[[1,0],[0,0]]")
    assert info["declared_parent"]["output_to_source"] == [[1, 0], [0, 0]]


def test_bound_carrier_cannot_override_embedded_declarations():
    from io import StringIO

    from ase.io import write
    from chem_compute_core.project_structure_io import read_xyz_record

    raw = _sdf("O", charge="0", donor_idx0="0", multiplicity="1").encode()
    stream = StringIO()
    write(stream, sd_atoms(raw, None)[0], format="extxyz")

    def read(extra):
        content = stream.getvalue().replace(" pbc=", f" {extra} pbc=")
        return read_xyz_record(content.encode(), None)[1]

    for extra, expected in [
        ("total_charge=1", "bound_sd_record_state_changed"),
        ("total_charge=1e-999", "invalid_declared_charge"),
        ("net_charge=0_0", "invalid_declared_charge"),
        ("spin=1.00000000000000001", "conflicting_sd_spin"),
        ("Formal_Charge=2", "bound_sd_record_state_changed"),
        ("spin=2", "conflicting_sd_spin"),
        ("donor_idx0=9", "bound_sd_record_donors_changed"),
        ("output_to_source=0", "bound_sd_record_parent_redeclared"),
        ("net_charge=1 NET_charge=0", "duplicate_extxyz_key|bound_sd_record_state_changed"),
    ]:
        with pytest.raises(ValueError, match=expected):
            read(extra)
    info = read('formal_charge=0 total_charge=0 donor_idx0=0 vendor_note="charge=2"')
    assert info["charge"]["value"] == 0 and info["donor_idx0"] == [0]


def test_invalid_selected_parent_cannot_publish_carrier_or_conformer(tmp_path):
    from hashlib import sha256

    prepare = "structure_conformer_search"
    convert = "structure_convert_with_ase"
    check = "structure_check_connectivity"
    ensemble = tmp_path / "ensemble.sdf"
    target = tmp_path / "conformer.sdf"
    carrier = tmp_path / "ligand.extxyz"
    bad = _sdf("NCCO", charge="0", Formal_Charge="1")
    good = _sdf(
        "NCCO", charge="0", TOTAL_CHARGE="0", Spin_Multiplicity="1", Donor_idx0="0,3", energy="-999"
    )
    prep = _example(prepare, "selected_conformer", tmp_path)
    export = dict(_example(convert, "graph_carrier", tmp_path), input_path=str(ensemble), frame=1)
    with _router(tmp_path) as run:
        for record, reason in [
            (bad, "declared_charge_disagrees_with_graph"),
            (_sdf("NCCO", output_to_source="[0]"), "invalid_conformer_parent_mapping"),
        ]:
            ensemble.write_text(good + record)
            run(check, dict(structure_path=str(ensemble), frame=1), reject=reason)
            run(prepare, prep, reject=reason)
            assert reason in run(convert, export)["blockers"]
            assert not target.exists() and not carrier.exists()
        ensemble.write_text(bad + good)
        details = run(prepare, prep)
        assert details["status"] == "ok"
        assert details["spin_multiplicity"] == 1
        assert b"-999" not in target.read_bytes()
        assert target.read_text().casefold().count("<donor_idx0>") == 1
        assert b"<Donor_idx0>" in ensemble.read_bytes()
        source_hash = sha256(ensemble.read_bytes()).hexdigest()
        result = run(convert, dict(export, input_path=str(target), frame=0))
        parent = result["declared_parent"]
        assert parent["frame"] == 1 and parent["source_sha256"] == source_hash
        assert parent["output_to_source"] == [0, 1, 2, 3] + [None] * 7
        info = run(check, dict(structure_path=str(carrier)))["identity_record"]
        assert info["declared_parent"] == parent
        assert info["donor_idx0"] == [0, 3]
        assert (
            run(convert, _example(convert, "graph_restore", tmp_path))["declared_parent"] == parent
        )
        assert (tmp_path / "restored.sdf").read_bytes() == target.read_bytes()


def test_sparse_ctab_labels_follow_species_reordering(tmp_path):
    from io import BytesIO

    from rdkit import Chem
    from test_structure_endpoint_mapping import _inputs
    from test_structure_molecular_handoff import _oh

    _inputs(tmp_path)
    mol = next(Chem.ForwardSDMolSupplier(BytesIO(_oh().encode()), removeHs=False))
    mol.GetAtomWithIdx(1).SetAtomMapNum(77)
    mol.GetAtomWithIdx(1).SetIsotope(18)
    with Chem.SDWriter(str(tmp_path / "trajectory.sdf")) as writer:
        writer.write(mol)
        writer.write(mol)
    with _router(tmp_path) as run:
        build = "structure_build_adsorption_sites"
        model = run(build, _example(build, "selected_oh", tmp_path))
        [candidate] = model["candidates"]
        report = run(
            "structure_adsorption_preflight",
            dict(structure_path=candidate["path"], candidate_manifest_path=model["manifest_path"]),
        )
        mapped = report["mapped_adsorbate"]
        h, o = mapped["source_ctab_atoms"]
        assert [h["target_index"], o["target_index"]] == mapped["source_to_target"] == [4, 3]
        assert h["atom_map_number"] == 0 and o["atom_map_number"] == 77
        assert o["source_index"] == 1 and mapped["donor_indices"] == [3]
        assert o["isotope"] == 18 and o["radical_electrons"] == 1
        assert mapped["charge"]["value"] == 0 and mapped["spin_multiplicity"]["value"] == 2


def test_balanced_two_nh_and_mapped_new_metal(tmp_path):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from test_structure_endpoint_mapping import _inputs

    ring = "structure_build_reaction_complex"
    check = "structure_check_connectivity"
    prepare = "structure_conformer_search"
    build = "structure_build_adsorption_sites"
    carrier = "structure_convert_with_ase"
    source = tmp_path / "precursor.sdf"
    source.write_text(_sdf("[NH-]CCBr"))
    with _router(tmp_path) as run:
        args = _example(ring, "two_nh", tmp_path)
        args["fragment_paths"] = [str(source)] * 2
        [candidate] = run(ring, args)["candidates"]
        sd = Path(args["output_path"])
        mol = Chem.SDMolSupplier(str(sd), removeHs=False)[0]
        assert CalcMolFormula(mol) == "C4H10Br2N2-2"
        assert [a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetSymbol() == "N"] == [1, 1]
        parent = run(check, dict(structure_path=str(sd)))["identity_record"]["declared_parent"]
        assert parent["output_to_source"] == candidate["output_to_source"]
        assert sorted(parent["output_to_source"]) == [[i, j] for i in range(2) for j in range(4)]
        assert len(parent["source_records"]) == 2
        product = run(prepare, _example(prepare, "ring_component", tmp_path))
        assert product["formal_charge"] == 0 and product["spin_multiplicity"] is None
        assert product["output_to_source"] == list(range(6)) + [None] * 10
        ligand = tmp_path / "ligand.sdf"
        run(prepare, dict(smiles="NCCO", output_path=str(ligand), num_conformers=2))
        assembly = _example(ring, "donor_metal", tmp_path)
        assembly["fragment_paths"] = [str(ligand)]
        assembly["assembly"]["coordination"].update(metal="Zn", donor_idx0=[0, 3])
        report = run(ring, assembly)
        [c] = report["candidates"]
        assert report["coordination_energy"] == {
            "status": "not_evaluated",
            "value": None,
            "reason": "requires_consistent_complex_ligand_and_metal_reference_energies",
        }
        ext = tmp_path / "complex.extxyz"
        bound = run(
            carrier,
            dict(input_path=assembly["output_path"], output_path=str(ext), output_format="extxyz"),
        )
        assert bound["declared_parent"]["output_to_source"] == c["output_to_source"]
        req = _inputs(tmp_path)
        req.pop("placement")
        [placed] = run(build, dict(req, adsorbate_path=str(ext), site_types=["top"]))["candidates"]
        graph = run(
            "structure_adsorption_preflight",
            dict(
                structure_path=placed["path"],
                candidate_manifest_path=str(tmp_path / "poses/adsorption_candidates.json"),
            ),
        )["mapped_adsorbate"]
        assert graph["charge"]["value"] == 2 and graph["spin_multiplicity"]["value"] is None
        assert graph["donor_indices"] == [4, 3]
        assert graph["declared_parent"]["target_rows"][-1] == {
            "target_index": 14,
            "parent_index": None,
        }
        assert graph["declared_parent"]["target_rows"][3] == {
            "target_index": 3,
            "parent_index": [0, 3],
        }
        assert "energy" not in c
