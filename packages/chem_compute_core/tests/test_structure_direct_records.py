"""Graph-preserving chemistry and source-to-output row checks."""

import io

import numpy as np
import pytest
from test_modeling_offline_handoffs import _router

Chem = pytest.importorskip("rdkit.Chem")
ase = pytest.importorskip("ase")


def _sdf(smiles, **props):
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    for name, value in props.items():
        mol.SetProp(name, value)
    buf = io.StringIO()
    with Chem.SDWriter(buf) as writer:
        writer.write(mol)
    return buf.getvalue()


def test_declared_graph_survives_explicit_frame_and_xyz(tmp_path):
    source = tmp_path / "two.sdf"
    selected = _sdf("[15NH2:9]C[C@H](F)Cl", donor_idx0="0", multiplicity="1")
    source.write_text(_sdf("C") + selected)
    check = "structure_check_connectivity"
    convert = "structure_convert_with_ase"
    xyz = tmp_path / "ordered.extxyz"
    target = tmp_path / "roundtrip.sdf"
    with _router(tmp_path) as run:
        run(check, dict(structure_path=str(source)), reject="single_molecule_input_required")
        result = run(check, dict(structure_path=str(source), frame=-1))
        identity = result["identity_record"]
        assert identity["frame_index"] == 1
        assert identity["donor_idx0"] == [0]
        assert identity["source_atom_mapping"][0]["isotope"] == 15
        assert identity["source_atom_mapping"][0]["atom_map_number"] == 9
        assert identity["spin_multiplicity"]["value"] == 1
        assert result["bond_count"] == 4
        result = run(convert, dict(input_path=str(source), output_path=str(xyz), frame=1))
        assert result["status"] == "completed"
        assert (
            run(check, dict(structure_path=str(xyz)))["identity_record"]["candidate_bonds"]
            == identity["candidate_bonds"]
        )
        result = run(convert, dict(input_path=str(xyz), output_path=str(target)))
        assert result["status"] == "completed"
        assert target.read_text() == selected
        assert result["sd_frame"] == 1


def test_periodic_mask_and_species_mapping(tmp_path):
    from ase.constraints import FixAtoms
    from ase.io import read, write

    source = tmp_path / "trajectory.extxyz"
    poscar = tmp_path / "POSCAR"
    atoms = ase.Atoms(
        "COC",
        positions=[[0, 0, 0], [0, 4.8, 0], [4.7, 0, 0]],
        cell=[5, 5, 8],
        pbc=[True, False, False],
    )
    atoms.new_array("atom_id", np.array([17, 5, 21]))
    atoms.set_constraint(FixAtoms(indices=[1]))
    write(source, [atoms, atoms])
    with _router(tmp_path) as run:
        args = dict(input_path=str(source), output_path=str(poscar))
        convert = "structure_convert_with_ase"
        blocked = run(convert, args)
        assert blocked["status"] != "completed" and not poscar.exists()
        row = run("structure_check_connectivity", dict(structure_path=str(source), frame=0))
        assert row["min_distance"] == pytest.approx(0.3)
        assert row["component_count"] == 2
        assert (
            row["identity_record"]["source_atom_mapping"][1]["move_mask_cartesian"] == [False] * 3
        )
        result = run(convert, dict(args, frame=0))
        assert result["command_preview"][2].startswith("<embedded Python ")
        assert result["command_preview"][4] == str(poscar)
        mapping = result["atom_mapping"]
        assert mapping["potcar_order"] == ["C", "O"]
        assert mapping["output_to_source"] == [0, 2, 1]
        assert mapping["output_atom_ids"] == [17, 21, 5]
        after = read(poscar)
        assert after.get_chemical_symbols() == ["C", "C", "O"]
        assert after.constraints[0].get_indices().tolist() == [2]
        np.testing.assert_allclose(after.positions[mapping["source_to_output"]], atoms.positions)
        reread = run("structure_check_connectivity", dict(structure_path=str(poscar)))
        assert (
            reread["identity_record"]["source_atom_mapping"][2]["move_mask_direct"] == [False] * 3
        )


def test_balanced_closure_and_exchange(tmp_path):
    react = "structure_build_reaction_complex"
    path = tmp_path / "precursor.sdf"
    path.write_text(_sdf("[O-]CCBr"))
    output = tmp_path / "rings.sdf"
    template = "[O-:1]-[C:2]-[C:3]-[Br:4]>>[O+0:1]1-[C:2]-[C:3]-1.[Br-:4]"
    args = dict(fragment_paths=[str(path)], output_path=str(output))
    with _router(tmp_path) as run:
        for bad, reason in [
            (template.split(".")[0], "reaction_mapping_not_conserved"),
            ("[C:1]-[C:2]>>[C:1]=[C:2]", "reaction_hydrogen_balance_changed"),
            ("[Br:1]>>[Cl:1]", "reaction_element_or_isotope_changed"),
            ("[Br:1]>>[79Br:1]", "reaction_element_or_isotope_changed"),
            ("[O-:1]>>[O+0:1]", "reaction_charge_changed"),
            ("[Br:1]>O>[Br:1]", "unmapped_reaction_agents_not_supported"),
        ]:
            run(react, dict(args, assembly={"reaction_smarts": bad}), reject=reason)
            assert not output.exists()
        result = run(react, dict(args, assembly={"reaction_smarts": template}))
        assert result["status"] == "ok", result
        [candidate] = result["candidates"]
        assert candidate["canonical_smiles"] == "C1CO1.[Br-]"
        product = Chem.SDMolSupplier(str(output), removeHs=False)[0]
        assert Chem.GetFormalCharge(product) == -1 and product.GetRingInfo().NumRings() == 1
        assert sorted(candidate["output_to_source"]) == [[0, i] for i in range(4)]
        assert candidate["candidate_id"] == product.GetProp("candidate_id")
        assert not product.GetConformer().Is3D()
        run(react, dict(args, assembly={"reaction_smarts": template}), reject="local_output_exists")

        path.write_text(_sdf("BrCCBr"))
        oxygen = tmp_path / "oxygen.sdf"
        oxygen.write_text(_sdf("[OH-]"))
        args = dict(
            fragment_paths=[str(path), str(oxygen)],
            output_path=str(tmp_path / "exchange.sdf"),
            assembly={"reaction_smarts": "[C:1][Br:2].[O-:3]>>[C:1][O+0:3].[Br-:2]"},
        )
        row = run(react, args)
        [candidate] = row["candidates"]
        assert candidate["canonical_smiles"] == "OCCBr.[Br-]"
        assert row["matches_examined"] == 2 and row["enumeration_complete"]
        assert len(candidate["equivalent_mappings"]) == 1
        assert [1, 0] in candidate["output_to_source"]
        args["output_path"] = str(tmp_path / "partial.sdf")
        args["assembly"]["max_matches"] = 1
        assert not run(react, args)["enumeration_complete"]
        path.write_text(_sdf("BrCC(Br)C"))
        args["output_path"] = str(tmp_path / "mixed.sdf")
        args["assembly"] = {"reaction_smarts": "[C:1][Br:2].[O-:3]>>[CH2:1][O+0:3].[Br-:2]"}
        mixed = run(react, args)
        assert "some_reaction_matches_rejected" in mixed["warnings"]
        assert len(mixed["rejected_matches"]) == 1
        assert mixed["candidates"][0]["canonical_smiles"] == "CC(Br)CO.[Br-]"


def test_nonperiodic_cell_shear_cannot_shift_distance(tmp_path):
    path = tmp_path / "skew.extxyz"
    path.write_text(
        '2\nLattice="3 0 0 14 4 0 0 0 10" Properties=species:S:1:pos:R:3 pbc="T F F"\nH 0 0 0\nH 0.1 2 0\n'
    )
    with _router(tmp_path) as run:
        row = run("structure_check_connectivity", dict(structure_path=str(path)))
        assert row["min_distance"] == pytest.approx(np.hypot(0.1, 2))


def test_candidate_declared_state_checked_even_if_spin_omitted():
    from chem_compute_core.molecular_candidates import candidates

    good = b"3\nmultiplicity=1\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n"
    bad = good.replace(b"multiplicity=1", b"multiplicity=3")
    params = dict(smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.1, skip_invalid_frames=True)
    a, b, c = candidates(good + b"\n" + bad + b"\n" + good, params)
    assert b["reason"] == "candidate_electronic_state_mismatch"
    assert c["duplicate_of"] == a["candidate_id"]


def test_rdkit_source_rows_and_state_survive_but_energy_does_not(tmp_path):
    source = tmp_path / "two.sdf"
    source.write_text(
        _sdf("C") + _sdf("NCCO", donor_idx0="0,3", charge="0", multiplicity="1", energy="-42")
    )
    output = tmp_path / "selected.sdf"
    with _router(tmp_path) as run:
        row = run(
            "structure_conformer_search",
            dict(input_path=str(source), output_path=str(output), frame=-1, num_conformers=2),
        )
        assert row["status"] == "ok", row
        assert row["source_frame"] == 1
        assert row["output_to_source"] == [0, 1, 2, 3] + [None] * 7
        mol = Chem.SDMolSupplier(str(output), removeHs=False)[0]
        assert mol.GetProp("donor_idx0") == "0,3"
        assert mol.GetProp("multiplicity") == "1" and not mol.HasProp("energy")
        for element in ("Fe", "Ni"):
            target = tmp_path / (element + ".sdf")
            args = dict(
                fragment_paths=[str(output)],
                output_path=str(target),
                assembly=dict(
                    coordination=dict(
                        metal=element, formal_charge=2, position_angstrom="donor_centroid"
                    )
                ),
            )
            assembled = run("structure_build_reaction_complex", args)
            assert assembled["status"] == "ok", assembled
            graph = run("structure_check_connectivity", dict(structure_path=str(target)))[
                "identity_record"
            ]
            assert graph["charge"]["value"] == 2
            assert graph["spin_multiplicity"]["value"] is None
            assert graph["donor_idx0"] == [0, 3]
            assert [
                (b["source_index_i"], b["source_index_j"])
                for b in graph["candidate_bonds"]
                if b["bond_type"] == "DATIVE"
            ] == [(0, 11), (3, 11)]


def test_candidate_export_remaps_site_ids_and_fixed_row():
    from chem_compute_core.project_structure_candidates import geometry_from_source
    from chem_compute_core.project_structure_conversion import serialize_structure_candidate
    from chem_compute_core.project_structure_io import read_xyz_structure

    raw = (
        b'3\nLattice="5 0 0 0 5 0 0 0 8" Properties=species:S:1:pos:R:3:atom_id:I:1:move_mask:L:1 pbc="T F F"\n'
        b"C 0 0 0 17 T\nO 0 2 0 5 F\nC 1 0 0 21 T\n"
    )
    source = read_xyz_structure("ml", "mixed.extxyz", raw)
    result = serialize_structure_candidate(
        source, geometry_from_source(source), "vasp", require_ack=False
    )
    dto = result["structure"]
    assert dto["symbols"] == ["C", "C", "O"]
    assert result["lineage"]["site_mapping"][source["site_ids"][1]] == dto["site_ids"][2]
    assert dto["constraints"][0]["site_id"] == dto["site_ids"][2]
    assert "species_potentials_and_basis" in result["requires_regeneration"]
    assert dto["metadata"]["atom_mapping"]["output_atom_ids"] == [17, 21, 5]
    assert not result["losses_acknowledged"]


def test_trailing_frames_and_invalid_first_record_do_not_hide_selection():
    from chem_compute_core.project_structure_io import read_sd_record, read_xyz_record

    frame = b"1\ncharge=0 multiplicity=2\nH 0 0 0\n"
    with pytest.raises(ValueError, match="single XYZ"):
        read_xyz_record(frame + b"\n" + frame, None)
    with pytest.raises(ValueError, match="truncated"):
        read_xyz_record(frame + b"\n1\nmissing\n", 0)
    _, info = read_xyz_record(frame + b"\n" + frame, -1)
    assert info["frame_count"] == 2 and info["spin_multiplicity"]["value"] == 2
    content = b"invalid\n$$$$\n" + _sdf("O").encode()
    mol, _, index, count = read_sd_record(content, 1)
    assert (mol.GetNumAtoms(), index, count) == (1, 1, 2)
    with pytest.raises(ValueError, match="invalid_molecular_geometry"):
        read_sd_record(content, 0)


def test_bound_candidate_state_graph_and_stale_coordinates():
    from ase.io import write
    from chem_compute_core.molecular_candidates import candidates
    from chem_compute_core.project_structure_io import sd_atoms
    from rdkit.Chem import AllChem

    def frame(smiles, spin, shift=0.0):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
        mol.SetProp("multiplicity", str(spin))
        sd = io.StringIO()
        with Chem.SDWriter(sd) as w:
            w.write(mol)
        atoms, _ = sd_atoms(sd.getvalue().encode(), None)
        atoms.positions[0, 0] += shift
        buf = io.StringIO()
        write(buf, atoms, format="extxyz")
        return buf.getvalue().encode()

    good = frame("O", 1)
    raw = good + frame("O", 3) + frame("[18OH2]", 1) + frame("O", 1, 0.01) + good
    params = dict(smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.1, skip_invalid_frames=True)
    a, b, c, d, e = candidates(raw, params)
    assert b["reason"] == "candidate_electronic_state_mismatch"
    assert c["reason"] == "candidate_declared_graph_mismatch"
    assert d["reason"] == "bound_sd_record_geometry_or_mapping_changed"
    assert e["duplicate_of"] == a["candidate_id"] and e["duplicate_of_frame_index"] == 0


def test_graph_key_distinguishes_regioisomers_and_enantiomers():
    from chem_compute_core.molecular_reactions import assemble_sd_records

    def react(smiles):
        sd, report = assemble_sd_records(
            [_sdf(smiles).encode(), _sdf("[OH-]").encode()],
            {"reaction_smarts": "[C:1][Br:2].[O-:3]>>[C:1][O+0:3].[Br-:2]"},
        )
        products = list(Chem.ForwardSDMolSupplier(io.BytesIO(sd.encode()), removeHs=False))
        assert len(products) == len(report["candidates"]) == 2
        assert all(not row["unassigned_stereo_count"] for row in report["candidates"])
        return {mol.GetProp("candidate_id") for mol in products}

    r = react("BrC[C@H](F)CCBr")
    s = react("BrC[C@@H](F)CCBr")
    assert len(r | s) == 4
    assert react("[Br:17]C[C@H](F)CCBr") == r


def test_trajectory_recovers_blank_separators_and_rejects_id_swap(tmp_path):
    from ase.io import read

    row = "2\nProperties=species:S:1:pos:R:3:atom_id:I:1\nH 0 0 0 11\nH 0.8 0 0 22\n"
    left = tmp_path / "a.extxyz"
    left.write_text(row + "\n" + row)
    right = tmp_path / "b.extxyz"
    right.write_text(row.replace("11", "33"))
    target = tmp_path / "out.extxyz"
    args = dict(input_path=str(left), append_input_paths=[str(right)], output_path=str(target))
    with _router(tmp_path) as run:
        fail = run("structure_convert_with_ase", args)
        assert (
            fail["status"] != "completed"
            and "trajectory_atoms_or_periodicity_changed" in fail["stderr"]
        )
        assert not target.exists()
        right.write_text(row)
        assert run("structure_convert_with_ase", args)["status"] == "completed"
        frames = read(target, index=":")
        assert len(frames) == 3 and all(f.arrays["atom_id"].tolist() == [11, 22] for f in frames)


def test_coordination_requires_explicit_carrier_and_state(tmp_path):
    path = tmp_path / "ligand.sdf"
    path.write_text(_sdf("NCCO"))
    target = tmp_path / "complex.sdf"
    config = dict(metal="Fe", formal_charge=2, position_angstrom="donor_centroid")
    with _router(tmp_path) as run:
        for opt, reason in [
            (config, "explicit_unique_donor_indices_required"),
            (dict(config, donor_idx0=[0, 8]), "explicit_unique_donor_indices_required"),
            (
                dict(config, donor_idx0=[0, 3], metal="H"),
                "explicit_metal_and_formal_charge_required",
            ),
            (dict(config, donor_idx0=[0, 3]), "three_dimensional_ligand_required"),
        ]:
            run(
                "structure_build_reaction_complex",
                dict(
                    fragment_paths=[str(path)],
                    output_path=str(target),
                    assembly={"coordination": opt},
                ),
                reject=reason,
            )
            assert not target.exists()


def test_xyz_smiles_cannot_override_observed_handedness(tmp_path):
    from rdkit.Chem import AllChem

    smiles = "C[C@H](O)F"
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=55) == 0
    source = tmp_path / "hand.xyz"
    source.write_text(Chem.MolToXYZBlock(molecule))
    target = tmp_path / "optimized.sdf"
    name = "structure_mmff_optimize"
    with _router(tmp_path) as run:
        args = dict(input_path=str(source), output_path=str(target))
        run(name, dict(args, smiles="C[C@@H](O)F"), reject="candidate_stereochemistry_changed")
        assert not target.exists()
        result = run(name, dict(args, smiles=smiles))
        assert result["canonical_smiles"] == smiles
        assert Chem.MolToSmiles(Chem.SDMolSupplier(str(target))[0]) == smiles


def test_complete_conformer_ranking_exceeds_diagnostic_tail(tmp_path):
    target = tmp_path / "ranked.sdf"
    with _router(tmp_path) as run:
        row = run(
            "structure_conformer_search",
            dict(smiles="CCO", output_path=str(target), num_conformers=200),
        )
    assert row["status"] == "ok" and row["conformer_count"] == 200
    assert len(row["conformers"]) == 200
    accepted = [c for c in row["conformers"] if c["converged"]]
    best = min(accepted, key=lambda c: c["energy"])
    assert best["conformer_id"] == row["selected_conformer_id"]
    assert best["energy"] == row["energy"]
    assert Chem.MolToSmiles(Chem.SDMolSupplier(str(target))[0]) == "CCO"


@pytest.mark.parametrize(
    ("columns", "row", "error"),
    [
        ("species:S:1:velocity:R:3", "O 1 2 3", "xyz_elements_and_positions_required"),
        ("pos:R:3", "1 2 3", "xyz_elements_and_positions_required"),
        ("species:S:1:pos:R:3", "O 0 1 2 6", "xyz_column_count_mismatch"),
        ("species:S:1:pos:R:3:Z:I:1", "O 1 2 3 6", "extxyz_species_number_mismatch"),
    ],
)
def test_missing_coordinates_and_ambiguous_extxyz_fields(columns, row, error):
    from chem_compute_core.project_structure_io import read_xyz_record

    with pytest.raises(ValueError, match=error):
        read_xyz_record(f"1\nProperties={columns}\n{row}\n".encode(), None)


@pytest.mark.parametrize("assemble", [True, False])
def test_wide_ctab_labels_survive_ring_and_conformer_export(tmp_path, assemble):
    source = tmp_path / "mapped.sdf"
    product = tmp_path / "product.sdf"
    mol = Chem.MolFromSmiles("[O-:1274]CCCBr" if assemble else "[NH2:1274]CCO")
    with Chem.SDWriter(str(source)) as writer:
        writer.SetForceV3000(True)
        writer.write(mol)
    with _router(tmp_path) as run:
        if assemble:
            result = run(
                "structure_build_reaction_complex",
                dict(
                    fragment_paths=[str(source)],
                    output_path=str(product),
                    assembly=dict(
                        reaction_smarts="[O-:1][C:2][C:3][C:4][Br:5]>>[O+0:1]1[C:2][C:3][C:4]1.[Br-:5]"
                    ),
                ),
            )
            [candidate] = result["candidates"]
            assert candidate["canonical_smiles"] == "C1COC1.[Br-]"
            index = candidate["output_to_source"].index([0, 0])
        else:
            result = run(
                "structure_conformer_search",
                dict(input_path=str(source), output_path=str(product), num_conformers=2),
            )
            index = result["output_to_source"].index(0)
        identity = run("structure_check_connectivity", dict(structure_path=str(product)))[
            "identity_record"
        ]
        assert identity["source_atom_mapping"][index]["atom_map_number"] == 1274
