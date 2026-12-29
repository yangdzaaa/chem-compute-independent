"""Molecular records, surface candidates, and geometry-only endpoint reuse."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from ase.io import read, write
from rdkit import Chem
from test_modeling_offline_handoffs import _example, _router
from test_structure_endpoint_mapping import _inputs

BUILD = "structure_build_adsorption_sites"
CHECK = "structure_adsorption_preflight"


def _oh(offset=0.0):
    mol = Chem.RenumberAtoms(Chem.AddHs(Chem.MolFromSmiles("[OH]")), [1, 0])
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, [9.0, -3.0, offset + 1.0])
    conf.SetAtomPosition(1, [9.0, -3.0, offset])
    mol.AddConformer(conf)
    mol.SetProp("donor_idx0", "1")
    mol.SetProp("multiplicity", "2")
    buf = io.StringIO()
    with Chem.SDWriter(buf) as writer:
        writer.write(mol)
    return buf.getvalue()


def test_repeated_site_does_not_poison_manifest(tmp_path):
    args = _inputs(tmp_path)
    args.pop("placement")
    args["site_types"] = ["top", "top", "TOP", "bridge"]
    with _router(tmp_path) as run:
        built = run(BUILD, args)
        assert [c["site_type"] for c in built["candidates"]] == ["top", "bridge"]
        assert built["selection_policy"]["request_to_candidate"] == [0, 0, 0, 1]
        for row in built["candidates"]:
            audit = run(
                CHECK,
                dict(structure_path=row["path"], candidate_manifest_path=built["manifest_path"]),
            )
            assert not any("mapping_invalid" in e for e in audit["problems"])
        assert len(list((tmp_path / "poses").glob("POSCAR.*"))) == 2


def test_selected_graph_survives_mixed_order_and_endpoint(tmp_path):
    args = _inputs(tmp_path)
    source = tmp_path / "trajectory.sdf"
    source.write_text(_oh(-15.0) + _oh(17.0))
    args["adsorbate_path"] = str(source)
    args["placement"]["molecule_index"] = 1
    with _router(tmp_path) as run:
        run(BUILD, args, reject="single_molecule_input_required")
        assert not (tmp_path / "poses").exists()
        made = run(BUILD, _example(BUILD, "selected_oh", tmp_path))
        [candidate] = made["candidates"]
        assert candidate["placement"]["binding_poscar_index"] == 3
        assert candidate["adsorbate_record"]["frame_index"] == 1
        assert candidate["adsorbate_record"]["frame_count"] == 2
        assert candidate["adsorbate_record"]["spin_multiplicity"]["value"] == 2
        path = Path(candidate["path"])
        atoms = read(path, format="vasp")
        np.testing.assert_allclose(atoms.positions[3:], [[3, 3, 5.8], [3, 3, 6.8]])
        assert candidate["partially_fixed_atom_indices"] == [0]
        assert candidate["fully_fixed_atom_indices"] == [2]
        dst = tmp_path / "CONTCAR"
        write(dst, atoms[[4, 3, 2, 1, 0]], format="vasp", direct=True)
        batch = "structure_adsorption_batch_preflight"
        request = _example(batch, "oh_endpoints", tmp_path)
        request["structure_paths"] = [str(dst)]
        request["reference"].update(path=str(path), target_indices=[4, 3, 2, 1, 0])
        [result] = run(batch, request)["results"]
        assert result["status"] == "ok", result
        assert result["mapped_adsorbate"]["source_to_target"] == [0, 1]
        assert result["mapped_adsorbate"]["donor_indices"] == [1]
        assert result["potcar_order"] == ["H", "O", "Cu"] and result["species_counts"] == [1, 2, 2]
        assert result["key_bond_lengths"][0]["distance_angstrom"] == pytest.approx(1.0)
        assert result["endpoint_identity"]["retain_original_label"] is True
        manifest = Path(made["manifest_path"])
        changed = json.loads(manifest.read_text())
        changed["candidates"][0]["potcar_order"].reverse()
        manifest.write_text(json.dumps(changed))
        [bad_order] = run(batch, request)["results"]
        assert bad_order["status"] == "invalid" and "candidate_species_blocks_mismatch" in str(
            bad_order["problems"]
        )
        changed["candidates"][0]["potcar_order"].reverse()
        changed["candidates"][0]["adsorbate_record"]["donor_idx0"] = [0]
        manifest.write_text(json.dumps(changed))
        [bad] = run(batch, request)["results"]
        assert bad["status"] == "invalid" and "candidate_adsorbate_record_mismatch" in str(
            bad["problems"]
        )


def test_unchanged_but_already_broken_reference_cannot_pass(tmp_path):
    source = tmp_path / "broken.sdf"
    source.write_text(_oh().replace("    1.0000 H", "    2.2000 H"))
    args = _inputs(tmp_path)
    args["adsorbate_path"] = str(source)
    args["placement"]["molecule_index"] = 1
    with _router(tmp_path) as run:
        made = run(BUILD, args)
        path = made["candidates"][0]["path"]
        raw = Path(path).read_bytes()
        name = "structure_adsorption_batch_preflight"
        request = _example(name, "oh_endpoints", tmp_path)
        request["structure_paths"] = [path]
        request["reference"]["path"] = path
        batch = run(name, request)
        [row] = batch["results"]
        assert row["key_bond_lengths"][0]["distance_angstrom"] == pytest.approx(2.2)
        assert row["status"] == "review" and not batch["geometry_ready_paths"]
        assert not row["endpoint_identity"]["retain_original_label"]
        assert row["declared_graph_check"]["missing_pairs"] == [[3, 4]]
        assert Path(path).read_bytes() == raw


def test_ring_coproduct_to_surface(tmp_path):
    from test_structure_direct_records import _sdf

    (tmp_path / "precursor.sdf").write_text(_sdf("[O-]CCBr"))
    ring = "structure_build_reaction_complex"
    prepare = "structure_conformer_search"
    build = _inputs(tmp_path)
    build.pop("placement")
    build.update(site_types=["top"], adsorbate_path=str(tmp_path / "rings.sdf"))
    with _router(tmp_path) as run:
        args = _example(ring, "close_ring", tmp_path)
        args["fragment_paths"] = [str(tmp_path / "precursor.sdf")]
        assembled = run(ring, args)
        run(BUILD, build, reject="select_one_adsorbate_component_before_placement")
        target = tmp_path / "product.sdf"
        prep = _example(prepare, "ring_component", tmp_path)
        run(prepare, dict(prep, component_index=2), reject="molecular_component_index_out_of_range")
        assert not target.exists()
        [candidate] = assembled["candidates"]
        assert candidate["component_indices"] == [[0, 1, 2], [3]]
        product = run(prepare, prep)
        assert product["canonical_smiles"] == "C1CO1"
        assert product["formal_charge"] == 0 and product["spin_multiplicity"] is None
        assert product["output_to_source"] == [0, 1, 2, None, None, None, None]
        made = run(BUILD, _example(BUILD, "ring_surface", tmp_path))
        [placed] = made["candidates"]
        assert placed["potcar_order"] == ["Cu", "O", "C", "H"]
        assert len(placed["adsorbate_indices"]) == 7
        audit = run(
            CHECK,
            dict(structure_path=placed["path"], candidate_manifest_path=made["manifest_path"]),
        )
        assert len(audit["key_bond_lengths"]) == 7
        assert audit["mapped_adsorbate"]["source_to_target"] == placed["adsorbate_indices"]
        parent = audit["mapped_adsorbate"]["declared_parent"]
        assert parent["component_index"] == 0 and parent["frame"] == 0
        assert parent["source_sha256"] == product["source_sha256"]
        assert [r["parent_index"] for r in parent["target_rows"]] == product["output_to_source"]
        assert [r["target_index"] for r in parent["target_rows"]] == placed["adsorbate_indices"]
        assert not audit["can_promote_to_success"]


def test_periodic_fragments_need_independent_frame_and_axis_maps(tmp_path):
    from hashlib import sha256

    slab = tmp_path / "POSCAR.slab"
    slab.write_text(
        "mixed\n1\n2 0 0\n0 4 0\n1 0 10\nCu O\n1 1\nSelective dynamics\nCartesian\n0 0 0 T F F\n1 0 0 F F F\n"
    )
    oh = tmp_path / "OH.extxyz"
    one = '2\nProperties=species:S:1:pos:R:3:atom_id:I:1 pbc="F F F"\nO 1 2 0 91\nH 1 2 1.0 67\n'
    oh.write_text(one + one.replace("1.0 67", "1.2 67"))
    target = tmp_path / "POSCAR.pair"
    name = "structure_build_reaction_complex"
    args = _example(name, "two_selected_fragments", tmp_path)
    args["fragment_paths"] = [str(oh)] * 2
    policy = args["periodic_search"]
    policy["slab_path"] = str(slab)
    with _router(tmp_path) as run:
        frames = policy.pop("frames")
        run(name, args, reject="frame")
        assert not target.exists()
        policy["frames"] = frames
        r = run(name, args)
        assert r["primary"]["accepted"] == 0 and r["expanded"]["accepted"] > 0
        assert r["reference_recalculation_required"]
        assert [m["frame_index"] for m in r["fragment_records"]] == [0, 1]
        assert r["slab_indices"] == [0, 2, 1, 3] and r["slab_source_indices"] == [0, 1, 0, 1]
        assert r["atom_mapping"]["potcar_order"] == ["Cu", "O", "H"]
        assert (
            r["move_mask_direct"]
            == [[True, False, False]] * 2 + [[False] * 3] * 2 + [[True] * 3] * 4
        )
        b = read(target, format="vasp")
        assert [b.get_distance(*ids) for ids in r["fragments"]] == pytest.approx([1, 1.2])
        assert b.get_chemical_symbols() == ["Cu"] * 2 + ["O"] * 4 + ["H"] * 2
        run(name, args, reject="local_output_exists")
        assert r["output_sha256"] == sha256(target.read_bytes()).hexdigest()
        # The same slab with one row translated by the tilted c vector.
        slab.write_text(slab.read_text().replace("1 0 0 F F F", "2 0 10 F F F"))
        shifted = tmp_path / "POSCAR.shifted"
        repeat = run(name, dict(args, output_path=str(shifted)))
        assert repeat["slab_c_image_shifts"] == [0, -1]
        np.testing.assert_allclose(read(shifted, format="vasp").positions, b.positions, atol=1e-9)
        slab.write_text(slab.read_text().replace("2 0 10 F F F", "1 0 1 F F F"))
        stepped = tmp_path / "POSCAR.stepped"
        pair = run(name, dict(args, output_path=str(stepped)))
        assert pair["site_source_indices"] == [1, 1]
        assert set(pair["site_output_indices"]) == {2, 3}
        placed = read(stepped, format="vasp")
        for site, anchor in zip(
            pair["site_output_indices"], pair["fragment_anchor_indices"], strict=True
        ):
            np.testing.assert_allclose(
                placed.positions[anchor] - placed.positions[site], [0, 0, 2], atol=1e-9
            )


def test_selected_extxyz_atom_ids_and_recovery(tmp_path):
    from ase import Atoms
    from ase.constraints import FixAtoms

    args = _inputs(tmp_path)
    source = tmp_path / "radical.extxyz"
    a = Atoms("OH", positions=[[2, 6, 9], [2, 6, 10]])
    a.set_array("atom_id", np.array([22, 77]))
    args.update(adsorbate_path=str(source), adsorbate_frame=0)
    with _router(tmp_path) as run:
        for reason, modifier in [
            ("invalid_or_duplicate_atom_id", lambda b: b.set_array("atom_id", np.array([2, 2]))),
            ("constrained adsorbate", lambda b: b.set_constraint(FixAtoms([0]))),
            ("periodic_adsorbate", lambda b: (b.set_cell([4] * 3), b.set_pbc(True))),
        ]:
            bad = a.copy()
            modifier(bad)
            write(source, bad)
            run(BUILD, args, reject=reason)
        write(source, a)
        built = run(BUILD, args)
        path = built["candidates"][0]["path"]
        check = dict(structure_path=path, candidate_manifest_path=built["manifest_path"])
        missing = run(CHECK, dict(check, potcar_path=str(tmp_path / "missing")))
        assert missing["status"] == "invalid" and "potcar_unreadable" in missing["problems"]
        assert missing["mapped_adsorbate"]["source_atom_ids"] == [22, 77]
        assert missing["mapped_adsorbate"]["source_to_target"] == [3, 4]
        cluster = tmp_path / "Cu.xyz"
        cluster.write_text("3\ncluster\nCu 1 1 1\nCu 1 3 1\nCu 3 3 1\n")
        finite = run(
            "structure_build_surface_adsorbate",
            dict(
                slab_path=str(cluster),
                adsorbate_path=str(source),
                site_types=["top", "ontop", "bridge"],
                output_dir=str(tmp_path / "finite"),
            ),
        )
        assert finite["request_to_candidate"] == [0, 0, 1]
        assert finite["candidates"][0]["adsorbate_indices"] == [3, 4]
        np.testing.assert_allclose(
            read(finite["candidates"][0]["path"]).positions[3:], [[1, 1, 2.8], [1, 1, 3.8]]
        )


def test_symmetry_keeps_batch_indices_and_skips_invalid_constraints(tmp_path):
    from ase.constraints import FixAtoms, FixScaled

    with _router(tmp_path) as run:
        built = run(BUILD, _inputs(tmp_path))
        src = built["candidates"][0]["path"]
        atoms = read(src, format="vasp")
        atoms.set_constraint([FixScaled(0, mask=[True, False, True]), FixAtoms([2])])
        dst = tmp_path / "CONTCAR"
        write(dst, atoms, format="vasp")
        name = "structure_adsorption_batch_preflight"
        args = _example(name, "oh_endpoints", tmp_path)
        args["reference"]["path"] = src
        args["structure_paths"] = [src, str(dst), str(tmp_path / "missing"), src]
        args["adsorption"]["symprec_A"] = 1.0e-4
        result = run(name, args)
        assert result["status"] == "invalid"
        assert [r["status"] for r in result["results"]] == ["ok", "invalid", "invalid", "ok"]
        report = result["equivalence"]
        assert report["groups"] == [[0, 3]] and report["status"] == "partial"
        assert [row["index"] for row in report["skipped"]] == [1, 2]
        assert report["duplicate_fraction"] == 0.5
        assert report["evaluated_count"] == 2 and report["symmetry_input_count"] == 1
        assert result["geometry_ready_paths"] == [src, src]
        args["structure_paths"] = [src]
        args["adsorption"]["slab_symprec_A"] = -1
        bad = run(name, args)
        assert bad["status"] == "invalid" and "positive_slab_symprec_A_required" in bad["problems"]


def test_equivalence_respects_mask_at_each_support_site(tmp_path):
    name = "structure_adsorption_batch_preflight"
    policy = _example(name, "oh_endpoints", tmp_path)["adsorption"]
    policy["symprec_A"] = 1.0e-4
    paths = [tmp_path / "POSCAR.first", tmp_path / "POSCAR.second"]
    args = dict(
        structure_paths=list(map(str, paths)),
        slab_indices=[0, 1],
        adsorbate_indices=[2, 3],
        adsorbate_bond_pairs=[[2, 3]],
        adsorption=policy,
    )
    with _router(tmp_path) as run:
        for mask, groups in [("F F F", [[0], [1]]), ("T T T", [[0, 1]])]:
            for p, x in zip(paths, [0, 3], strict=True):
                p.write_text(
                    "Cu2OH\n1\n6 0 0\n0 6 0\n0 0 20\nCu O H\n2 1 1\nSelective dynamics\nCartesian\n"
                    f"0 0 4 {mask}\n3 0 4 T T T\n{x} 0 5.8 T T T\n{x} 0 6.8 T T T\n"
                )
            result = run(name, dict(args, fixed_layer_indices=[0] if mask.startswith("F") else []))
            assert result["status"] == "ok"
            assert result["equivalence"]["groups"] == groups
            assert [row["symbols"] for row in result["results"]] == [["Cu", "O", "H"]] * 2


def test_rigid_duplicates_that_split_after_fitting_keep_input_order(tmp_path):
    _inputs(tmp_path)
    (tmp_path / "trajectory.sdf").write_text(_oh() + _oh(15.0))
    with _router(tmp_path) as run:
        made = run(BUILD, _example(BUILD, "selected_oh", tmp_path))
        name = "structure_adsorption_batch_preflight"
        args = _example(name, "oh_endpoints", tmp_path)
        args["structure_paths"] = [made["candidates"][0]["path"]]
        args["reference"]["path"] = args["structure_paths"][0]
        args["adsorption"]["symprec_A"] = 1.0e-4
        args["adsorbate_indices"] = [4, 3]
        a = [[3, 3, 6.8], [3, 3, 5.8]]
        b = [[6, 3, 6.8], [6, 3, 5.8]]
        args["fit_recheck"] = [
            dict(candidate_id="a", rigid_A=a, fitted_A=a),
            dict(candidate_id="b", rigid_A=a, fitted_A=b),
        ]
        result = run(name, args)
        report = result["fit_recheck"]
        assert report["adsorbate_indices"] == result["results"][0]["adsorbate_indices"] == [4, 3]
        assert report["rigid_groups"] == report["retain_split_groups"] == [["a", "b"]]
        assert report["fitted_groups"] == [["a"], ["b"]]
        assert report["post_fit_duplicates"] == 0
        args["fit_recheck"][1]["candidate_id"] = "a"
        invalid = run(name, args)
        assert invalid["status"] == "invalid"
        assert "fit_recheck_requires_unique_candidates" in invalid["problems"]
        assert invalid["results"][0]["status"] == "ok"


def test_late_site_failure_leaves_retryable_destination(tmp_path, monkeypatch):
    from _mcp_test_helpers import import_structure_server

    server = import_structure_server()
    from servers import structure_surface_builders as builders

    request = _inputs(tmp_path)
    request.pop("placement")
    request["site_types"] = ["top", "bridge"]
    original = builders.adsorption_site_anchor

    def fail_bridge(slab, site, **kwargs):
        if site == "bridge":
            raise ValueError("bridge unavailable")
        return original(slab, site, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builders, "adsorption_site_anchor", fail_bridge)
        with pytest.raises(ValueError, match="bridge unavailable"):
            server.structure_build_adsorption_sites(request)
    output = tmp_path / "poses"
    assert not list(output.iterdir())
    made = server.structure_build_adsorption_sites(request)
    assert len(made["candidates"]) == 2
    for row in made["candidates"]:
        assert row["path"] == row["builder_receipt"]["output_path"]
        assert Path(row["path"]).is_file()


def test_extxyz_header_and_potential_blocks(tmp_path):
    request = _inputs(tmp_path)
    request.pop("placement")
    slab = Path(request["slab_path"])
    original = slab.read_text()
    slab.write_text(original.replace("Cu O\n2 1", "Cu Cu O\n1 1 1"))
    ads = tmp_path / "CO.xyz"
    request.update(adsorbate_path=str(ads), site_types=["top"])
    frame = '2\nProperties=species:S:1:pos:R:3 pbc="F F F"\nC 18 21 -45\nO 18 21 -43.86\n'
    ads.write_text(frame)
    with _router(tmp_path) as run:
        run(BUILD, request, reject="adsorption_requires_explicit_potential_block_mapping")
        slab.write_text(original)
        ads.write_text(frame + frame)
        run(BUILD, request, reject="frame")
        made = run(BUILD, dict(request, adsorbate_frame=1))
        [row] = made["candidates"]
        assert row["adsorbate_record"]["input_format"] == "extxyz"
        assert row["potcar_order"] == ["Cu", "O", "C"] and row["species_counts"] == [2, 2, 1]
        assert row["requires_potential_and_incar_review"]
        atoms = read(row["path"], format="vasp")
        assert row["adsorbate_indices"] == [3, 4]  # POSCAR order O, C
        audit = run(
            CHECK, dict(structure_path=row["path"], candidate_manifest_path=made["manifest_path"])
        )
        target = audit["mapped_adsorbate"]["source_to_target"]
        assert target == [4, 3]  # molecular order C, O
        np.testing.assert_allclose(atoms.positions[target], [[3, 3, 5.8], [3, 3, 6.94]])


def test_direct_axis_and_atom_id_round_trip_after_grouping(tmp_path):
    from ase import Atoms
    from ase.constraints import FixCartesian

    atoms = Atoms(
        "COC",
        positions=[[0, 0, 3], [1, 2, 4], [0, 3, 2]],
        cell=[[0, 5, 0], [-5, 0, 0], [0, 0, 20]],
        pbc=True,
    )
    atoms.set_array("atom_id", np.array([7, 12, 3]))
    atoms.set_constraint(FixCartesian(1, mask=[True, False, True]))
    src = tmp_path / "input.extxyz"
    write(src, [atoms, atoms], format="extxyz")
    pos = tmp_path / "POSCAR"
    with _router(tmp_path) as run:
        name = "structure_convert_with_ase"
        req = dict(
            input_path=str(src),
            input_format="extxyz",
            frame=1,
            output_format="vasp",
            output_path=str(pos),
        )
        result = run(name, req)
        assert result["status"] == "completed"
        mapping = result["atom_mapping"]
        assert mapping["output_atom_ids"] == [7, 3, 12]
        reread = run("structure_check_connectivity", dict(structure_path=str(pos)))
        rows = reread["identity_record"]["source_atom_mapping"]
        assert rows[2]["element"] == "O" and rows[2]["move_mask_direct"] == [True, False, False]
        back = tmp_path / "back.extxyz"
        reverse = run(
            name,
            dict(
                input_path=str(pos),
                input_format="vasp",
                output_format="extxyz",
                output_path=str(back),
            ),
        )
        assert reverse["status"] == "completed"
        ungrouped = read(back)[mapping["source_to_output"]]
        np.testing.assert_allclose(ungrouped.positions, atoms.positions)
        np.testing.assert_allclose(ungrouped.get_masses(), atoms.get_masses())
        before = ungrouped.positions.copy()
        ungrouped.set_positions(before + 1)
        np.testing.assert_allclose(ungrouped.positions - before, [[1, 1, 1], [0, 1, 0], [1, 1, 1]])


def test_native_trajectory_default_and_explicit_grouping(tmp_path):
    from hashlib import sha256

    from ase import Atoms
    from ase.constraints import FixScaled

    source = tmp_path / "relax.traj"
    atoms = Atoms(
        "COC",
        positions=[[1, 1, 2], [2, 2, 3], [3, 3, 4]],
        cell=[[4, 1, 0], [0, 5, 0], [1, 0, 18]],
        pbc=True,
    )
    atoms.set_constraint(FixScaled(1, mask=[False, True, True]))
    after = atoms.copy()
    after.positions[2, 2] += 0.5
    write(source, [atoms, after])
    name = "structure_convert_with_ase"
    with _router(tmp_path) as run:
        args = _example(name, "grouped_trajectory", tmp_path)
        default = dict(args, output_path=str(tmp_path / "POSCAR"))
        default.pop("group_by_element")
        default.pop("frame")
        missing = run(name, default)
        assert "multiple_structure_frames_require_explicit_frame_selection" in missing["blockers"]
        assert not Path(default["output_path"]).exists()
        kept = run(name, dict(default, frame=0))
        assert kept["atom_mapping"]["potcar_order"] == ["C", "O", "C"]
        assert kept["atom_mapping"]["source_to_output"] == [0, 1, 2]
        result = run(name, args)
        assert result["frame_count"] == 2 and result["frame_index"] == 1
        assert result["source_sha256"] == sha256(source.read_bytes()).hexdigest()
        assert result["constraint_round_trip"] == "verified"
        assert result["atom_mapping"]["source_to_output"] == [0, 2, 1]
        assert result["atom_mapping"]["potcar_order"] == ["C", "O"]
        output = read(args["output_path"], format="vasp")
        assert output.calc is None
        assert output.constraints[0].get_indices().tolist() == [2]
        assert output.constraints[0].mask.tolist() == [False, True, True]
        np.testing.assert_allclose(output.positions[[0, 2, 1]], after.positions)
        blocked = run(
            name,
            dict(
                args,
                input_path=default["output_path"],
                input_format="vasp",
                output_path=str(tmp_path / "forbidden"),
            ),
        )
        assert "element_grouping_requires_xyz_or_traj_to_vasp" in blocked["blockers"]
        assert not (tmp_path / "forbidden").exists()


def test_publish_collision_rolls_back_only_owned_links(tmp_path):
    from _mcp_test_helpers import import_structure_server

    import_structure_server()
    from servers.structure_surface_builders import candidate_stage

    manifest = tmp_path / "manifest"
    first = tmp_path / "first"
    last = tmp_path / "last"
    with pytest.raises(FileExistsError), candidate_stage([first, last], manifest) as stage:
        for dst in [first, last, manifest]:
            (stage / dst.name).write_text("new")
        manifest.write_text("racing process")
    assert manifest.read_text() == "racing process"
    assert not first.exists() and not last.exists()


def test_metal_dative_direction_through_bound_carrier(tmp_path):
    build = _inputs(tmp_path)
    ligand = tmp_path / "ligand.sdf"
    bound = tmp_path / "loaded.extxyz"
    build["adsorbate_path"] = str(bound)
    with _router(tmp_path) as run:
        c = run(
            "structure_conformer_search",
            dict(smiles="NCCO", output_path=str(ligand), num_conformers=2),
        )
        assert c["formal_charge"] == 0
        name = "structure_build_reaction_complex"
        req = _example(name, "donor_metal", tmp_path)
        req["fragment_paths"] = [str(ligand)]
        req["assembly"]["coordination"]["donor_idx0"] = [0, 3]
        [complex_row] = run(name, req)["candidates"]
        assert complex_row["formal_charge"] == 2 and complex_row["output_to_source"][-1] is None
        coordinates = run(
            "structure_convert_with_ase",
            dict(input_path=req["output_path"], output_path=str(bound), output_format="extxyz"),
        )
        assert coordinates["bond_count"] == coordinates["atom_count"] == 12
        build.pop("placement")
        made = run(BUILD, dict(build, site_types=["top"]))
        [row] = made["candidates"]
        assert row["adsorbate_record"]["spin_multiplicity"]["value"] is None
        audit = run(
            CHECK, dict(structure_path=row["path"], candidate_manifest_path=made["manifest_path"])
        )
        graph = audit["mapped_adsorbate"]
        assert graph["donor_indices"] == [4, 3]
        assert [b["indices"] for b in graph["declared_bonds"] if b["bond_type"] == "DATIVE"] == [
            [4, 14],
            [3, 14],
        ]
        assert not audit["can_promote_to_success"]


def test_optimizing_second_component_remaps_donors_but_not_salt_state(tmp_path):
    salt = tmp_path / "salt.sdf"
    src = tmp_path / "declared.sdf"
    target = tmp_path / "anion.sdf"
    with _router(tmp_path) as run:
        prep = run(
            "structure_conformer_search",
            dict(smiles="[Na+].[O-]CCN", output_path=str(salt), num_conformers=2),
        )
        assert prep["formal_charge"] == 0
        mol = Chem.SDMolSupplier(str(salt), removeHs=False)[0]
        mol.SetProp("donor_idx0", "1,4")
        mol.SetProp("multiplicity", "1")
        with Chem.SDWriter(str(src)) as writer:
            writer.write(mol)
        saved = src.read_bytes()
        out = run(
            "structure_mmff_optimize",
            dict(input_path=str(src), output_path=str(target), component_index=1),
        )
        assert out["canonical_smiles"] == "NCC[O-]"
        assert out["formal_charge"] == -1 and out["spin_multiplicity"] is None
        assert out["output_to_source"] == list(range(1, 11))
        reread = run("structure_check_connectivity", dict(structure_path=str(target)))
        assert reread["identity_record"]["donor_idx0"] == [0, 3]
        assert src.read_bytes() == saved
