"""Local coordinates are independent of global slab axes and chemical labels."""

import json
from pathlib import Path

import numpy as np
import pytest
from _mcp_test_helpers import import_structure_server
from chem_compute_core.project_scientific import ScientificEditError, structure_dto
from chem_compute_core.project_structure_candidates import (
    geometry_from_source,
    preview_structure_candidate,
)


def example():
    def dto(symbols, xyz, periodic):
        return structure_dto(
            engine="structure",
            path="example.extxyz",
            content=str(xyz).encode(),
            format="extxyz",
            symbols=symbols,
            positions=xyz,
            cell=(np.diag([10.0, 12.0, 15.0]) if periodic else np.zeros((3, 3))).tolist(),
            pbc=[periodic, False, False],
        )

    parent = dto(
        ["C", "C", "C", "N"],
        [[9.5, 6.0, 4.0], [0.5, 6.0, 4.0], [9.5, 6.0, 5.0], [9.5, 5.0, 4.0]],
        True,
    )
    ids = parent["site_ids"]
    parent["constraints"] = [{"site_id": ids[-1], "basis": "fractional", "mask": [True] * 3}]
    ads = dto(["C", "N", "N"], [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], False)
    return parent, dict(
        height_reference="local_site",
        height=2.0,
        molecule_index=0,
        binding_site_ids=ids[:2],
        frame_site_ids=ids[:3],
        outward_hint=[0, 1, 0],
        molecule_axis=[0, 0, 1],
        molecule_tangent=[1, 0, 0],
        direction="surface_normal",
        adsorbate_geometry=geometry_from_source(ads),
    )


def test_rigid_tube_sidewall_and_duplicate_pose():
    parent, opts = example()

    def pose(angle):
        return preview_structure_candidate(
            parent, None, "adsorbate", dict(opts, azimuth_degrees=angle)
        )

    a = pose(0)
    b = pose(90)
    np.testing.assert_allclose(a["geometry"]["positions"][4:], [[10, 8, 4], [11, 9, 4], [9, 9, 4]])
    np.testing.assert_allclose(b["geometry"]["positions"][4:], [[10, 8, 4], [10, 9, 3], [10, 9, 5]])
    assert b["geometry"]["constraints"] == parent["constraints"]
    assert b["geometry"]["site_ids"][:4] == parent["site_ids"]
    assert set(b["geometry"]["site_ids"][4:]).isdisjoint(parent["site_ids"])
    pair = a["lineage"]["interface_pair"]
    assert pair["binding_site_id"] == a["geometry"]["site_ids"][4]
    assert pair["pose_sha256"] == pose(180)["lineage"]["interface_pair"]["pose_sha256"]
    assert pair["pose_sha256"] != b["lineage"]["interface_pair"]["pose_sha256"]
    assert pair["bare_geometry_sha256"] == b["lineage"]["interface_pair"]["bare_geometry_sha256"]


def test_image_clash_keeps_shift_and_excludes_intramolecular_contacts():
    parent, opts = example()
    opts["adsorbate_geometry"]["positions"][1] = [9.9, 0.0, 0.0]
    opts["adsorbate_geometry"]["positions"][2] = [0.3, 0.0, 0.0]
    a = preview_structure_candidate(parent, None, "adsorbate", opts)
    images = a["contact_report"]["periodic_image"]
    assert images["too_close_count"] == 2
    assert images["nearest_pair"]["distance"] == pytest.approx(0.1)
    assert images["nearest_pair"]["periodic_shift"] == [-1, 0, 0]
    assert "adsorbate_periodic_image_contacts_below_display_screening_threshold" in a["warnings"]


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"outward_hint": [1, 0, 0]}, "outward_hint"),
        ({"molecule_tangent": [0, 0, 2]}, "tangent"),
        ({"height_reference": "site_centroid"}, "require_local"),
        ({"position_xy": [0, 0]}, "local_site"),
    ],
)
def test_ambiguous_input_rejected(changes, reason):
    parent, opts = example()
    with pytest.raises(ScientificEditError, match=reason):
        preview_structure_candidate(parent, None, "adsorbate", opts | changes)


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("binding_poscar_index", 2),
        ("source_site_indices", [1]),
        ("site_centroid_angstrom", [6, 3, 4]),
        ("binding_position_angstrom", [6, 3, 5.8]),
        ("height_angstrom", 4.0),
        ("source_site_indices", [False]),
        ("site_type", "bridge"),
        ("height_reference", "xyz_origin_above_max_z"),
    ],
)
def test_wrong_directed_site_metadata_cannot_relabel_same_element(tmp_path, field, wrong):
    from test_structure_endpoint_mapping import _inputs

    server = import_structure_server()
    model = server.structure_build_adsorption_sites(_inputs(tmp_path))
    manifest = Path(model["manifest_path"])
    data = json.loads(manifest.read_text())
    args = dict(
        structure_path=model["candidates"][0]["path"], candidate_manifest_path=str(manifest)
    )
    candidate = data["candidates"][0]
    if field == "site_type":
        candidate[field] = wrong
    else:
        candidate["placement"][field] = wrong
    manifest.write_text(json.dumps(data))
    rejected = server.structure_adsorption_preflight(args)
    assert rejected["status"] == "invalid"
    assert "candidate_placement" in str(rejected["problems"])
    manifest.write_text(json.dumps(model))
    good = server.structure_adsorption_preflight(args)
    assert good["directed_site"]["binding_index"] == 3
    assert good["directed_site"]["substrate_indices"] == [0]
    assert (
        good["directed_site"]["bare_sha256"] == model["candidates"][0]["lineage"]["parent_refs"][0]
    )


def test_directed_identity_skill_mcp(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, skill_example
    from jsonschema import validate
    from test_structure_directed_adsorption import directed_inputs, structure_stdio

    request = directed_inputs(tmp_path)
    tool = "structure_adsorption_preflight"
    params = skill_example(
        "chem-scientific-modeling", tool, case="directed_identity", reference="interface-poses.md"
    )
    params = {key: str(tmp_path / path) for key, path in params.items()}
    with structure_stdio(tmp_path, request["tool"], tool) as (server, schemas):
        built = call_mcp_tool(server, "chem_compute_call_tool", request, 4)["result"]
        assert built["candidates"][0]["path"] == params["structure_path"]
        validate(params, schemas[tool])
        check = dict(server="structure", tool=tool, arguments=params)
        result = call_mcp_tool(server, "chem_compute_call_tool", check, 5)["result"]
        assert result["directed_site"]["binding_index"] == 5
        assert result["directed_site"]["substrate_indices"] == [1, 2]
        assert not built["can_promote_to_success"]
        assert result["status"] == "review"
        assert "adsorbate_bond_pairs_not_provided" in result["review_reasons"]
        manifest = Path(params["candidate_manifest_path"])
        data = json.loads(manifest.read_bytes())
        data["candidates"][0]["placement"]["source_site_indices"] = [0, 2]
        manifest.write_text(json.dumps(data))
        invalid = call_mcp_tool(server, "chem_compute_call_tool", check, 6)["result"]
        assert invalid["status"] == "invalid"
        assert "candidate_placement_mapping_mismatch" in str(invalid["problems"])


@pytest.mark.parametrize("col,reason", [(4.5, "ambiguous"), (9.5, "collinear")])
def test_facet_rejects_half_cell_and_coincident_neighbor(col, reason):
    parent, opts = example()
    parent["positions"][1][0] = col
    with pytest.raises(ScientificEditError, match=reason):
        preview_structure_candidate(parent, None, "adsorbate", opts)


def test_very_skew_and_partial_cell_use_shortest_periodic_vector():
    from chem_compute_core.project_structure_surface import local_displacements

    cell = [[3, 0, 0], [300, 4, 0], [500, 100, 15]]
    raw = np.array([[299.75, 4.1, 3.0]])
    expected = [[-0.25, 0.1, 3.0]]
    np.testing.assert_allclose(local_displacements(raw, cell, [True, True, False]), expected)
    np.testing.assert_allclose(local_displacements(raw, cell, [True, True, True]), expected)
    np.testing.assert_allclose(
        local_displacements(raw, cell, [True, False, False]), [[-0.25, 4.1, 3.0]]
    )


def test_height_must_not_wrap_to_opposite_side():
    parent, opts = example()
    parent["pbc"] = [True, True, False]
    with pytest.raises(ScientificEditError, match="height_crosses"):
        preview_structure_candidate(parent, None, "adsorbate", dict(opts, height=7.0))


def test_local_site_atom_needs_no_artificial_molecular_axes():
    parent, opts = example()
    opts["adsorbate_geometry"] = geometry_from_source(
        structure_dto(
            engine="structure",
            path="atom.xyz",
            format="xyz",
            content=b"atom",
            symbols=["N"],
            positions=[[5.0, 4.0, 3.0]],
            cell=[[0.0, 0.0, 0.0]] * 3,
            pbc=[False] * 3,
        )
    )
    for field in ("molecule_tangent", "molecule_axis", "direction"):
        del opts[field]
    atom = preview_structure_candidate(parent, None, "adsorbate", opts)
    assert atom["geometry"]["positions"][-1] == pytest.approx([10, 8, 4])
    assert atom["lineage"]["parameters"]["orientation"]["mode"] == "preserve_supplied_geometry"
    with pytest.raises(ScientificEditError, match="molecule_axis"):
        preview_structure_candidate(parent, None, "adsorbate", opts | dict(azimuth_degrees=90))


def test_distinct_local_sources_cannot_create_ambiguous_trajectory_ids():
    parent, opts = example()
    parent["metadata"]["site_properties"] = {"atom_id": [0, 1, 2, 3]}
    opts["adsorbate_geometry"]["site_properties"] = {"atom_id": [0, 1, 2]}
    with pytest.raises(ScientificEditError, match="atom_id"):
        preview_structure_candidate(parent, None, "adsorbate", opts)
    opts["adsorbate_geometry"]["site_properties"] = {"atom_id": [4, 5, 6]}
    restored = preview_structure_candidate(parent, None, "adsorbate", opts)
    assert restored["geometry"]["site_properties"]["atom_id"] == list(range(7))


def test_mapped_endpoint_resolves_site_slip_with_common_drift_and_reordering(tmp_path):
    from ase.io import read, write
    from test_modeling_offline_handoffs import _example
    from test_structure_endpoint_mapping import _inputs

    server = import_structure_server()
    model = server.structure_build_adsorption_sites(_inputs(tmp_path, free=True))
    path = model["candidates"][0]["path"]
    target = read(path, format="vasp")[[0, 1, 3, 2, 4]]
    target.positions += [11.9, 0.0, 0.1]
    target.positions[[2, 4]] += [3.0, 0.0, 0.2]
    target.wrap()
    current = tmp_path / "CONTCAR"
    write(current, target, format="vasp")
    check = server.structure_adsorption_preflight(
        dict(
            structure_path=str(current),
            candidate_manifest_path=model["manifest_path"],
            reference={"path": path, "target_indices": [0, 1, 3, 2, 4]},
            adsorption=_example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)[
                "adsorption"
            ],
        )
    )
    assert check["status"] == "review" and not check["problems"]
    assert check["endpoint_identity"]["retain_original_label"] is False
    site = check["directed_site"]
    assert site["binding_index"] == 2
    assert site["substrate_indices"] == [0]
    motion = site["motion"]
    assert motion["tangential_slip_angstrom"] == pytest.approx(3.0)
    assert motion["height_change_angstrom"] == pytest.approx(0.2)
    assert motion["anchor_displacement_angstrom"] == pytest.approx([-0.1, 0, 0.1])
    assert motion["scope"] == "endpoint_displacement_only"


@pytest.mark.parametrize(
    ("cell_changed", "reason"),
    [(True, "cell_changed"), (False, "local_site_periodic_image_ambiguous")],
)
def test_ambiguous_endpoint_must_not_report_zero_motion(tmp_path, cell_changed, reason):
    from ase.io import read, write
    from test_modeling_offline_handoffs import _example
    from test_structure_endpoint_mapping import _inputs

    server = import_structure_server()
    model = server.structure_build_adsorption_sites(_inputs(tmp_path, free=True))
    path = model["candidates"][0]["path"]
    target = read(path, format="vasp")
    if cell_changed:
        target.cell[0, 0] += 0.1
    else:
        target.positions[3:] += 0.5 * target.cell[0]
    current = tmp_path / "CONTCAR"
    write(current, target, format="vasp")
    checked = server.structure_adsorption_preflight(
        {
            "structure_path": str(current),
            "candidate_manifest_path": model["manifest_path"],
            "reference": {"path": path, "target_indices": list(range(5))},
            "adsorption": _example(
                "structure_adsorption_batch_preflight", "oh_endpoints", tmp_path
            )["adsorption"],
        }
    )
    assert checked["directed_site"]["motion"] == {"status": "unavailable", "reason": reason}


def test_second_placement_retains_first_adsorbate_and_localizes_cross_coverage_overlap():
    parent, opts = example()
    first = preview_structure_candidate(parent, None, "adsorbate", opts)
    covered = preview_structure_candidate(parent, first["geometry"], "adsorbate", opts)
    pair = covered["lineage"]["interface_pair"]
    assert pair["bare_geometry_sha256"] == first["lineage"]["candidate_sha256"]
    assert pair["binding_index"] == 7
    assert covered["geometry"]["site_ids"][:7] == first["geometry"]["site_ids"]
    assert len(set(covered["geometry"]["site_ids"])) == 10
    clashes = covered["contact_report"]["too_close_contacts"]
    assert len(clashes) == 3
    assert {r["source_site_id"] for r in clashes} == set(first["geometry"]["site_ids"][4:])
    assert not covered["contact_report"]["scientific_qualification_passed"]


def test_normal_and_azimuth_are_covariant_under_rigid_rotation():
    from scipy.spatial.transform import Rotation

    parent, opts = example()
    opts["azimuth_degrees"] = -73.0
    original = preview_structure_candidate(parent, None, "adsorbate", opts)
    rotation = Rotation.from_rotvec([0.83, -1.4, 0.72])
    for field in ("positions", "cell"):
        parent[field] = rotation.apply(parent[field]).tolist()
    opts["outward_hint"] = rotation.apply(opts["outward_hint"]).tolist()
    rotated = preview_structure_candidate(parent, None, "adsorbate", opts)
    np.testing.assert_allclose(
        rotated["geometry"]["positions"],
        rotation.apply(original["geometry"]["positions"]),
        rtol=0,
        atol=1e-11,
    )


@pytest.mark.parametrize("dy", [0, -4])
def test_step_local_frame_from_skill_and_source_order_after_oxygen_exchange(tmp_path, dy):
    from _mcp_test_helpers import skill_example
    from ase.io import read, write
    from test_modeling_offline_handoffs import _router

    args = skill_example(
        "chem-scientific-modeling",
        "structure_build_adsorption_sites",
        case="local_facet",
        reference="interface-poses.md",
    )["arguments"]
    for key in ("slab_path", "adsorbate_path", "output_dir"):
        args[key] = str(tmp_path / Path(args[key]).name)
    Path(args["slab_path"]).write_text(
        "synthetic step\n1\n12 0 0\n0 16 0\n0 0 24\nMg O\n3 1\nCartesian\n"
        "3 5 6\n5.8 5 6\n3 2.6 4.2\n3 5 4\n"
    )
    Path(args["adsorbate_path"]).write_text("2\nOH\nO 0 0 0\nH 0 0 1.06\n")
    with _router(tmp_path) as run:
        built = run("structure_build_adsorption_sites", args)
        path = built["candidates"][0]["path"]
        guest = read(path, format="vasp")
        assert guest.positions[4] == pytest.approx([4.4, 3.8, 7.6])
        perm = [0, 1, 2, 4, 3, 5]
        guest.positions += [12.1, dy, 0.2]
        guest.positions[4:] += [0.4, -0.18, 0.24]
        guest.wrap()
        final = tmp_path / "CONTCAR"
        write(final, guest[perm], format="vasp")
        result = run(
            "structure_adsorption_preflight",
            dict(
                structure_path=str(final),
                candidate_manifest_path=built["manifest_path"],
                reference=dict(path=path, target_indices=perm),
                adsorption=dict(
                    ranges={pair: [0.4, 1.45] for pair in ("H-O", "H-Mg", "Mg-O", "Mg-Mg", "O-O")}
                ),
            ),
        )
    site = result["directed_site"]
    assert site["binding_index"] == 3 and site["frame_indices"] == [0, 1, 2]
    assert result["adsorption"]["normal"] == pytest.approx([0, -0.6, 0.8])
    assert site["local_heights"]["binding_height_angstrom"] == pytest.approx(2.3)
    assert site["motion"]["tangential_slip_angstrom"] == pytest.approx(0.4)
    assert site["motion"]["height_change_angstrom"] == pytest.approx(0.3)
    # With dy=-4 the guest wraps across b but the Mg site does not.
    assert result["reference_comparison"]["height_change_A"] == pytest.approx(0.3)
    assert result["adsorption"]["com_height_A"] == pytest.approx(
        site["local_heights"]["center_of_mass_height_angstrom"]
    )
    assert result["adsorption"]["anchor_heights_A"]["3"] == pytest.approx(2.3)


def test_sidewall_clearance_uses_local_height_and_still_detects_periodic_contacts(tmp_path):
    server = import_structure_server()
    slab = tmp_path / "POSCAR"
    slab.write_text(
        "arc\n1\n12 0 0\n0 16 0\n0 0 24\nC\n5\nCartesian\n"
        "11.3 9.85 6.23463313527\n0.7 9.85 6.23463313527\n11.3 9.85 7.76\n"
        "11.3 8.76 8.85\n0 0.2 6.23463313527\n"
    )
    guest = tmp_path / "CH.xyz"
    guest.write_text("2\nCH\nC 0 0 0\nH 0 0 1.06\n")

    def review(name, height=2):
        placement = dict(
            site_indices=[0, 1],
            molecule_index=0,
            molecule_axis=[0, 0, 1],
            direction="surface_normal",
        )
        if name != "plane":
            placement["local_frame"] = dict(frame_indices=[0, 1, 2], outward_hint=[0, 1, 0])
        built = server.structure_build_adsorption_sites(
            dict(
                slab_path=str(slab),
                adsorbate_path=str(guest),
                output_dir=str(tmp_path / name),
                height=height,
                placement=placement,
            )
        )
        return server.structure_adsorption_preflight(
            dict(
                structure_path=built["candidates"][0]["path"],
                candidate_manifest_path=built["manifest_path"],
            )
        )

    assert "directed_site" in review(
        "plane"
    )  # POSCAR rounds the lowest layer below the original cut.
    side = review("side")
    assert not side["problems"] and side["height_summary"]["min_height_above_slab"] < 0
    assert side["directed_site"]["local_heights"]["min_height_angstrom"] == pytest.approx(2)
    collision = review("clash", 6)
    assert collision["nearest_adsorbate_slab_distance"] == pytest.approx(0.35)
    assert "adsorbate_slab_distance_too_short" in collision["problems"]


def test_azimuth_scan_retains_each_water_seed_and_replays_one_parent(tmp_path):
    from _mcp_test_helpers import skill_example
    from ase.io import read
    from test_modeling_offline_handoffs import _router

    slab = tmp_path / "POSCAR.bare"
    slab.write_text(
        "synthetic step\n1\n12 0 0\n0 16 0\n0 0 24\nMg O\n4 4\nCartesian\n"
        "3 5 6\n5.8 5 6\n3 2.6 4.2\n5.8 2.6 4.2\n4.4 3.6 6\n3 5 4\n5.8 5 4\n3 2.6 2.2\n"
    )
    (tmp_path / "H2O.xyz").write_text("3\nwater\nO 0 0 0\nH .757 0 .586\nH -.757 0 .586\n")
    bare = read(slab, format="vasp")

    def args(tool, case):
        example = skill_example("chem-scientific-modeling", tool, case=case, reference="interface-poses.md")
        return json.loads(json.dumps(example["arguments"]).replace("/project/", str(tmp_path) + "/"))

    batch = "structure_adsorption_batch_preflight"
    builder = "structure_build_adsorption_sites"
    with _router(tmp_path) as run:
        result = run(builder, args(builder, "facet_azimuths"))
        group = args(batch, "facet_equivalence")
        assert [c["path"] for c in result["candidates"]] == group["structure_paths"]
        report = run(batch, group)
        assert report["status"] == "ok" and report["geometry_ready_paths"] == group["structure_paths"]
        assert report["equivalence"]["groups"] == [[0, 2, 4], [1, 3]]
        assert report["equivalence"]["duplicate_fraction"] == pytest.approx(0.6)
        for i, row in enumerate(report["results"]):
            assert row["directed_site"]["reference_azimuth_degrees"] == 90 * i
            assert row["adsorption"]["coverage_per_A2"] == pytest.approx(1 / 192)
            assert row["adsorption"]["image_min_A"] == pytest.approx(12 if i % 2 else 10.486)
            candidate = read(row["structure_path"], format="vasp")
            np.testing.assert_allclose(candidate.cell, bare.cell)
            np.testing.assert_allclose(candidate.positions[:8], bare.positions)
        group["adsorption"]["preserve_adsorbate_order"] = True
        ordered = run(batch, group)
        assert ordered["equivalence"]["groups"] == [[0, 4], [1], [2], [3]]


def test_step_coadsorbates_cross_fragment_edges_require_review_even_in_same_cell(tmp_path):
    from _mcp_test_helpers import skill_example
    from test_modeling_offline_handoffs import _router

    def args(tool, case, folder):
        example = skill_example("chem-scientific-modeling", tool, case=case, reference="interface-poses.md")
        return json.loads(json.dumps(example["arguments"]).replace("/project/", str(folder) + "/"))

    builder = "structure_build_adsorption_sites"
    batch = "structure_adsorption_batch_preflight"
    with _router(tmp_path) as run:
        for dx in (4.6, 1.4, 10.6):
            folder = tmp_path / str(dx)
            folder.mkdir()
            build = args(builder, "local_facet", folder)
            Path(build["slab_path"]).write_text(
                "step\n1\n12 0 0\n0 16 0\n0 0 24\nMg O\n4 1\nCartesian\n"
                "3 5 6\n5.8 5 6\n3 2.6 4.2\n9 5 6\n3 5 4\n"
            )
            Path(build["adsorbate_path"]).write_text(
                f"4\n2 OH\nO 0 0 0\nH 0 0 1.06\nO {dx} 0 0\nH {dx} 0 1.06\n"
            )
            candidate = run(builder, build)["candidates"][0]
            check = args(batch, "facet_fragments", folder)
            result = run(batch, check)
            row = result["results"][0]
            detail = row["adsorption"]
            assert row["directed_site"]["bare_sha256"] == candidate["lineage"]["parent_refs"][0]
            assert detail["normal"] == pytest.approx([0, -.6, .8])
            assert detail["fragment_contacts"][0]["anchors"] == [5]
            assert detail["fragment_contacts"][0]["coordination"] == 2
            assert detail["fragment_clearance"]["self_image_A"] == [12, 12]
            if dx == 4.6:
                assert result["geometry_ready_paths"] == [candidate["path"]]
                assert not detail["interfragment_bond_candidates"]
                continue
            assert result["review_paths"] == [candidate["path"]] and not result["geometry_ready_paths"]
            assert "adsorption_interfragment_bond_candidates" in row["review_reasons"]
            assert detail["interfragment_bond_candidates"] == [[5, 6]]
            assert detail["fragment_clearance"]["between_min_A"] == pytest.approx(1.4)
            [check["structure_path"]] = check.pop("structure_paths")
            check["reference"] = dict(path=candidate["path"], target_indices=list(range(9)))
            same = run("structure_adsorption_preflight", check)
            assert same["endpoint_identity"]["retain_original_label"] is None
