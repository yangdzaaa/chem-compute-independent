"""Periodic site placement, source identity and frozen component regressions."""

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    import_structure_server,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from ase import Atoms
from ase.constraints import FixCartesian, FixScaled
from ase.io import read
from chem_compute_core.project_cif_io import CIF_ORDER_BLOCKER
from chem_compute_core.project_constraints import constraints_from_ase
from chem_compute_core.project_scientific import ScientificEditError, structure_dto
from chem_compute_core.project_structure_candidates import (
    geometry_from_source,
    preview_structure_candidate,
    serialize_structure_candidate,
)
from chem_compute_core.project_structure_io import read_xyz_structure, write_xyz_structure
from jsonschema import ValidationError, validate


@contextmanager
def structure_stdio(tmp_path, *tools, vasp_tool=None):
    server = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_PYTHON_MAIN": sys.executable,
        },
    )
    try:
        initialize_mcp(server)
        assert (
            "structure"
            in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        )
        selections = {"structure": list(tools)}
        if vasp_tool:
            selections["vasp"] = [vasp_tool]
        catalog = call_mcp_tool(
            server,
            "chem_compute_list_tools",
            {"selections": selections, "detail": "input"},
            3,
        )
        yield server, {item["name"]: item["inputSchema"] for item in catalog["tools"]}
    finally:
        server.stdin.close()
        server.wait(timeout=15)


def slab_source():
    return structure_dto(
        engine="structure",
        format="extxyz",
        content=b"two Cu sites",
        path="Cu.extxyz",
        symbols=["Cu", "Cu"],
        positions=[[0, 0, 0], [2, 1, 1]],
        pbc=[True] * 3,
        cell=[[6, 0, 0], [3, 5, 0], [0, 0, 20]],
    )


@pytest.mark.parametrize("kind", [FixCartesian, FixScaled])
def test_overlapping_groups_merge_only_for_shared_sites(kind):
    atoms = Atoms("Cu2", cell=[4, 4, 10])
    atoms.set_constraint(
        [kind(0, mask=[True, False, False]), kind([0, 1], mask=[False, True, False])]
    )
    assert [row["mask"] for row in constraints_from_ase(atoms, ["a", "b"])] == [
        [True, True, False],
        [False, True, False],
    ]


@pytest.mark.parametrize(("target", "basis"), [("vasp", "cartesian"), ("extxyz", "fractional")])
def test_skew_surface_preserves_normal_freeze_and_unrelated_fixed_sites(target, basis):
    source = slab_source()
    geometry = geometry_from_source(source)
    a, b = geometry["site_ids"]
    geometry["constraints"] = [
        {"site_id": a, "mask": [True] * 3, "basis": basis},
        {"site_id": b, "mask": [False, False, True], "basis": basis},
    ]
    out = serialize_structure_candidate(source, geometry, target)
    assert not out["conversion_losses"]
    assert [row["mask"] for row in out["structure"]["constraints"]] == [
        [True] * 3,
        [False, False, True],
    ]
    geometry["constraints"][1]["mask"] = [True, False, False]
    with pytest.raises(ScientificEditError, match="loss_acknowledgement"):
        serialize_structure_candidate(source, geometry, target)
    preview = serialize_structure_candidate(source, geometry, target, require_ack=False)
    assert preview["conversion_losses"] == ["constraint_basis_not_representable_in_target"]
    assert [row["mask"] for row in preview["structure"]["constraints"]] == [[True] * 3]


def test_antiparallel_oblique_rotation_keeps_internal_distances():
    source = slab_source()
    molecule = {
        "symbols": ["O", "H", "H"],
        "site_ids": ["o", "h1", "h2"],
        "positions": [[0, 0, 0], [0.6, 0, 0.8], [0, 1, 0]],
        "pbc": [False] * 3,
        "cell": [[0] * 3 for _ in range(3)],
    }
    candidate = preview_structure_candidate(
        source,
        None,
        "adsorbate",
        {
            "adsorbate_geometry": molecule,
            "molecule_index": 0,
            "height": 2,
            "position_xy": [1, 2],
            "molecule_axis": [3, 0, 4],
            "direction": [-3, 0, -4],
        },
    )
    o, h1, h2 = np.array(candidate["geometry"]["positions"][-3:])
    np.testing.assert_allclose(h1 - o, [-0.6, 0, -0.8], atol=1e-12)
    assert np.linalg.norm(h2 - o) == pytest.approx(1)
    assert np.linalg.norm(h2 - h1) == pytest.approx(2**0.5)


def test_bridge_uses_nearest_periodic_image(tmp_path: Path):
    server = import_structure_server()
    slab = tmp_path / "POSCAR"
    slab.write_text("Cu\n1\n8 0 0\n3 6 0\n0 0 20\nCu\n2\nCartesian\n1 0 5\n7 0 5\n")
    ads = tmp_path / "H.xyz"
    ads.write_text("1\nH\nH 0 0 0\n")
    result = server.structure_build_adsorption_sites(
        {
            "slab_path": str(slab),
            "adsorbate_path": str(ads),
            "site_types": ["bridge"],
            "output_dir": str(tmp_path / "out"),
        }
    )
    parsed = server.parse_poscar(Path(result["candidates"][0]["path"]))
    assert parsed["cartesian"][-1] == pytest.approx([0, 0, 6.8])


def directed_inputs(root: Path):
    slab, ads = root / "POSCAR", root / "CO.xyz"
    slab.write_text(
        "tilted Cu O geometry fixture\n1\n8 0 0\n3 4.8 3.6\n2 -12 16\nCu O\n3 1\n"
        "Cartesian\n1 -1.2 1.6\n1 -2.4 3.2\n7 -2.4 3.2\n7 -1.2 1.6\n"
    )
    ads.write_text("2\nCO translated\nC 2 4 3\nO 3.14 4 3\n")
    request = skill_example(
        "chem-scientific-modeling", "structure_build_adsorption_sites", case="directed_bridge"
    )
    request["arguments"].update(
        slab_path=str(slab), adsorbate_path=str(ads), output_dir=str(root / "bridge")
    )
    return request


def test_directed_bridge_skill_and_preflight_through_stdio(tmp_path):
    request = directed_inputs(tmp_path)
    tool = request["tool"]
    check = "structure_adsorption_preflight"
    convert = "structure_convert_with_ase"
    vasp = "vasp_validate_input_set"
    assert (request["server"], tool) == ("structure", "structure_build_adsorption_sites")
    with structure_stdio(tmp_path, tool, check, convert, vasp_tool=vasp) as (server, schemas):
        args = request["arguments"]
        validate(args, schemas[tool])
        args["placement"]["molecule_index"] = 2
        failure = call_mcp_tool(server, "chem_compute_call_tool", request, 4)
        assert failure.get("result_status") != "ok" and not (tmp_path / "bridge").exists()
        args["placement"]["molecule_index"] = 0
        reply = call_mcp_tool(server, "chem_compute_call_tool", request, 5)
        assert reply["handler_executed"] and reply["result_status"] == "ok", reply
        (candidate,) = reply["result"]["candidates"]
        assert candidate["constraint_verification"]["status"] == "verified"
        assert candidate["fixed_atom_indices"] == [0, 3]
        assert candidate["adsorbate_indices"] == [4, 5]
        assert candidate["placement"]["binding_poscar_index"] == 5
        assert candidate["placement"]["site_centroid_angstrom"] == pytest.approx([0, -2.4, 3.2])
        assert not candidate["can_promote_to_success"]
        atoms = read(candidate["path"], format="vasp")
        assert atoms.get_chemical_symbols() == ["Cu", "Cu", "Cu", "O", "O", "C"]
        np.testing.assert_allclose(atoms.positions[5], [0, -3.48, 4.64], atol=1e-8)
        np.testing.assert_allclose(atoms.positions[4], [0, -4.164, 5.552], atol=1e-8)
        assert atoms.constraints[0].index.tolist() == [0, 3]
        inputs = {
            "structure_path": candidate["path"],
            "adsorbate_indices": candidate["adsorbate_indices"],
            "slab_indices": candidate["substrate_indices"],
            "fixed_layer_indices": candidate["fixed_atom_indices"],
            "require_selective_dynamics": True,
            "adsorbate_bond_pairs": [[5, 4]],
        }
        validate(inputs, schemas[check])
        result = call_mcp_tool(
            server,
            "chem_compute_call_tool",
            {
                "server": "structure",
                "tool": check,
                "arguments": inputs,
            },
            6,
        )["result"]
        assert not result["problems"], result
        assert result["selective_dynamics"]["exact_fixed_mask"]
        assert result["height_summary"]["min_height_above_slab"] == pytest.approx(1.8)
        assert result["vacuum_thickness"] == pytest.approx(15.06)
        assert result["key_bond_lengths"][0]["distance_angstrom"] == pytest.approx(1.14)
        assert result["nearest_adsorbate_slab_distance"] == pytest.approx(np.hypot(1, 1.8))
        workdir = Path(candidate["path"]).parent
        export = {
            "input_path": candidate["path"],
            "input_format": "vasp",
            "output_path": str(workdir / "POSCAR"),
            "output_format": "vasp",
        }
        validate(export, schemas[convert])
        saved = call_mcp_tool(
            server,
            "chem_compute_call_tool",
            {"server": "structure", "tool": convert, "arguments": export},
            7,
        )["result"]
        assert saved["constraint_round_trip"] == "verified"
        validate({"workdir": str(workdir)}, schemas[vasp])
        audit = call_mcp_tool(
            server,
            "chem_compute_call_tool",
            {"server": "vasp", "tool": vasp, "arguments": {"workdir": str(workdir)}},
            8,
        )["result"]
        assert audit["structure"]["symbols"] == ["Cu", "O", "C"]
        assert audit["structure"]["counts"] == [3, 2, 1]
        assert audit["structure"]["selective_flags_ok"] and not audit["structure"]["problems"]
        assert "missing_required_files" in audit["problems"]


def test_high_shear_requires_reduced_periodic_basis(tmp_path):
    server = import_structure_server()
    path = tmp_path / "POSCAR"
    path.write_text("shear\n1\n4 0 0\n24 3 0\n0 0 20\nCu H\n1 1\nDirect\n0 0 0\n0 0.49 0.1\n")
    parsed = server.parse_poscar(path)
    # Nearest lateral repeat b-6a. Nearest Cu-H displacement uses -3a.
    assert server.min_lateral_image_distance(parsed, [1]) == pytest.approx(3)
    expected = np.linalg.norm([-0.24, 1.47, 2])
    assert server.minimum_in_plane_image_distance(parsed, 0, 1) == pytest.approx(expected)
    assert server.nearest_adsorbate_slab_distance(parsed, [1], [0]) == pytest.approx(expected)


def test_tilted_automatic_top_is_independent_of_bottom_freezing(tmp_path):
    args = directed_inputs(tmp_path)["arguments"]
    args.pop("placement")
    args["site_types"] = ["top"]
    Path(args["adsorbate_path"]).write_text("1\nH\nH 0 0 0\n")
    server = import_structure_server()
    frozen = server.structure_build_adsorption_sites(args)["candidates"][0]
    args.update(output_dir=str(tmp_path / "preserve"), freeze_policy={"mode": "preserve"})
    free = server.structure_build_adsorption_sites(args)["candidates"][0]
    assert frozen["fully_fixed_atom_indices"] == [0, 3]
    assert not free["fixed_atom_indices"]
    first = read(frozen["path"], format="vasp")
    second = read(free["path"], format="vasp")
    np.testing.assert_allclose(second.positions, first.positions, atol=1e-8)


def test_c_wrapped_site_on_sheared_slab_preserves_height_and_nearest_contact(tmp_path):
    server = import_structure_server()
    slab = tmp_path / "POSCAR"
    slab.write_text(
        "Cu\n1\n8 0 0\n2 8 0\n3 0 20\nCu\n3\nSelective dynamics\nCartesian\n"
        "0 0 18 F F F\n1 0 19.9 T T F\n4 0 0.1 T T T\n"
    )
    ads = tmp_path / "CO.xyz"
    ads.write_text("2\nCO reversed\nO 3.14 4 3\nC 2 4 3\n")
    built = server.structure_build_adsorption_sites(
        {
            "slab_path": str(slab),
            "adsorbate_path": str(ads),
            "output_dir": str(tmp_path / "out"),
            "placement": {
                "site_indices": [1, 2],
                "molecule_index": 1,
                "molecule_axis": [1, 0, 0],
                "direction": [0, 0, 1],
            },
            "height": 2,
        }
    )
    candidate = built["candidates"][0]
    # Site 2 shifts by c-a to (-1, 0, 20.1) next to site 1.
    assert candidate["placement"]["site_centroid_angstrom"] == pytest.approx([0, 0, 20])
    assert candidate["placement"]["binding_poscar_index"] == 4
    assert candidate["fixed_atom_indices"] == [0, 1]
    assert candidate["fully_fixed_atom_indices"] == [0]
    assert candidate["partially_fixed_atom_indices"] == [1]
    parsed = server.parse_poscar(Path(candidate["path"]))
    assert parsed["selective_flags"][:2] == [[False] * 3, [True, True, False]]
    result = server.structure_adsorption_preflight(
        {
            "structure_path": candidate["path"],
            "slab_indices": [0, 1, 2],
            "adsorbate_indices": [3, 4],
            "adsorbate_bond_pairs": [[3, 4]],
            "fixed_layer_indices": [0],
        }
    )
    assert result["vacuum_thickness"] == pytest.approx(14.86)
    assert result["height_summary"]["min_height_above_slab"] == pytest.approx(1.9)
    assert result["nearest_adsorbate_slab_distance"] == pytest.approx(np.hypot(1, 1.9))
    assert "highest_atom_outside_cell_z_range" in result["review_reasons"]
    assert "fixed_layer_mask_mismatch" in result["problems"]
    assert result["selective_dynamics"]["partially_fixed_indices"] == [1]
    assert not result["selective_dynamics"]["exact_fixed_mask"]


def test_periodic_candidate_rejects_linearly_dependent_cell():
    source = slab_source()
    source["cell"][2] = [9, 5, 0]
    with pytest.raises(ScientificEditError, match="periodic_candidate_requires_full_rank_cell"):
        preview_structure_candidate(source, None, "supercell", {"repeat": [1, 1, 2]})


def test_unit_determinant_does_not_bypass_supercell_search_limit():
    matrix = [[1, 10**25, 0], [0, 1, 0], [0, 0, 1]]
    with pytest.raises(ScientificEditError, match="supercell_lattice_search_budget_exceeded"):
        preview_structure_candidate(slab_source(), None, "supercell", {"matrix": matrix})


@pytest.mark.parametrize(
    ("matrix", "mask", "expected"),
    [
        ([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], [False, False, True], [False, False, True]),
        ([[0, 2, 0], [-1, 0, 0], [0, 0, 1]], [False, True, True], [True, False, True]),
    ],
)
def test_supercell_preserves_representable_subspaces_by_parent(matrix, mask, expected):
    source = slab_source()
    site = source["site_ids"][1]
    source["constraints"] = [{"site_id": site, "basis": "fractional", "mask": mask}]
    result = preview_structure_candidate(source, None, "supercell", {"matrix": matrix})
    geometry = result["geometry"]
    children = result["lineage"]["site_mapping"][1]["target_site_ids"]
    assert len(children) == 2
    assert geometry["constraints"] == [
        {"site_id": child, "basis": "fractional", "mask": expected} for child in children
    ]
    out = serialize_structure_candidate(source, geometry, "vasp")
    assert not out["conversion_losses"]
    assert [row["mask"] for row in out["structure"]["constraints"]] == [expected, expected]
    before = np.array(source["cell"])[np.logical_not(mask)]
    after = np.array(geometry["cell"])[np.logical_not(expected)]
    np.testing.assert_allclose(
        np.linalg.pinv(before) @ before, np.linalg.pinv(after) @ after, atol=1e-12
    )


def test_core_preview_uses_same_tilted_bridge_as_mcp(tmp_path):
    request = directed_inputs(tmp_path)["arguments"]
    slab = read(request["slab_path"], format="vasp")
    molecule = read(request["adsorbate_path"], format="xyz")
    source = structure_dto(
        engine="vasp",
        path="POSCAR",
        content=Path(request["slab_path"]).read_bytes(),
        format="vasp",
        symbols=slab.get_chemical_symbols(),
        positions=slab.positions.tolist(),
        cell=slab.cell.array.tolist(),
        pbc=slab.pbc.tolist(),
    )
    ids = source["site_ids"]
    frozen = preview_structure_candidate(
        source,
        None,
        "constraints",
        {"site_ids": [ids[0], ids[3]], "mask": [True] * 3, "basis": "fractional"},
    )
    args = {
        "adsorbate_geometry": {
            "symbols": molecule.get_chemical_symbols(),
            "positions": molecule.positions.tolist(),
            "pbc": [False] * 3,
            "cell": [[0] * 3 for _ in range(3)],
            "site_ids": ["C", "O"],
        },
        "binding_site_ids": ids[1:3],
        "height_reference": "site_centroid",
        "molecule_index": 0,
        "molecule_axis": [1, 0, 0],
        "direction": "surface_normal",
        "height": request["height"],
    }
    preview = preview_structure_candidate(source, frozen["geometry"], "adsorbate", args)
    geometry = preview["geometry"]
    assert geometry["constraints"] == frozen["geometry"]["constraints"]
    assert preview["lineage"]["parameters"]["site_centroid_angstrom"] == pytest.approx(
        [0, -2.4, 3.2]
    )
    assert preview["contact_report"]["minimum_observed_distance"] == pytest.approx(np.hypot(1, 1.8))
    result = import_structure_server().structure_build_adsorption_sites(request)
    candidate = result["candidates"][0]
    exported = read(candidate["path"], format="vasp")
    expected = np.asarray(geometry["positions"])[[0, 1, 2, 3, 5, 4]]
    np.testing.assert_allclose(exported.positions, expected, atol=1e-8)
    assert preview["lineage"]["adsorbate_site_mapping"] == [
        {"source_site_id": "C", "target_site_ids": [geometry["site_ids"][4]]},
        {"source_site_id": "O", "target_site_ids": [geometry["site_ids"][5]]},
    ]
    with pytest.raises(ScientificEditError, match="site_centroid"):
        preview_structure_candidate(source, None, "adsorbate", {**args, "position_xy": [1, 1]})
    args["adsorbate_geometry"]["constraints"] = [
        {"site_id": "O", "basis": "fractional", "mask": [True, False, False]}
    ]
    with pytest.raises(ScientificEditError, match="fractional_constraints_require_full_rank_cell"):
        preview_structure_candidate(source, None, "adsorbate", args)


def test_existing_extxyz_edit_matches_candidate_constraint_conversion():
    data = (
        b'2\nLattice="6 0 0 3 5 0 0 0 20" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        b"Cu 0 0 0\nCu 1 2 3\n"
    )
    source = read_xyz_structure("ml", "Cu.extxyz", data)
    geometry = geometry_from_source(source)
    geometry["constraints"] = [
        {"site_id": source["site_ids"][1], "basis": "fractional", "mask": [False, False, True]}
    ]
    edited = write_xyz_structure("ml", "Cu.extxyz", data, geometry)
    reread = read_xyz_structure("ml", "Cu.extxyz", edited)
    assert reread["constraints"] == [
        {"site_id": reread["site_ids"][1], "basis": "cartesian", "mask": [False, False, True]}
    ]
    geometry["constraints"][0]["mask"] = [True, False, False]
    with pytest.raises(ScientificEditError, match="extxyz_partial_constraints"):
        write_xyz_structure("ml", "Cu.extxyz", data, geometry)


@pytest.mark.parametrize("indices", [[0, 1, 2], [0, 1, 2, 3]])
def test_explicit_hollow_centroid_is_local_across_two_periodic_edges(tmp_path, indices):
    args = directed_inputs(tmp_path)["arguments"]
    Path(args["slab_path"]).write_text(
        "Cu\n1\n10 0 0\n2 10 0\n0 0 20\nCu\n4\nCartesian\n1 1 4\n9 1 4\n3 9 4\n11 9 4\n"
    )
    args.pop("freeze_policy")
    args["placement"]["site_indices"] = indices
    result = import_structure_server().structure_build_adsorption_sites(args)
    candidate = result["candidates"][0]
    expected = 1 / 3 if len(indices) == 3 else 0
    assert candidate["placement"]["site_centroid_angstrom"] == pytest.approx(
        [expected, expected, 4]
    )
    assert candidate["site_type"] == "hollow"
    assert not candidate["fixed_atom_indices"]


def test_bad_adsorbate_or_existing_manifest_cannot_publish_partial_candidates(tmp_path):
    server = import_structure_server()
    args = directed_inputs(tmp_path)["arguments"]
    output_dir = Path(args["output_dir"])
    original = Path(args["adsorbate_path"]).read_text()
    for malformed in (original + original, original.replace("3.14", "nan"), original[:-6]):
        Path(args["adsorbate_path"]).write_text(malformed)
        with pytest.raises(ValueError):
            server.structure_build_adsorption_sites(args)
        assert not output_dir.exists()
    Path(args["adsorbate_path"]).write_text(original)
    output_dir.mkdir()
    manifest = output_dir / "adsorption_candidates.json"
    manifest.write_text("prior work")
    with pytest.raises(FileExistsError):
        server.structure_build_adsorption_sites(args)
    assert list(output_dir.iterdir()) == [manifest] and manifest.read_text() == "prior work"


def test_cif_occupancy_is_checked_before_ase_can_publish_dominant_species(tmp_path):
    request = skill_example(
        "chem-scientific-modeling", "structure_convert_with_ase", case="ordered_cif"
    )
    cut = skill_example("chem-scientific-modeling", "structure_build_slab", case="bulk_cut")
    source = tmp_path / "bulk.cif"
    target = tmp_path / "POSCAR.bulk"
    slab = tmp_path / "POSCAR.slab"
    request["arguments"].update(input_path=str(source), output_path=str(target))
    cut["arguments"].update(input_path=str(source), output_path=str(slab))
    header = """data_bulk
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
"""
    with structure_stdio(tmp_path, request["tool"], cut["tool"]) as (process, schemas):
        validate(request["arguments"], schemas[request["tool"]])
        validate(cut["arguments"], schemas[cut["tool"]])
        source.write_text(header + "Si1 Si .1 .2 .3 .5\nGe1 Ge .1 .2 .3 .5\n")
        mixed = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert CIF_ORDER_BLOCKER in mixed["blockers"] and not target.exists()
        partial = tmp_path / "partial.cif"
        partial.write_text(header + "Si1 Si .1 .2 .3 .5\n")
        cut["arguments"]["input_path"] = str(partial)
        blocked = call_mcp_tool(process, "chem_compute_call_tool", cut, 5)["result"]
        assert CIF_ORDER_BLOCKER in blocked["blockers"] and not slab.exists()
        ordered = tmp_path / "ordered.cif"
        ordered.write_text(header + "Si1 Si .1 .2 .3 1\n")
        request["arguments"]["input_path"] = str(ordered)
        ok = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert ok["status"] == "completed"
        atoms = read(target, format="vasp")
        assert atoms.get_chemical_symbols() == ["Si"]
        np.testing.assert_allclose(atoms.cell.cellpar(), [4, 4, 4, 90, 90, 120])
        np.testing.assert_allclose(atoms.get_scaled_positions(), [[0.1, 0.2, 0.3]])


def test_slab_cut_skill_checks_constraint_basis_and_batch_failures(tmp_path):
    request = skill_example("chem-scientific-modeling", "structure_build_slab", case="bulk_cut")
    bulk = skill_example(
        "chem-scientific-modeling", "structure_build_bulk_with_ase", case="cubic_cu"
    )
    batch = "structure_batch_generate_candidates"
    source = tmp_path / "POSCAR.bulk"
    target = tmp_path / "POSCAR.slab"
    header = "Cu bcc test\n1\n3 0 0\n0 3 0\n0 0 3\nCu\n2\nSelective dynamics\nDirect\n"
    source.write_text(header + "0 0 0 F F F\n0.5 0.5 0.5 T F F\n")
    args = request["arguments"]
    args.update(input_path=str(source), output_path=str(target))
    with structure_stdio(tmp_path, request["tool"], batch, bulk["tool"]) as (process, schemas):
        schema = schemas[request["tool"]]
        validate(args, schema)
        for extra in ({"layers": 0}, {"vacuum": 0}, {"miller_index": [0, 0, 0]}):
            with pytest.raises(ValidationError):
                validate({**args, **extra}, schema)
        blocked = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert "slab_partial_constraints_require_remapping" in blocked["blockers"]
        assert not target.exists()
        output = tmp_path / "batch"
        batch_request = skill_example("chem-scientific-modeling", batch, case="bulk_batch")
        batch_args = batch_request["arguments"]
        batch_args.update(structure_path=str(source), output_dir=str(output))
        validate(batch_args, schemas[batch])
        failure = call_mcp_tool(process, "chem_compute_call_tool", batch_request, 5)["result"]
        assert failure["status"] == "BLOCK" and failure["candidates"] == []
        assert not list(output.iterdir())
        reference = tmp_path / "POSCAR.reference"
        reference.write_text(header + "0 0 0 F F F\n0.5 0.5 0.5 T T T\n")
        args.update(input_path=str(reference))
        ok = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert ok["status"] == "completed" and ok["constraint_round_trip"] == "verified"
        slab = read(target, format="vasp")
        assert len(slab) == 4 and slab.constraints[0].index.tolist() == [0, 2]
        assert slab.cell[2, 2] - np.ptp(slab.positions[:, 2]) == pytest.approx(16)
        batch_args.update(structure_path=str(reference))
        success = call_mcp_tool(process, "chem_compute_call_tool", batch_request, 7)["result"]
        assert success["status"] == "ok" and Path(success["manifest_path"]).is_file()
        generated = read(success["candidates"][0]["path"], format="vasp")
        assert generated.constraints[0].index.tolist() == [0, 2, 4]
        assert generated.cell[2, 2] - np.ptp(generated.positions[:, 2]) == pytest.approx(30)
        collision = tmp_path / "reserved"
        collision.mkdir()
        manifest = collision / "structure_candidate_manifest.json"
        manifest.write_text("existing")
        batch_args.update(output_dir=str(collision))
        call_mcp_tool(process, "chem_compute_call_tool", batch_request, 8)
        assert list(collision.iterdir()) == [manifest] and manifest.read_text() == "existing"
        crystal = tmp_path / "POSCAR.cubic"
        bulk["arguments"]["output_path"] = str(crystal)
        validate(bulk["arguments"], schemas[bulk["tool"]])
        with pytest.raises(ValidationError):
            validate({**bulk["arguments"], "a": 0}, schemas[bulk["tool"]])
        made = call_mcp_tool(process, "chem_compute_call_tool", bulk, 9)["result"]
        assert made["status"] == "completed" and made["cubic_requested"] is True
        conventional = read(crystal, format="vasp")
        assert len(conventional) == 4
        np.testing.assert_allclose(conventional.cell.array, np.eye(3) * 3.6)
        cut = tmp_path / "POSCAR.100"
        args.update(input_path=str(crystal), output_path=str(cut))
        assert (
            call_mcp_tool(process, "chem_compute_call_tool", request, 10)["result"]["status"]
            == "completed"
        )
        surface = read(cut, format="vasp")
        assert len(surface) == 8
        np.testing.assert_allclose(surface.cell.cellpar(), [3.6, 3.6, 21.4, 90, 90, 90])


def test_constrained_frame_skill_rejects_loss_and_recovers_through_stdio(tmp_path):
    request = skill_example(
        "chem-scientific-modeling", "structure_convert_with_ase", case="constrained_frame"
    )
    assert (request["server"], request["tool"]) == ("structure", "structure_convert_with_ase")
    source = tmp_path / "CONTCAR"
    header = "Si\n1\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\nSelective dynamics\nCartesian\n"
    original = header + "0 0 0 F F F\n1.35 1.35 1.35 T F F\n"
    source.write_text(original)
    args = request["arguments"]
    output = tmp_path / "snapshot.extxyz"
    args.update(input_path=str(source), output_path=str(output))
    with structure_stdio(tmp_path, request["tool"]) as (process, schemas):
        schema = schemas[request["tool"]]
        validate(args, schema)
        blocked = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert blocked["status"] != "completed"
        assert blocked["blockers"] == ["constraint_basis_not_representable_in_target"]
        assert not output.exists()
        for request_id, fmt in enumerate(("traj", "vasp"), start=5):
            target = output.with_suffix("." + fmt)
            args.update(output_path=str(target), output_format=fmt)
            validate(args, schema)
            result = call_mcp_tool(process, "chem_compute_call_tool", request, request_id)["result"]
            assert result["status"] == "completed" and result["constraint_round_trip"] == "verified"
            atoms = read(target, format=fmt)
            assert constraints_from_ase(atoms, ["a", "b"]) == [
                {"site_id": "a", "mask": [True] * 3, "basis": "cartesian"},
                {"site_id": "b", "mask": [False, True, True], "basis": "fractional"},
            ]
        assert source.read_text() == original
        # On this permuted lattice the first vector is y, not x.
        second = tmp_path / "POSCAR"
        second.write_text(
            original.replace("0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0", "0 3 0\n0 0 4\n5 0 0")
        )
        args.update(input_path=str(second), output_path=str(output), output_format="extxyz")
        ok = call_mcp_tool(process, "chem_compute_call_tool", request, 7)["result"]
        assert ok["constraint_round_trip"] == "verified"
        assert [row["mask"] for row in constraints_from_ase(read(output), ["a", "b"])] == [
            [True] * 3,
            [True, False, True],
        ]
        args.update(append_input_paths=[str(source)], output_path=str(tmp_path / "two.extxyz"))
        failed = call_mcp_tool(process, "chem_compute_call_tool", request, 8)["result"]
        assert failed["constraint_round_trip"] == "blocked"
        assert not Path(args["output_path"]).exists()


def test_vacancy_placement_replays_parent_before_vasp_handoff(tmp_path):
    import hashlib

    from test_modeling_offline_handoffs import _router

    request = skill_example("chem-scientific-modeling", "structure_build_adsorption_sites",
                            case="vacancy_source", reference="interface-poses.md")
    tool = request["tool"]
    parent, bare, co = (tmp_path / name for name in ("POSCAR", "vac.vasp", "CO.xyz"))
    # Rotate (x,y,z) to (x,-z,y). A full c shift changes the lateral x too.
    text = ("MgO\n1\n10 0 0\n0 0 10\n2 -20 0\nMg O\n4 3\nSelective dynamics\nCartesian\n"
            "0 -17 0 F F F\n5 -17 5 F F F\n2 -19 2 T T T\n7 -19 7 T T T\n"
            "-2.25 -.1 2 T T T\n4.5 -20.2 7 T T T\n2 -20.2 7 T T T\n")
    parent.write_text(text)
    co.write_text("2\nCO\nC 0 0 0\nO 0 0 1.15\n")
    with _router(tmp_path) as run:
        vac = run("structure_build_defect", dict(structure_path=str(parent), output_path=str(bare),
                                                 defect_type="vacancy", site_index=4))
        args = dict(request["arguments"], slab_path=str(bare), adsorbate_path=str(co),
                    output_dir=str(tmp_path / "pose"))
        args["placement"]["vacancy_source"] = dict(parent_path=str(parent), builder_receipt=vac["builder_receipt"])
        parent.write_text(text.replace("-.1 2", "-.3 2"))
        run(tool, args, reject="defect_parent_identity_changed")
        parent.write_text(text)
        original = bare.read_bytes()
        rows = original.splitlines(keepends=True)
        rows[-1], rows[-2] = rows[-2], rows[-1]
        bare.write_bytes(b"".join(rows))
        run(tool, args, reject="placement_requires_matching_vacancy_receipt")
        assert not (tmp_path / "pose").exists()
        bare.write_bytes(original)
        built = run(tool, args)
        c, = built["candidates"]
        src = dict(structure_path=c["path"], candidate_manifest_path=built["manifest_path"])
        site = run("structure_adsorption_preflight", src)["directed_site"]
        assert site["substrate_indices"] == [] and site["binding_index"] == 7
        assert site["bare_sha256"] == "sha256:" + hashlib.sha256(original).hexdigest()
        assert site["vacancy"]["bare_to_parent_indices"] == [0, 1, 2, 3, 5, 6]
        assert site["vacancy"]["parent_site_index"] == 4
        assert site["reference_site_centroid_angstrom"] == pytest.approx([-.25, -20.1, 2])
        assert read(c["path"], format="vasp").positions[7] == pytest.approx([-.25, -21.9, 2])
        # A manual request for current index 4 is still the surviving parent atom 5.
        manual = dict(args["placement"], site_indices=[4])
        del manual["vacancy_source"]
        top = run(tool, dict(args, placement=manual, output_dir=str(tmp_path / "manual")))["candidates"][0]
        assert top["placement"]["site_centroid_angstrom"] == pytest.approx([4.5, -20.2, 7])
        plan = run("vasp_recommend_task_settings", dict(src, workdir=str(tmp_path), task_family="adsorption",
                   periodic_boundary_flags=[True, True, False], maximum_reciprocal_spacing_inv_angstrom=.35))
        assert plan["modeling_source"]["directed_site"] == site
        output = tmp_path / "compiled"
        compile_args = dict(plan["application_plan"]["preview_parameters"], project_root=str(tmp_path),
                            workdir=str(output))
        preview = run("vasp_input_bundle_compile", compile_args)
        reasons = {k: f"合成空位核对 {k}" for k in preview["missing_incar_parameter_reasons"]}
        saved = run("vasp_input_bundle_compile", dict(compile_args, write=True, parameter_reasons=reasons))
        assert saved["status"] == "partial"
        assert (output / "POSCAR").read_bytes() == Path(c["path"]).read_bytes()
        assert read(output / "POSCAR").positions[7] == pytest.approx([-.25, -21.9, 2])
