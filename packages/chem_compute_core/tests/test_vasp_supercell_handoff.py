"""Prepare from a user-selected supercell without retyping atoms or axes."""

import hashlib
import io

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from _mcp_test_helpers import skill_example
from ase.io import read
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot
from jsonschema import validate

POSCAR = (
    "partial slab\n1\n5 0 0\n2 4.5 0\n4 0 20\nCu O\n1 1\nSelective dynamics\nDirect\n"
    ".25 .25 -.05 F F F\n.25 .25 .05 T T T\n"
)
MATRIX = [[2, 0, 0], [0, 0, 1], [0, -1, 0]]


def call(tool, **args):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "arguments": args, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_supercell_candidate_to_preview_keeps_axis_swap_and_parent_rows(tmp_path):
    snapshot = LocalStructureSnapshot.from_payload(
        structure_id="partial", species=["Cu", "O"], lattice_angstrom=[[5, 0, 0], [2, 4.5, 0], [4, 0, 20]],
        fractional_coordinates=[[.25, .25, -.05], [.25, .25, .05]], constraints=[[0]], pbc=(True, True, False),
    )
    result = call("vasp_modeling_supercell", request_id="partial",
                  source_structure=snapshot.model_dump(mode="json"), scaling_matrix=MATRIX)
    [candidate] = result["candidates"]
    (tmp_path / "POSCAR").write_text("not the source")
    request = dict(workdir=str(tmp_path), modeling_candidate=candidate, task_family="relax",
                   maximum_reciprocal_spacing_inv_angstrom=.35)
    report = call("vasp_recommend_task_settings", **request)
    assert report["status"] == "REVIEW", report.get("blockers")
    source = report["modeling_source"]
    assert source["output_sha256"] == candidate["output_sha256"]
    assert source["parent_source_indices"] == [0, 0, 1, 1]
    preview = report["application_plan"]["preview_parameters"]
    assert preview["periodic_boundary_flags"] == [True, False, True]
    assert preview["kpoints"][1] == 1 and min(preview["kpoints"][::2]) > 1
    content = preview["poscar_content"]
    assert hashlib.sha256(content.encode()).hexdigest() == preview["expected_structure_sha256"]
    reviewed = call("vasp_input_bundle_compile", **preview, workdir=str(tmp_path / "new"))
    assert reviewed["status"] == "preview", reviewed.get("blockers")
    atoms = read(io.StringIO(content), format="vasp")
    assert atoms.get_chemical_symbols() == ["Cu", "Cu", "O", "O"]
    assert atoms.constraints[0].get_indices().tolist() == [0, 1]
    assert atoms.get_scaled_positions(wrap=False)[:, 1] == pytest.approx([-.05, -.05, .05, .05])
    assert not (tmp_path / "new").exists()
    assert (tmp_path / "POSCAR").read_text() == "not the source"
    conflict = call("vasp_recommend_task_settings", **request, periodic_boundary_flags=[True, True, False])
    assert conflict["status"] == "BLOCK"


def test_local_matrix_to_compiler_without_transferring_any_atoms(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    source = tmp_path / "POSCAR"
    source.write_text(POSCAR)
    name = "vasp_recommend_task_settings"
    plans = load_chem_mcp_server().chem_compute_list_tools({"server": "vasp", "query": "超胞 输入", "detail": "index"})
    assert name in {row["name"] for row in plans["tools"]}
    args = skill_example("chem-vasp-real-compute-runbook", name, case="local_supercell")["arguments"]
    args["workdir"] = str(tmp_path)
    result = call(name, **args)
    assert result["status"] == "REVIEW", result.get("blockers")
    preview = result["application_plan"]["preview_parameters"]
    receipt = result["supercell_source"]
    assert preview["supercell_source"] == receipt
    assert receipt["parent_pbc"] == [True, True, False] and receipt["scaling_matrix"] == MATRIX
    assert receipt["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert "poscar_content" not in preview and "poscar_path" not in preview
    assert preview["periodic_boundary_flags"] == [True, False, True] and preview["kpoints"][1] == 1
    larger = call(name, **dict(args, supercell_matrix=[[8, 0, 0], [0, 8, 0], [0, 0, 1]]))
    assert larger["structure_summary"]["atom_count"] == 128
    assert abs(len(json.dumps(larger["application_plan"]["preview_parameters"])) - len(json.dumps(preview))) < 16
    output = tmp_path / "expanded"
    compiler = "vasp_input_bundle_compile"
    request = dict(preview, workdir=str(output), project_root=str(tmp_path))
    readback = call(compiler, **request)
    assert readback["status"] == "preview", readback.get("blockers")
    assert readback["structure_identity"]["planned_sha256"] == preview["expected_structure_sha256"]
    assert not output.exists()
    assert call(compiler, **dict(request, periodic_boundary_flags=receipt["parent_pbc"]))["status"] == "BLOCK"
    identity_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    altered = dict(receipt, scaling_matrix=identity_matrix)
    assert call(compiler, **dict(request, supercell_source=altered))["blockers"] == ["supercell_snapshot_changed"]
    source.write_text(POSCAR.replace("F F F", "T F F"))
    assert call(compiler, **request)["blockers"] == ["structure_identity_changed"]
    partial = call(name, **args)
    assert partial["recommendation"]["selective_dynamics"]["partial_atom_indices"] == [1, 2]
    shear = [[2, 1, 0], [0, 1, 0], [0, 0, 1]]
    blocked = call(name, **dict(args, supercell_matrix=shear))
    assert blocked["blockers"] == ["supercell_direct_constraint_not_representable:parent_row_1based=1"]
    args.pop("periodic_boundary_flags")
    assert call(name, **args)["blockers"] == ["supercell_requires_parent_periodic_boundary_flags"]
    assert not output.exists()
    source.write_text(POSCAR)
    reasons = {key: f"合成超胞, 根据审阅后的弛豫方案保留 {key}。" for key in readback["missing_incar_parameter_reasons"]}
    published = call(compiler, **dict(request, write=True, parameter_reasons=reasons))
    assert published["status"] == "partial", published
    assert not (output / "POTCAR").exists()
    assert hashlib.sha256((output / "POSCAR").read_bytes()).hexdigest() == preview["expected_structure_sha256"]
    loaded = read(output / "POSCAR", format="vasp")
    assert loaded.constraints[0].get_indices().tolist() == [0, 1]
    assert loaded.get_scaled_positions(wrap=False)[:, 1] == pytest.approx([-.05, -.05, .05, .05])
    assert (output / "KPOINTS").read_text().splitlines()[3].split() == list(map(str, preview["kpoints"]))
    assert source.read_text() == POSCAR


def test_partial_supercell_replay_preserves_free_spans_in_cartesian_space(tmp_path):
    import numpy as np
    from pymatgen.io.vasp.inputs import Poscar

    source = tmp_path / "POSCAR"
    source.write_text(
        "inclined\n1\n5 1 0\n2 4.5 0\n4 0 20\nCu O\n3 1\nSelective dynamics\nCartesian\n"
        "0 0 0 T F T\n2 2 1 F T F\n2 0 -1 F F F\n1 3 2 T T T\n"
    )
    original = Poscar.from_file(source, check_for_potcar=False)
    name = "vasp_recommend_task_settings"
    matrix = [[0, 0, 1], [2, 0, 0], [0, 1, 0]]
    args = dict(workdir=str(tmp_path), task_family="relax", periodic_boundary_flags=[True, True, False],
                maximum_reciprocal_spacing_inv_angstrom=.35)
    plan = call(name, **args, supercell_matrix=matrix)
    assert plan["status"] == "REVIEW", plan.get("blockers")
    mapping = plan["modeling_source"]
    assert mapping["partial_constraint_atoms"] == 4
    assert mapping["parent_source_indices"] == [0, 0, 1, 1, 2, 2, 3, 3]
    request = plan["application_plan"]["preview_parameters"]
    assert request["periodic_boundary_flags"] == [False, True, True] and request["kpoints"][0] == 1
    assert "poscar_content" not in request
    output = tmp_path / "expanded"
    request.update(workdir=str(output), project_root=str(tmp_path))
    compiler = "vasp_input_bundle_compile"
    preview = call(compiler, **request)
    assert preview["status"] == "preview", preview.get("blockers")
    assert not output.exists()
    policy = call(compiler, **dict(request, selective_dynamics_policy={}))
    assert policy["blockers"] == ["supercell_partial_constraints_conflict_with_replacement_policy"]
    # IBRION=5 selects Cartesian Hessian components, not direct axes.
    phonon = call(name, **dict(args, task_family="phonon", supercell_matrix=matrix))
    assert "cartesian_hessian_differs_from_relaxation_subspace" in phonon["recommendation"]["displacement_review"]["blockers"]
    assert phonon["application_plan"]["preview_parameters"] is None
    reasons = {k: f"斜胞位移子空间测试: 已复核 {k}" for k in preview["missing_incar_parameter_reasons"]}
    published = call(compiler, **dict(request, write=True, parameter_reasons=reasons))
    assert published["status"] == "partial", published.get("blockers")
    assert hashlib.sha256((output / "POSCAR").read_bytes()).hexdigest() == request["expected_structure_sha256"]
    final = Poscar.from_file(output / "POSCAR", check_for_potcar=False)
    np.testing.assert_allclose(final.structure.lattice.matrix, matrix @ original.structure.lattice.matrix)

    def projector(poscar, index):
        vectors = poscar.structure.lattice.matrix[poscar.selective_dynamics[index]]
        return np.linalg.pinv(vectors) @ vectors

    for i, parent in enumerate(mapping["parent_source_indices"]):
        assert original.structure[parent].specie == final.structure[i].specie
        np.testing.assert_allclose(projector(original, parent), projector(final, i), atol=1e-12)
    diagonal = call(name, **args, supercell_matrix=[[1, 0, 0], [0, 2, 0], [0, 0, 1]])
    assert diagonal["status"] == "REVIEW", diagonal.get("blockers")
    flags = diagonal["recommendation"]["selective_dynamics"]["selective_flags_preview"]
    assert list(flags.values()) == ["T F T"] * 2 + ["F T F"] * 2 + ["F F F"] * 2 + ["T T T"] * 2
    source.write_text(source.read_text().replace("F T F", "T F F"))
    assert call(compiler, **request)["blockers"] == ["structure_identity_changed"]


def test_exact_mask_mapping_matches_all_cartesian_projectors_for_integer_shears():
    from itertools import product

    import numpy as np
    from _mcp_router_helpers import load_mcp_module

    transform = load_mcp_module("servers.vasp_supercell")._map_direct_flags
    cell = np.array([[3., .7, .9], [1.1, 5., 1.3], [2., 0., 8.]])
    masks = list(product([False, True], repeat=3))

    def projector(lattice, mask):
        rows = lattice[list(mask)]
        return np.linalg.pinv(rows) @ rows

    for matrix in (
        ((2, 1, 0), (0, 1, 0), (0, 0, 1)),
        ((1, 1, 0), (0, 1, 1), (0, 0, 1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 3)),
    ):
        for mask in masks:
            allowed = projector(cell, mask)
            valid = [list(row) for row in masks
                     if np.allclose(allowed, projector(matrix @ cell, row), atol=1e-12, rtol=0)]
            if valid:
                assert transform([list(mask)], matrix) == valid
            else:
                with pytest.raises(ValueError, match="not_representable"):
                    transform([list(mask)], matrix)
