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
    assert call(name, **args)["blockers"] == ["supercell_preview_requires_whole_atom_constraints"]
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
