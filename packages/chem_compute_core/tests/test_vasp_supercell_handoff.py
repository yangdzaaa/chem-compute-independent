"""Prepare from a user-selected supercell without retyping atoms or axes."""

import hashlib
import io

import pytest
from _mcp_router_helpers import load_chem_mcp_server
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
