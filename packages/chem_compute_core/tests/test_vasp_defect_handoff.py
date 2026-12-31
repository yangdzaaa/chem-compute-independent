"""Keep the parent site identity when a vacancy changes the POSCAR row numbers."""

import io

from _mcp_router_helpers import load_chem_mcp_server
from ase.io import read
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot
from jsonschema import validate


def call(tool, **args):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "arguments": args, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_neutral_surface_defect_reuses_selected_site_and_mask(tmp_path):
    parent = LocalStructureSnapshot.from_payload(
        structure_id="tilted-terrace", species=["Cu"] * 4,
        lattice_angstrom=[[5, 0, 0], [2, 18, 0], [1, 0, 5]],
        fractional_coordinates=[[.4, .5, .4], [.5, .6, .5], [.9, .5, .9], [.9, .6, .4]],
        constraints=[[0, 2]], pbc=(True, False, True),
    )
    parent = parent.model_copy(update={"atom_identity": tuple(
        atom.model_copy(update={"source_index": source_id})
        for atom, source_id in zip(parent.atom_identity, [90, 6, 7, 10], strict=True)
    )})
    request = dict(request_id="terrace", source_structure=parent.model_dump(mode="json"),
                   target_species="Cu", charge_states=[0, 1])
    generate = "vasp_modeling_defect_candidates"
    recommend = "vasp_recommend_task_settings"
    settings = dict(workdir=str(tmp_path), task_family="relax", maximum_reciprocal_spacing_inv_angstrom=.4)
    catalog = load_chem_mcp_server().chem_compute_list_tools(
        {"server": "vasp", "query": "缺陷 空位 替位", "detail": "index"}
    )
    assert {generate, recommend} <= {row["name"] for row in catalog["tools"]}
    vacancy = call(generate, defect_kind="vacancy", **request)["candidates"]
    neutral, charged = vacancy[2:4]
    assert neutral["metadata"]["source_index"] == 6
    chosen = call(recommend, modeling_candidate=neutral, **settings)
    assert chosen["status"] == "REVIEW", chosen.get("blockers")
    assert chosen["modeling_source"]["source_indices"] == [90, 7, 10]
    assert chosen["modeling_source"]["defect"]["source_index"] == 6
    preview = chosen["application_plan"]["preview_parameters"]
    assert preview["periodic_boundary_flags"] == [True, False, True] and preview["kpoints"][1] == 1
    atoms = read(io.StringIO(preview["poscar_content"]), format="vasp")
    assert atoms.constraints[0].get_indices().tolist() == [0, 1]
    assert atoms.get_chemical_symbols() == ["Cu"] * 3
    assert call(recommend, modeling_candidate=charged, **settings)["status"] == "BLOCK"
    disguised = dict(charged, metadata=neutral["metadata"])
    assert call(recommend, modeling_candidate=disguised, **settings)["status"] == "BLOCK"
    substituted = call(generate, defect_kind="substitution", substitute_species="Ni", **request)["candidates"][2]
    static = call(recommend, modeling_candidate=substituted, **dict(settings, task_family="static"))
    assert static["status"] == "REVIEW", static.get("blockers")
    identity = static["modeling_source"]
    assert identity["source_indices"] == [90, 6, 7, 10]
    assert identity["defect"]["substitute_species"] == "Ni"
    assert identity["defect"]["site_index"] == 1
    assert identity["defect"]["source_index"] == 6
    assert "electronic_next" not in static["application_plan"]
    assert static["structure_path"] is None
    output = tmp_path / "substitution"
    args = dict(static["application_plan"]["preview_parameters"], workdir=str(output), project_root=str(tmp_path))
    compiler = "vasp_input_bundle_compile"
    preflight = call(compiler, **args)
    assert preflight["status"] == "preview", preflight.get("blockers")
    assert not output.exists()
    reasons = {k: f"合成静态缺陷模型已复核 {k}" for k in preflight["missing_incar_parameter_reasons"]}
    saved = call(compiler, **dict(args, write=True, parameter_reasons=reasons))
    assert saved["status"] == "partial", saved.get("blockers")
    assert not (output / "POTCAR").exists()
    parsed = read(output / "POSCAR", format="vasp")
    assert parsed.get_chemical_symbols() == ["Cu", "Ni", "Cu", "Cu"]
    assert parsed.constraints[0].get_indices().tolist() == [0, 2]
    assert "NELECT" not in {s.split("=")[0].strip() for s in (output / "INCAR").read_text().splitlines()}
