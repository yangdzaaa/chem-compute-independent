"""Keep the parent site identity when a vacancy changes the POSCAR row numbers."""

import io

from _mcp_router_helpers import load_chem_mcp_server
from ase.io import read
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot
from jsonschema import validate


def call(tool, **args):
    server = load_chem_mcp_server()
    request = {"server": tool.split("_", 1)[0], "tool": tool}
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


def _dataset(element, potential=None):
    return f"TITEL = PAW_PBE {potential or element} 2005\nVRHFIN = {element}: s1\nEnd of Dataset\n"


def test_repeated_species_order_must_match_every_declared_potential(tmp_path):
    source = tmp_path / "POSCAR"
    source.write_text(
        "substitution\n1\n6 0 0\n0 6 0\n0 0 18\nCu Ni Cu\n1 1 2\nSelective dynamics\nDirect\n"
        "0 0 .1 F F F\n.25 .25 .2 T F T\n.5 .5 .1 F F F\n.75 .75 .2 T T T\n"
    )
    potcar = tmp_path / "POTCAR"
    output = tmp_path / "relax"
    args = dict(workdir=str(output), poscar_path=str(source), potcar_path=str(potcar),
                task_family="relax", periodic_boundary_flags=[True, True, False], kpoints=[3, 3, 1],
                potential_mapping={"Cu": "Cu", "Ni": "Ni"})
    mixture = _dataset("Cu", "Cu_pv") + _dataset("Ni") + _dataset("Cu")
    potcar.write_text(mixture)
    mixed = call("vasp_input_bundle_compile", **args)
    assert mixed["status"] == "BLOCK" and "potential_mapping_mismatch" in mixed["blockers"]
    assert not output.exists()
    assert "TITEL" not in str(mixed)
    same = mixture.replace("Cu_pv", "Cu")
    potcar.write_text(same)
    preview = call("vasp_input_bundle_compile", **args)
    assert preview["status"] == "preview", preview.get("blockers")
    assert preview["potcar_order"]["species_order"] == ["Cu", "Ni", "Cu"]
    potcar.write_text(same.removesuffix("End of Dataset\n"))
    truncated = call("vasp_input_bundle_compile", **args)
    assert truncated["status"] == "BLOCK" and "potcar_dataset_terminator_mismatch" in truncated["blockers"]
    assert not output.exists()
    reasons = {k: f"合成置换样例逐项复核 {k}" for k in preview["missing_incar_parameter_reasons"]}
    write = dict(args, write=True, project_root=str(tmp_path), parameter_reasons=reasons)
    potcar.write_text(mixture)
    assert call("vasp_input_bundle_compile", **write)["blockers"] == ["potential_mapping_mismatch"]
    assert not output.exists()
    potcar.write_text(same)
    saved = call("vasp_input_bundle_compile", **write)
    assert saved["status"] == "compiled", saved.get("blockers")
    assert (output / "POSCAR").read_bytes() == source.read_bytes()
    assert (output / "POTCAR").read_text() == same
    (output / "POTCAR").write_text(same.removesuffix("End of Dataset\n"))
    verified = call("vasp_validate_input_set", workdir=str(output))
    assert "potcar_dataset_terminator_mismatch" in verified["problems"]


def test_builder_receipt_replays_row_mapping_with_partial_flags(tmp_path, monkeypatch):
    from _mcp_test_helpers import skill_example
    from pymatgen.io.vasp.inputs import Poscar

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    parent = tmp_path / "POSCAR"
    parent.write_text(
        "slab\n1\n6 0 0\n1 6 0\n2 1 18\nCu O\n3 1\nSelective dynamics\nDirect\n"
        "0 0 .1 F F F\n.25 .25 .2 T F T\n.5 .5 .1 F T T\n.75 .75 .2 T T T\n"
    )
    doped = tmp_path / "doped.vasp"
    builder = "structure_build_dopant"
    example = skill_example("chem-vasp-real-compute-runbook", builder, case="partial_defect_source")["arguments"]
    built = call(builder, **dict(example, structure_path=str(parent), output_path=str(doped)))
    assert built["output_to_parent_indices"] == [0, 2, 1, 3]
    recommend = "vasp_recommend_task_settings"
    settings = dict(workdir=str(tmp_path), task_family="relax", periodic_boundary_flags=[True, True, False],
                    maximum_reciprocal_spacing_inv_angstrom=.35)
    source = dict(parent_path="POSCAR", builder_receipt=built["builder_receipt"])
    plan = call(recommend, defect_source=source, **settings)
    assert plan["status"] == "REVIEW", plan.get("blockers")
    mapping = plan["modeling_source"]
    assert mapping["source_indices"] == built["output_to_parent_indices"]
    assert mapping["defect"]["site_index"] == 1 and mapping["defect"]["output_index"] == 2
    assert mapping["species_order"] == ["Cu", "O"]
    args = plan["application_plan"]["preview_parameters"]
    assert args["poscar_path"] == str(doped)
    assert "sha256:" + args["expected_structure_sha256"] == source["builder_receipt"]["output_hash"]
    potcar = tmp_path / "POTCAR"
    potcar.write_text(_dataset("Cu") + _dataset("O"))
    output = tmp_path / "new"
    args.update(workdir=str(output), project_root=str(tmp_path), potcar_path=str(potcar),
                defer_potcar=False, potential_mapping={"Cu": "Cu", "O": "O"})
    compiler = "vasp_input_bundle_compile"
    preview = call(compiler, **args)
    assert preview["status"] == "preview", preview.get("blockers")
    reasons = {k: f"合成掺杂样例逐项复核 {k}" for k in preview["missing_incar_parameter_reasons"]}
    saved = call(compiler, **dict(args, write=True, parameter_reasons=reasons))
    assert saved["status"] == "compiled", saved.get("blockers")
    poscar = Poscar.from_file(output / "POSCAR", check_for_potcar=False)
    assert [list(row) for row in poscar.selective_dynamics] == [
        [False]*3, [False, True, True], [True, False, True], [True]*3,
    ]
    assert (output / "POSCAR").read_bytes() == doped.read_bytes()
    vacancy = call("structure_build_defect", structure_path=str(parent), output_path=str(tmp_path / "vac.vasp"),
                   site_index=0, defect_type="vacancy")
    vac = call(recommend, **settings, defect_source=dict(source, builder_receipt=vacancy["builder_receipt"]))
    assert vac["modeling_source"]["source_indices"] == [1, 2, 3]
    assert vac["modeling_source"]["defect"]["output_index"] is None
    changed = dict(built["builder_receipt"])
    changed["operation_parameters"] = dict(changed["operation_parameters"], site_index=2)
    stale = call(recommend, **settings, defect_source=dict(source, builder_receipt=changed))
    assert stale["blockers"] == ["defect_builder_receipt_mismatch"]
    parent.write_text(parent.read_text().replace("T F T", "T T T"))
    assert call(recommend, **settings, defect_source=source)["blockers"] == ["defect_parent_identity_changed"]
    doped.write_text(doped.read_text().replace("T F T", "F F F"))
    assert call(compiler, **args)["blockers"] == ["structure_identity_changed"]


def test_ldau_groups_preserve_repeated_symbols_and_spin_components(tmp_path):
    from _mcp_test_helpers import skill_example
    from pymatgen.io.vasp.inputs import Incar, Poscar

    request = skill_example("chem-vasp-real-compute-runbook", "vasp_input_bundle_compile",
                            case="repeated_ldau_groups")
    output = tmp_path / "relax"
    args = dict(request["arguments"], project_root=str(tmp_path), workdir=str(output))
    tags = args["incar_overrides"]
    compiler = request["tool"]
    preview = call(compiler, **args)
    assert preview["status"] == "preview", preview.get("blockers")
    settings = preview["species_settings"]
    blocks = settings["blocks"]
    assert [b["symbol"] for b in blocks] == ["Fe", "O", "Fe"]
    assert [b["atoms_1based"] for b in blocks] == [[1, 1], [2, 3], [4, 4]]
    assert [b["magmom_components_1based"] for b in blocks] == [[1, 1], [2, 3], [4, 4]]
    assert [b["LDAUU"] for b in blocks] == [4, 0, 5]
    assert [b["LDAUJ"] for b in blocks] == [0, 0, 0]
    assert [b["LDAUL"] for b in blocks] == [2, -1, 2]
    reasons = {key: f"合成输入示例复核 {key}" for key in preview["missing_incar_parameter_reasons"]}
    for tag, bad in (("LDAUU", "4 0"), ("LDAUL", "2 2*-1 2"), ("LDAUJ", "999999999*0")):
        bad_args = dict(args, incar_overrides={**tags, tag: bad}, parameter_reasons=reasons, write=True)
        blocked = call(compiler, **bad_args)
        assert blocked["blockers"] == [f"species_block_count_mismatch:{tag}"]
        assert blocked["species_blocks"] == ["Fe", "O", "Fe"]
        assert not output.exists()
    spinor = dict(tags, LNONCOLLINEAR=".TRUE.", ISPIN=1, MAGMOM="2*0 5 8*0 -5")
    del spinor["LDAUJ"]
    vector = call(compiler, **dict(args, incar_overrides=spinor))
    rows = vector["species_settings"]["blocks"]
    assert [b["magmom_components_1based"] for b in rows] == [[1, 3], [4, 9], [10, 12]]
    assert all("LDAUJ" not in b for b in rows)
    disabled = call(compiler, **dict(args, incar_overrides=dict(tags, LDAU=".FALSE.", LDAUU="4 0")))
    assert disabled["status"] == "preview" and "species_settings" not in disabled
    saved = call(compiler, **dict(args, write=True, parameter_reasons=reasons))
    assert saved["status"] == "partial" and saved["species_settings"] == settings
    assert not (output / "POTCAR").exists()
    parsed = Poscar.from_file(output / "POSCAR", check_for_potcar=False)
    assert parsed.site_symbols == ["Fe", "O", "Fe"]
    assert [list(row) for row in parsed.selective_dynamics] == [[False]*3, [False, False, True], [True]*3, [True]*3]
    native = Incar.from_file(output / "INCAR")
    assert native["MAGMOM"] == [5, 0, 0, -5] and native["LDAUU"] == [4, 0, 5]
    check = "vasp_validate_input_set"
    result = call(check, workdir=str(output), expected_poscar_sha256=saved["structure_identity"]["planned_sha256"],
                  expected_collinear_moments_mu_b=native["MAGMOM"])
    assert result["input_settings"]["species_settings"] == settings
    assert result["input_settings"]["collinear_seed_matches"]
    assert "missing_required_files" in result["problems"]
    path = output / "INCAR"
    path.write_text(path.read_text().replace("LDAUU = 4 0 5", "LDAUU = 4 0"))
    invalid = call(check, workdir=str(output))
    assert "species_block_count_mismatch:LDAUU" in invalid["problems"]
    assert "species_settings" not in invalid["input_settings"]
