"""From two relaxed endpoints to an ordered, explicit NEB path."""

import hashlib
from io import StringIO
from itertools import count

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from ase.io.vasp import read_vasp
from chem_compute_vasp.modeling import review_neb_candidate_path


def _endpoints(tmp_path):
    request = skill_example(
        "chem-vasp-real-compute-runbook",
        "vasp_neb_input_consistency_gate",
        case="relaxed_endpoints",
    )
    header = "H2Cu\n1\n10 0 0\n0 10 0\n0 0 10\nH Cu\n2 1\nSelective dynamics\n"
    for name, geometry in (
        ("initial", "Direct\n.98 0 0 T T T\n.4 .5 0 F F F\n0 .5 .5 F F F\n"),
        ("final", "Cartesian\n14 5 0 F F F\n.4 0 0 T T T\n0 5 5 F F F\n"),
    ):
        source = tmp_path / name / "CONTCAR"
        source.parent.mkdir(parents=True)
        source.write_text(header + geometry + "\n0 0 0\n0 0 0\n0 0 0\n")
        request["arguments"][name + "_poscar"] = str(source)
    return request


@pytest.mark.parametrize("reordered", [False, True])
def test_relaxed_mapped_endpoints_to_numbered_images(tmp_path, reordered):
    project = tmp_path / "project"
    request = _endpoints(project)
    ids = count(2)
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
    }
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)

        def call(payload):
            reply = call_mcp_tool(process, "chem_compute_call_tool", payload, next(ids))
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        final = project / "final" / "CONTCAR"
        if reordered:
            final.write_text(
                "CuH2\n1\n10 0 0\n0 10 0\n0 0 10\nCu H\n1 2\nSelective dynamics\n"
                "Cartesian\n0 5 5 F F F\n14 5 0 F F F\n.4 0 0 T T T\n"
            )
            args = request["arguments"]
            raw = call(dict(request, arguments={k: v for k, v in args.items() if k != "interpolation"}))
            assert "neb_endpoint_species_order_mismatch" in raw["blockers"]
            assert call(request)["blockers"] == ["neb_endpoint_mapping_species_mismatch"]
            order = args["interpolation"]
            order["final_indices_for_initial_zero_based"] = [1, 2, 0]
            assert call(request)["blockers"] == ["neb_endpoint_constraint_mismatch"]
            order["final_indices_for_initial_zero_based"] = [2, 1, 0]
        original = final.read_bytes()
        gate = call(request)
        if reordered:
            assert not gate["raw_endpoint_species_order_compatible"]
            assert gate["interpolation_species_order"] == ["H", "Cu"]
            assert "neb_final_species_blocks_remapped_for_interpolation_only" in gate["warnings"]
        assert gate["gate_status"] == "PASS", gate["blockers"]
        for name in ("initial", "final"):
            assert (
                gate[name + "_endpoint"]["source_sha256"]
                == hashlib.sha256((project / name / "CONTCAR").read_bytes()).hexdigest()
            )
        assert gate["atom_mapping_basis"] == "explicit_for_interpolation_only"
        call_args = gate["interpolation_call"]
        result = call(call_args)
        path = result["neb_path"]
        review = review_neb_candidate_path(path)
        assert review["status"] == "ok", review["blockers"]
        assert [img["image_id"] for img in review["images"]] == ["00", "01", "02", "03"]
        for image, x in zip(review["images"], [9.8, 10, 10.2, 0.4], strict=True):
            atoms = read_vasp(StringIO(image["poscar_content"]))
            assert atoms.get_chemical_symbols() == ["H", "H", "Cu"]
            assert list(atoms.constraints[0].index) == [1, 2]
            assert atoms.positions[0] == pytest.approx([x, 0, 0])
            assert atoms.positions[1] == pytest.approx([4, 5, 0])
            assert atoms.positions[2] == pytest.approx([0, 5, 5])
        # Reuse the existing project preview contract, without a restart or submission.
        prepare = skill_example(
            "chem-vasp-real-compute-runbook", "chem_compute_project_prepare", case="neb_restart"
        )
        prepare.pop("neb_restart")
        potential = project / "POTCAR.fixture"
        potential.write_text(
            "".join(
                f"TITEL = PAW_PBE {element} 01Jan2000\nVRHFIN ={element}: s1\nEnd of Dataset\n"
                for element in ("H", "Cu")
            )
        )
        prepare["input_bundle_arguments"].update(potcar_path=str(potential), potential_family="PBE")
        prepare.update(project_root=str(project), neb_path=path)
        (project / "03_计算").mkdir()
        assert prepare["execute"] is False
        plan = call_mcp_tool(process, "chem_compute_project_prepare", prepare, next(ids))
        assert plan["status"] == "planned", plan.get("blockers")
        assert plan["prepare_stages"]["neb_review"]["path_sha256"] == path["content_sha256"]
        assert not plan["execution_performed"]
        assert not list(project.rglob("POSCAR"))
        assert final.read_bytes() == original
        if reordered:
            # Different species can cross between samples. Both 01 and 02
            # have 1 A separation and each individual step is just 1 A.
            inputs = request["arguments"]
            for key, x, y in (("initial", 0.3, 0.6), ("final", 0.6, 0.3)):
                source = project / f"exchange-{key}.vasp"
                source.write_text(
                    "H Cu\n1\n10 0 0\n0 10 0\n0 0 10\nH Cu\n1 1\nDirect\n"
                    f"{x} .5 .5\n{y} .5 .5\n"
                )
                inputs[f"{key}_poscar"] = str(source)
            inputs["interpolation"]["final_indices_for_initial_zero_based"] = [0, 1]
            attempt = call(call(request)["interpolation_call"])
            assert attempt["status"] == "BLOCK"
            assert attempt["blockers"] == ["vasp.neb.linear_segment_collision"]
            finding, = attempt["geometry_review"]["findings"]
            assert finding["affected_atom_ids"] == [0, 1]
            assert finding["affected_image_ids"] == ["01", "02"]
            assert float(dict(finding["metrics"])["fraction_from_previous"]) == pytest.approx(0.5)
            prepare["neb_path"] = attempt["neb_path"]
            refused = call_mcp_tool(process, "chem_compute_project_prepare", prepare, next(ids))
            assert "neb_candidate_review_blocked:vasp.neb.linear_segment_collision" in refused["blockers"]
            assert not refused["execution_performed"] and not list(project.rglob("POSCAR"))


def test_endpoint_gate_rejects_unmapped_or_incompatible_inputs(tmp_path):
    args = _endpoints(tmp_path)["arguments"]
    gate = load_mcp_module("servers.vasp_neb_preparation").vasp_neb_input_consistency_gate
    plan = args.pop("interpolation")
    assert gate(args)["blockers"] == ["neb_endpoint_constraint_mismatch"]
    for indices, issue in [
        ([0, 0, 2], "neb_endpoint_mapping_must_be_permutation"),
        ([0, 1, 2], "neb_endpoint_constraint_mismatch"),
        ([2, 1, 0], "neb_endpoint_mapping_species_mismatch"),
    ]:
        result = gate(
            dict(args, interpolation=dict(plan, final_indices_for_initial_zero_based=indices))
        )
        assert result["blockers"] == [issue] and "interpolation_call" not in result
    other = dict(plan, periodic_boundary_flags=[False, True, True])
    assert gate(dict(args, interpolation=other))["blockers"] == [
        "neb_endpoint_fixed_coordinate_moved"
    ]
    final = tmp_path / "final/CONTCAR"
    text = final.read_text()
    final.write_text(text.replace("10 0 0", "11 0 0"))
    assert gate(dict(args, interpolation=plan))["blockers"] == ["neb_endpoint_cell_mismatch"]
    final.write_text(text.replace("14 5 0", "14.1 5 0"))
    assert gate(dict(args, interpolation=plan))["blockers"] == [
        "neb_endpoint_fixed_coordinate_moved"
    ]
    final.write_text(text.replace("14 5 0 F F F\n.4 0 0 T T T", ".4 0 0 T T T\n14 5 0 F F F"))
    old = gate(args)
    assert old["gate_status"] == "PASS" and "interpolation_call" not in old
    assert old["atom_mapping_basis"] == "raw_file_order_only"
