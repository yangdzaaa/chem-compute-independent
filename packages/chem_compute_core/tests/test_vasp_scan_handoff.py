"""Replay a mesh/cutoff series through the catalog and real local compiler."""

import hashlib
import json
from pathlib import Path

from _mcp_router_helpers import load_chem_mcp_server
from _mcp_test_helpers import skill_example
from jsonschema import validate
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

POSCAR = (
    "scan\n1\n4 0 0\n0 19 0\n1 0 5\nCu O\n2 1\nSelective dynamics\nDirect\n"
    ".5 .5 .5 F F F\n.2 .6 .2 T F T\n.4 .7 .4 T T T\n"
)
CHECK = "vasp_task_family_check"
COMPILE = "vasp_input_bundle_compile"


def call(tool, args):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**request, "arguments": args, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_poscar_mesh_series_is_directly_compilable(tmp_path):
    plans = load_chem_mcp_server().chem_compute_list_tools(
        {"server": "vasp", "detail": "index", "query": "收敛测试 K点"}
    )
    assert CHECK in {r["name"] for r in plans["tools"]}
    source = tmp_path / "POSCAR"
    source.write_text(POSCAR)
    args = skill_example("chem-vasp-real-compute-runbook", CHECK, case="local_mesh_scan")["arguments"]
    args["workdir"] = str(tmp_path)
    result = call(CHECK, args)
    assert result["status"] == "ok", result
    receipt = result["structure_source"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert receipt["expected_structure_sha256"] == digest
    assert receipt["fixed_atoms"] == receipt["partial_atoms"] == 1
    assert "poscar_content" not in json.dumps(result)
    assert [p["key"] for p in result["points"]] == ["point-000", "point-001", "point-002"]
    requests = [p["input_bundle_arguments"] for p in result["points"]]
    for n, req in enumerate(requests):
        assert req["workdir"] == str(tmp_path / f"point-{n:03d}")
        assert req["kpoints"] == [3+n, 1, 3+n]
        assert req["expected_structure_sha256"] == digest
        assert req["periodic_boundary_flags"] == [True, False, True]
    req = requests[1]
    preview = call(COMPILE, req)
    assert preview["status"] == "preview", preview
    assert list(tmp_path.iterdir()) == [source]
    reasons = {name: f"合成网格系列静态计算复核 {name}" for name in preview["missing_incar_parameter_reasons"]}
    saved = call(COMPILE, dict(req, parameter_reasons=reasons, write=True, project_root=str(tmp_path)))
    assert saved["status"] == "partial", saved
    directory = Path(req["workdir"])
    assert (directory / "POSCAR").read_text() == POSCAR
    poscar = Poscar.from_file(directory / "POSCAR", check_for_potcar=False)
    assert [site.specie.symbol for site in poscar.structure] == ["Cu", "Cu", "O"]
    assert [list(row) for row in poscar.selective_dynamics] == [[False]*3, [True, False, True], [True]*3]
    incar = Incar.from_file(directory / "INCAR")
    assert (incar["ENCUT"], incar["ISMEAR"], incar["SIGMA"]) == (480, 0, .05)
    assert (incar["NSW"], incar["IBRION"]) == (0, -1)
    assert list(Kpoints.from_file(directory / "KPOINTS").kpts[0]) == [4, 1, 4]
    args["modeling_request"]["expected_structure_sha256"] = digest
    readback = call(CHECK, dict(args, mode="acceptance"))
    assert readback["status"] == "needs_attention" and len(readback["retry_points"]) == 3
    assert [p["input_bundle_arguments"] for p in readback["points"]] == requests
    source.write_text(POSCAR.replace("T F T", "F T T"))
    assert call(COMPILE, requests[2])["blockers"] == ["structure_identity_changed"]
    assert call(CHECK, dict(args, mode="acceptance"))["blockers"] == ["structure_identity_changed"]


def test_cutoff_cross_scan_pins_common_tags_and_order(tmp_path):
    source = tmp_path / "input.vasp"
    source.write_text(POSCAR)
    args = skill_example("chem-vasp-real-compute-runbook", CHECK, case="local_mesh_scan")["arguments"]
    args["workdir"] = str(tmp_path)
    model = args["modeling_request"]
    params = args["analysis_parameters"]
    model.update(request_id="cross", structure_path=source.name, axis="encut_kpoints",
                 periodic_boundary_flags=[True]*3, values={"encut": [400, 500], "kpoints": [[3]*3, [5]*3]})
    params.update(expected_settings={"scheme": "Monkhorst", "ISPIN": 1}, interaction_tolerance_ev_per_atom=.002)
    result = call(CHECK, args)
    assert result["status"] == "ok", result
    scans = [p["input_bundle_arguments"] for p in result["points"]]
    assert [(s["incar_overrides"]["ENCUT"], s["kpoints"]) for s in scans] == [
        (400, [3]*3), (400, [5]*3), (500, [3]*3), (500, [5]*3)
    ]
    assert all(s["incar_overrides"]["ISPIN"] == 1 for s in scans)
    assert call(COMPILE, scans[-1])["status"] == "preview"
    model.update(axis="encut", values=[400, 450, 500])
    del params["interaction_tolerance_ev_per_atom"]
    assert call(CHECK, args)["blockers"] == ["convergence_encut_requires_expected_settings_mesh"]
    params["expected_settings"]["mesh"] = [4, 4, 4]
    cutoff = call(CHECK, args)
    assert all(p["input_bundle_arguments"]["kpoints"] == [4]*3 for p in cutoff["points"])
    assert len(cutoff["points"]) == 3
    model.update(selective_dynamics_flags=[[True]*3]*3)
    assert call(CHECK, args)["blockers"] == ["structure_path_requires_single_fixed_geometry_scan"]


def test_collected_local_scan_matches_snapshot_and_isolates_wrong_mask(tmp_path):
    from chem_compute_vasp.modeling.specialized import build_specialized_series
    from packages.chem_compute_campaign.tests.test_specialized_vasp_workflow import (
        inputs_for,
        write_outputs,
    )

    inputs = inputs_for(tmp_path, "convergence")
    request, params = inputs["modeling_request"], inputs["analysis_parameters"]
    request.update(selective_dynamics_flags=[[True]*3, [True, False, False]])
    params.update(expected_settings={"mesh": [1]*3})
    series = build_specialized_series("convergence", request, params)
    for entry in series:
        directory = tmp_path / entry["key"]
        write_outputs(directory, entry)
        (directory / "INCAR").write_text(f"ENCUT={entry['metadata']['value']}\n")
        (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    source = tmp_path / "POSCAR"
    source.write_text(series[0]["poscar"])
    args = dict(workdir=str(tmp_path), task_family="convergence", mode="acceptance", backend="local",
                modeling_request=request, analysis_parameters=params)
    old = call(CHECK, args)
    assert old["status"] == "ok", old
    args["modeling_request"] = dict(axis="encut", values=request["values"], structure_path="POSCAR",
                                    periodic_boundary_flags=[True]*3)
    local = call(CHECK, args)
    # The snapshot digest includes structure_id ("si-series" vs the file-derived ID).
    for report in (local, old):
        assert report["status"] == "ok", report["blockers"]
        selected = next(p for p in report["points"] if p["key"] == report["details"]["selected_key"])
        assert report["details"].pop("selected_structure_sha256") == selected["structure_sha256"]
    assert local["details"] == old["details"]
    assert local["ready_points"] == old["ready_points"] == ["point-000", "point-001", "point-002"]
    assert [r["energy_ev"] for r in local["points"]] == [r["energy_ev"] for r in old["points"]]
    bad = tmp_path / "point-002" / "CONTCAR"
    bad.write_text(bad.read_text().replace("T   F   F", "F   T   F"))
    retry = call(CHECK, args)
    assert retry["retry_points"] == ["point-002"]
    assert retry["points"][2]["blocker"] == "specialized_output_constraint_mismatch"
    preview = retry["points"][2]["input_bundle_arguments"]
    assert preview["incar_overrides"]["ENCUT"] == 600
    assert preview["poscar_path"] == str(source) and preview["write"] is False
