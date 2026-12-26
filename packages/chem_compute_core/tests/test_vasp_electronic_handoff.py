"""Restart evidence and native spectral edge cases at the VASP project boundary."""

import base64
import hashlib
import json

import pytest
import test_project_execution_flow as project_cases
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from test_project_usability import scientific_source

project = project_cases.project


def test_restart_plan_identifies_empty_checkpoints_and_checks_frozen_atoms(tmp_path):
    from _mcp_test_helpers import write_minimal_vasp_input_set

    recovery = load_mcp_module("servers.vasp_recovery")
    write_minimal_vasp_input_set(tmp_path)
    structure = "Si\n1\n5 0 0\n0 5 0\n0 0 5\nSi\n2\nSelective dynamics\nDirect\n0 0 0 F F F\n0.25 0.25 0.25 T F F\n"
    (tmp_path / "POSCAR").write_text(structure)
    (tmp_path / "CONTCAR").write_text(structure)
    (tmp_path / "INCAR").write_text("NSW=20\nIBRION=2\nISIF=2\n")
    (tmp_path / "WAVECAR").touch()
    (tmp_path / "CHGCAR").touch()
    args = dict(workdir=str(tmp_path), task_family="relax")
    plan = recovery.vasp_restart_plan(args)
    assert plan["restart_mode"] == "geometry_only"
    assert any("empty" in reason for reason in plan["recommendations"])
    assert not any("are missing" in reason for reason in plan["recommendations"])
    assert plan["recovery_evidence"]["electronic_checkpoints"]["WAVECAR"] == {
        "status": "do_not_reuse", "reason": "checkpoint_empty",
    }
    remote = recovery.inspect_checkpoints(
        tmp_path, {}, True, {"CHGCAR": {"exists": True, "size": 0}},
    )
    assert remote["CHGCAR"]["reason"] == "checkpoint_empty"
    for modified in (structure.replace("0 0 0 F", "0 0 0.1 F"), structure.replace("5 0 0", "5 1 0")):
        (tmp_path / "CONTCAR").write_text(modified)
        reject = recovery.vasp_restart_plan(args)
        assert not reject["restart_eligible"]
        assert "CONTCAR" not in reject["copy_files"]
    (tmp_path / "INCAR").write_text("NSW=20\nIBRION=2\nISIF=3\n")
    assert recovery.vasp_restart_plan(args)["restart_eligible"]


def test_periodic_pair_distances_agree_with_ase_for_skew_cells():
    from itertools import combinations

    import numpy as np
    from ase.geometry import find_mic
    min_distance = load_mcp_module("servers.vasp_audit_utils").min_distance
    rng = np.random.default_rng(26)
    left, right = np.asarray(list(combinations(range(10), 2))).T
    for lattice in (
        [[8, 0, 0], [0, 6, 0], [0, 0, 20]],
        [[8, 0, 0], [3, 4.8, 3.6], [2, -12, 16]],
        [[2, 0, 0], [24, 0.5, 0], [-28, 20, 2]],
    ):
        for _ in range(5):
            xyz = rng.uniform(-5, 5, (10, 3)) @ lattice
            _, reference = find_mic(xyz[left] - xyz[right], lattice)
            assert min_distance(lattice, xyz.tolist()) == pytest.approx(min(reference))
    assert min_distance(lattice, [[0, 0, 0], [2, 0, 0]]) == pytest.approx(0)
    assert min_distance(lattice, [[0, 0, 0], [1, 0, 0]]) == pytest.approx(1)
    assert min_distance(lattice, [[0, 0, 0]]) is None


def test_vasp_slab_audit_uses_normal_and_periodic_pair_images(tmp_path):
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_validate_input_set",
                            case="skew_slab")
    request["arguments"]["workdir"] = str(tmp_path)
    cell = "Cu O C\n1\n8 0 0\n3 4.8 3.6\n2 -12 16\n"
    bridge = (
        "Cu O C\n3 2 1\nSelective dynamics\nCartesian\n"
        "1 -1.2 1.6 F F F\n1 -2.4 3.2 T T T\n7 -2.4 3.2 T T T\n"
        "7 -1.2 1.6 F F F\n0 -4.164 5.552 T T T\n0 -3.48 4.64 T T T\n"
    )
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        query = dict(server="vasp", tool=request["tool"], detail="input")
        schema = call_mcp_tool(proc, "chem_compute_list_tools", query, 2)["tools"][0]["inputSchema"]
        validate(request["arguments"], schema)

        def measure(geometry, index):
            (tmp_path / "POSCAR").write_text(cell + geometry)
            result = call_mcp_tool(proc, "chem_compute_call_tool", request, index)["result"]
            assert "missing_required_files" in result["problems"]
            return result["structure"]

        measured = measure(bridge, 3)
        assert measured["vacuum_thickness"] == pytest.approx(15.06)
        assert measured["z_span"] == pytest.approx(3.952)
        assert measured["min_distance"] == pytest.approx(1.14)
        wrapped = measure("Cu\n2\nDirect\n0 0 .99\n0 0 .01\n", 4)
        assert wrapped["vacuum_thickness"] == pytest.approx(19.6)
        assert wrapped["min_distance"] == pytest.approx(0.02 * 404**0.5)


@pytest.mark.parametrize("changed", ["INCAR", "POSCAR", "KPOINTS", "POTCAR", "CONTCAR", "CHGCAR", None])
def test_electronic_restart_compares_recorded_parent_before_staging(project, monkeypatch, changed):
    import project_vasp
    from servers import vasp

    _, args, _ = project
    args, folder = scientific_source(args)
    names = project_vasp.INPUTS
    hashes = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in (*names, "CONTCAR")}
    hashes["CHGCAR"] = "c" * 64
    snapshot = {
        "status": "ok", "snapshot_workdir": str(folder),
        "remote": {"files": [{"name": name, "sha256": hashes[name]} for name in names]},
    }
    monkeypatch.setattr(vasp, "vasp_validate_input_set", lambda _: snapshot)
    if changed:
        hashes[changed] = "d" * 64
    record = {
        "task_id": args["task_id"], "scheduler_terminal_confirmed": True,
        "input_identity": {n: {"sha256": hashes[n]} for n in names},
        "output_identity": {n: {"sha256": "sha256:" + hashes[n]} for n in ("CONTCAR", "CHGCAR")},
    }
    seen = []

    def execute(**kwargs):
        tool = kwargs["tool_id"]
        seen.append(tool)
        if tool == "read_contcar":
            stdout = base64.b64encode((folder / "CONTCAR").read_bytes()).decode()
        else:
            assert tool == "checkpoint_integrity"
            stdout = json.dumps({"CHGCAR": {
                "sha256": "c" * 64, "cell": [10, 0, 0, 0, 10, 0, 0, 0, 10],
                "atom_counts": [1], "symbols": ["H"], "density_grids": 1,
            }})
        return {"status": "completed", "stdout": stdout}

    example = skill_example("chem-vasp-real-compute-runbook", "chem_compute_project_recover",
                            case="electronic_preview")
    request = dict(example, **args, electronic_restart_mode="charge")
    result = project_vasp.recover_remote_geometry(request, args, record, execute)
    if changed:
        assert result["status"] == "blocked"
        assert result["blockers"] == ["restart_parent_identity_mismatch:" + changed]
        if changed != "CHGCAR":
            assert "checkpoint_integrity" not in seen
    else:
        assert result["status"] == "planned"
        assert result["restart_identity"]["CHGCAR"]["sha256"] == hashes["CHGCAR"]
    assert result["submission_performed"] is False


def test_restart_staging_cannot_accept_two_missing_hashes(project):
    import project_vasp

    _, args, _ = project
    with pytest.raises(ValueError, match="verified_checkpoint_identity_required"):
        project_vasp.stage_remote_inputs({
            **args, "remote_input_sources": {"CHGCAR": args["remote_workdir"] + "/CHGCAR"},
            "restart_identity": {"CHGCAR": {}},
        }, None)


def test_same_spin_spectrum_and_restart_suffix_through_stdio(tmp_path):
    skill = "chem-vasp-real-compute-runbook"
    native = skill_example(skill, "vasp_parse_dos_band", case="static_eigenvalues")
    progress = skill_example(skill, "vasp_parse_outcar_summary", case="local_progress")
    diagnose = skill_example(skill, "vasp_diagnose_convergence", case="tilted_relax")
    diagnose["arguments"]["workdir"] = str(tmp_path)
    native["arguments"]["workdir"] = str(tmp_path)
    log = tmp_path / "OUTCAR"
    progress["arguments"]["path"] = str(log)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        assert "vasp" in call_mcp_tool(proc, "chem_compute_list_servers", {}, 2)["servers"]
        query = dict(server="vasp", detail="input", tools=[native["tool"], progress["tool"], diagnose["tool"]])
        catalog = call_mcp_tool(proc, "chem_compute_list_tools", query, 3)
        schemas = {entry["name"]: entry["inputSchema"] for entry in catalog["tools"]}

        def read(request, number):
            validate(request["arguments"], schemas[request["tool"]])
            return call_mcp_tool(proc, "chem_compute_call_tool", request, number)["result"]

        eigen = tmp_path / "EIGENVAL"
        table = "1 1 1 2\n" + "header\n" * 4 + "1 1 1\n0 0 0 1\n1 -1 2 1 0\n"
        eigen.write_text(table)
        spectrum = read(native, 4)
        assert spectrum["band_gap"] is None and spectrum["fundamental_band_gap"] == 3
        eigen.write_text(table[:-3])
        assert read(native, 5)["parser_blockers"] == ["eigenval_band_table_incomplete"]
        (tmp_path / "POSCAR").write_text("H\n1\n5 0 0\n0 5 0\n0 0 5\nH\n1\nDirect\n0 0 0\n")
        header = "vasp.6.2.1\nIteration 1( 1)\n"
        frame = "TOTAL-FORCE\n---\n0 0 0 0 0 0.01\n"
        log.write_text(header + frame + "---\n")
        assert read(progress, 6)["active_max_force_ev_per_ang"] == 0.01
        with log.open("a") as stream:
            stream.write(header + frame + "reached required accuracy\n")
        current = read(progress, 7)
        assert current["latest_force_block_complete"] is False
        assert current["active_max_force_ev_per_ang"] is None
        with log.open("a") as stream:
            stream.write("Iteration 2( 1)\n" + frame + "---\n")
        assert read(progress, 8)["active_max_force_ev_per_ang"] == 0.01
        structure = "H\n1\n5 0 0\n0 5 0\n0 0 5\nH\n1\nSelective dynamics\nDirect\n0 0 0 T F F\n"
        for name in ("POSCAR", "CONTCAR"):
            (tmp_path / name).write_text(structure)
        (tmp_path / "INCAR").write_text("ISIF=3\nIBRION=2\nNSW=5\nEDIFFG=-0.02\nEDIFF=1E-6\n")
        footer = "reached required accuracy\nGeneral timing and accounting informations\n"
        closed = header + "aborting loop because EDIFF is reached\n" + frame + "---\n" + footer
        log.write_text(closed)
        diagnosis = read(diagnose, 9)
        assert diagnosis["convergence"]["status"] == "unknown"
        assert diagnosis["outcar_summary"]["active_max_force_ev_per_ang"] is None
        assert read(progress, 12)["active_max_force_ev_per_ang"] is None
        (tmp_path / "INCAR").write_text("ISIF=2\n")
        assert read(progress, 13)["active_max_force_ev_per_ang"] == 0
        (tmp_path / "INCAR").write_text("ISIF=3\n")
        assert read(progress, 14)["active_max_force_ev_per_ang"] is None
        log.write_text("ISIF = 3\n" + closed.replace("vasp.6.2.1\n", ""))
        assert read(progress, 10)["active_max_force_ev_per_ang"] is None
        cell = "direct lattice vectors  reciprocal lattice vectors\n5 0 0\n0 5 0\n0 0 5\n"
        log.write_text(closed.replace("TOTAL-FORCE", cell + "TOTAL-FORCE"))
        assert read(diagnose, 11)["convergence"]["status"] == "converged"
