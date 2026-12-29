"""Restart evidence and native spectral edge cases at the VASP project boundary."""

import base64
import hashlib
import json

import pytest
import test_project_execution_flow as project_cases
import test_project_vasp_science_source as science_cases
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from test_project_usability import scientific_source

project = project_cases.project
science_source_case = science_cases.science_source_case


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_static_assessment_revalidates_uncollected_mesh_input(science_source_case, monkeypatch):
    import project_tasks

    case = science_source_case
    (case.original / "INCAR").write_text("IBRION=-1\nNSW=0\nEDIFF=1E-6\n")
    mesh = case.original / "KPOINTS"
    content = "Automatic mesh\n0\nGamma\n3 3 3\n0 0 0\n"
    mesh.write_text(content)
    case.payloads["OUTCAR"] = (
        b"NSW = 0 number of steps for IOM\nIBRION = -1 ionic relax\n"
        + case.payloads["OUTCAR"].replace(b"0.1 0 0 .04", b"0 0 0 .04")
    )
    case.payloads["CONTCAR"] = case.original_geometry
    case.payloads["OSZICAR"] = b"DAV: 1 -11 1e-8 -1e-9\n1 F= -11 E0= -10.5\n"
    project_tasks.save_task_event(
        case.arguments, action="submit_intent", result={"status": "submitted", "job_id": "123"}
    )
    science_cases._collect(case, monkeypatch)
    request = {key: case.arguments[key] for key in ("project_root", "task_id")}
    request.update(stage="static", execute=True)
    assessed = science_cases._public(case, "vasp_assess", request)
    assert assessed["status"] == "accepted"
    assert assessed["electronic"]["oszicar_sha256"] == hashlib.sha256(case.payloads["OSZICAR"]).hexdigest()
    mesh.write_text(content.replace("3 3 3", "1 1 1"))
    result = science_cases._public(case, "vasp_assess", request)
    assert result["status"] == "blocked"
    assert "upstream_input_identity_changed:KPOINTS" in json.dumps(result)
    mesh.write_text(content)
    assert science_cases._public(case, "vasp_assess", request)["scientific_qualification_passed"]


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
@pytest.mark.parametrize("consistent", [True, False])
def test_split_relaxation_checks_only_its_bound_terminal_log(science_source_case, monkeypatch, consistent):
    case = science_source_case
    case.collected_directory = case.original.parent / "collected"
    log = b"DAV: 1 -11 1e-8 -1e-9\n1 F= -11 E0= -10.5\n"
    case.payloads["OSZICAR"] = log if consistent else log.replace(b"-10.5", b"-20.5")
    (case.original / "OSZICAR").write_bytes(log.replace(b"-11", b"-999"))
    science_cases._collect(case, monkeypatch)
    request = {key: case.arguments[key] for key in ("project_root", "task_id")}
    result = science_cases._public(case, "vasp_assess", request)
    assert result["source_dir"] != result["input_dir"]
    assert result["electronic"].get("oszicar_sha256") == hashlib.sha256(case.payloads["OSZICAR"]).hexdigest()
    if not consistent:
        assert not result["scientific_qualification_passed"]
        assert "oszicar_outcar_sigma0_mismatch" in result["blockers"]
        return
    assert result["status"] == "accepted"
    mesh = case.original / "KPOINTS"
    original = mesh.read_bytes()
    mesh.write_bytes(b"changed\n")
    rejected = science_cases._public(case, "vasp_assess", request)
    assert "upstream_input_identity_changed:KPOINTS" in rejected["blockers"]
    mesh.write_bytes(original)
    assert science_cases._public(case, "vasp_assess", request)["status"] == "accepted"


@pytest.mark.parametrize("science_source_case", [("assist", "full")], indirect=True)
def test_uncollected_log_cannot_override_bound_outputs(science_source_case, monkeypatch):
    case = science_source_case
    science_cases._collect(case, monkeypatch)
    (case.collected_directory / "OSZICAR").write_bytes(b"1 F= -433 E0= -999\n")
    request = {key: case.arguments[key] for key in ("project_root", "task_id")}
    result = science_cases._public(case, "vasp_assess", request)
    assert result["status"] == "accepted" and "oszicar_sha256" not in result["electronic"]
    assert "OSZICAR" not in result["terminal_energy_review"]["records"]


def test_static_diagnosis_cannot_use_structural_marker_or_an_old_relaxation(tmp_path):
    diagnose = load_mcp_module("servers.vasp_convergence").vasp_diagnose_convergence
    (tmp_path / "INCAR").write_text("NSW=0\nIBRION=-1\nEDIFF=1e-6\n")
    outcar = tmp_path / "OUTCAR"
    oszicar = tmp_path / "OSZICAR"
    footer = "free energy TOTEN = -1 eV\nreached required accuracy\nGeneral timing and accounting informations\n"
    ionic = "1 F= -1 E0= -1\n"
    electronic = "DAV: 1 -1 1e-8 -1e-9\n"
    outcar.write_text(footer)
    oszicar.write_text(ionic)

    def check():
        return diagnose({"task_type": "static", "workdir": str(tmp_path)})["convergence"]

    assert check()["status"] == "unknown"
    oszicar.write_text(electronic.replace("1e-8", "1e-3") + ionic)
    assert check()["status"] != "converged"
    oszicar.write_text(electronic + ionic)
    outcar.write_text("NSW = 5 number of steps for IOM\nIBRION = 2 ionic relax\n" + footer)
    assert "static_outcar_setting_mismatch:NSW" in check()["evidence"]["blockers"]
    outcar.write_text(footer)
    oszicar.write_text((electronic + ionic) * 2)
    assert "static_oszicar_step_count_mismatch" in check()["evidence"]["blockers"]
    oszicar.write_text(electronic + ionic)
    assert check()["status"] == "converged" and check()["mode"] == "electronic_only"


def test_static_family_reuses_full_scan_and_requires_electronic_evidence(tmp_path, monkeypatch):
    from pathlib import Path

    from _mcp_test_helpers import write_minimal_vasp_input_set

    family = load_mcp_module("servers.vasp_family_checks").vasp_task_family_check
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("NSW=0\nIBRION=-1\nEDIFF=1e-6\nENCUT=400\nISMEAR=0\nSIGMA=0.05\n")
    (tmp_path / "CONTCAR").write_bytes((tmp_path / "POSCAR").read_bytes())
    (tmp_path / "KPOINTS").write_text("mesh\n0\nGamma\n3 3 3\n0 0 0\n")
    log = tmp_path / "OUTCAR"
    log.write_text(
        "generate k-points for: 3 3 3\nIteration 1( 1)\nEDIFF is reached\n"
        "free energy TOTEN = -1.0 eV\nGeneral timing and accounting informations\n"
    )
    oszicar = tmp_path / "OSZICAR"
    lines = "DAV: 1 -1 1e-8 2e-8\n1 F= -1 E0= -1\n"
    original = Path.open
    scans = []

    def tracked(path, *args, **kwargs):
        if path == log:
            scans.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked)

    def check():
        return family({"task_family": "static", "workdir": str(tmp_path), "mode": "acceptance"})

    oszicar.write_text(lines)
    assert check()["blockers"] == []
    assert scans == [log]
    for wrong in (lines.replace("1e-8", "1e-4"), "1 F= -1 E0= -1\n"):
        oszicar.write_text(wrong)
        assert "static_electronic_convergence_unverified" in check()["blockers"]
    oszicar.write_text(lines)
    (tmp_path / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
    assert "outcar_kpoints_mismatch" in check()["blockers"]


def test_static_crosscheck_has_no_ionic_stop_and_checks_mobile_coordinates(tmp_path):
    parser = load_mcp_module("servers.vasp_convergence").vasp_parse_vasprun
    body = "H\n1\n2 0 0\n0 2 0\n0 0 2\nH\n1\nSelective dynamics\nDirect\n"
    (tmp_path / "POSCAR").write_text(body + "1 0 0 T F F\n")
    (tmp_path / "CONTCAR").write_text(body + "0 0 0 T F F\n")
    (tmp_path / "OSZICAR").write_text("DAV: 1 -1 0 0\n1 F= -1 E0= -1\n")
    log = tmp_path / "OUTCAR"
    log.write_text(
        "vasp.6.4\nNIONS=1\nNSW = 0 number of steps for IOM\nIBRION = -1 ionic relax\n"
        "Iteration 1( 1)\nEDIFF is reached\nPOSITION TOTAL-FORCE\n---\n0 0 0 .3 .5 0\n---\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM\nfree energy TOTEN = -1 eV\n"
        "General timing and accounting informations\n"
    )
    xml = tmp_path / "vasprun.xml"

    def read(ediffg):
        xml.write_text(
            '<modeling><parameters><i name="NSW">0</i><i name="IBRION">-1</i>'
            f'<i name="EDIFFG">{ediffg}</i></parameters>'
            '<atominfo><array name="atoms"><set><rc><c>H</c><c>1</c></rc></set></array></atominfo>'
            '<calculation><scstep/><energy><i name="e_fr_energy">-1</i></energy>'
            '<structure><crystal><varray name="basis"><v>2 0 0</v><v>0 2 0</v><v>0 0 2</v></varray>'
            '</crystal><varray name="positions"><v>0 0 0</v></varray></structure>'
            '<varray name="forces"><v>.3 .5 0</v></varray></calculation></modeling>'
        )
        return parser({"path": str(xml), "compare_local_outputs": True})["output_crosscheck"]

    for ediffg in (-.02, 0, .01):
        review = read(ediffg)
        assert review["status"] == "consistent", review["issues"]
        assert review["ionic_stop_review"] == {"criterion": "not_applicable_static"}
        assert review["final_electronic_review"]["status"] == "converged"
        assert review["active_max_force_ev_per_ang"] == pytest.approx(.3)
    (tmp_path / "POSCAR").write_text(body + ".1 0 0 T F F\n")
    changed = read(.01)
    assert "static_input_geometry_mismatch" in changed["issues"]
    assert changed["final_electronic_review"]["status"] == "unverified"
    (tmp_path / "POSCAR").write_text(body + "0 0 0 T F F\n")
    log.write_text(log.read_text().replace("IBRION = -1", "IBRION = 2"))
    assert "xml_outcar_setting_mismatch:IBRION" in read(-.01)["issues"]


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


def test_collected_spectrum_rejects_mixed_revisions_through_stdio(tmp_path):
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_dos_band",
                            case="collected_static_spectrum")
    header = "header\n" * 5
    eigen = tmp_path / "EIGENVAL"
    table = header + "2 1 2\n0 0 0 1\n1 -1 2\n2 2 0\n"
    eigen.write_text(table)
    dos = tmp_path / "DOSCAR"
    dos.write_text(header + "2 -2 2 0.5 1\n-1 1 1\n1 2 2\n")
    (tmp_path / "PROCAR").write_text("unrelated calculation\n")
    (tmp_path / "BAND_CENTER").write_text("# Average\n1 2 3\n")
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (dos, eigen)}
    request["arguments"].update(workdir=str(tmp_path), source_sha256=hashes)
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        schema = call_mcp_tool(proc, "chem_compute_list_tools", {
            "server": "vasp", "tool": request["tool"], "detail": "input",
        }, 2)["tools"][0]["inputSchema"]
        validate(request["arguments"], schema)

        def read(number):
            return call_mcp_tool(proc, "chem_compute_call_tool", request, number)["result"]

        good = read(3)
        assert good["source_sha256"] == hashes
        assert good["band_gap"] == 3 and good["fermi_energy"] == .5
        assert good["sources"]["PROCAR"] is None and "band_centers" not in good
        assert good["can_promote_to_success"] is False
        eigen.write_text(table.replace("-1", "-2"))
        stale = read(4)
        assert stale["status"] == "blocked"
        assert stale["parser_blockers"] == ["source_hash_mismatch:EIGENVAL"]
        assert "band_gap" not in stale and "fermi_energy" not in stale
        eigen.write_text(table)
        assert read(5)["band_gap"] == 3
        dos.rename(tmp_path / "saved")
        dos.symlink_to(tmp_path / "saved")
        assert read(6)["parser_blockers"] == ["source_symlink:DOSCAR"]
        dos.unlink()
        assert read(7)["status"] == "blocked"
        (tmp_path / "saved").rename(dos)
        eigen.write_text(table[:-4])
        hashes["EIGENVAL"] = hashlib.sha256(eigen.read_bytes()).hexdigest()
        partial = read(8)
        assert partial["status"] == "partial"
        assert partial["band_gap"] is None and partial["fermi_energy"] == .5


def test_bound_spectrum_detects_replacement_while_reading(tmp_path, monkeypatch):
    route = load_mcp_module("servers.vasp_output_routes")
    args = {"workdir": str(tmp_path)}
    assert route.vasp_parse_dos_band(args)["status"] == "unavailable"
    hashes = {}
    for name in ("DOSCAR", "EIGENVAL"):
        (tmp_path / name).write_text("header\n")
        hashes[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    original = route.parse_eigenval

    def replace(*a, **kw):
        (tmp_path / "DOSCAR").write_text("different\n")
        return original(*a, **kw)

    monkeypatch.setattr(route, "parse_eigenval", replace)
    result = route.vasp_parse_dos_band(dict(args, source_sha256=hashes))
    assert result["status"] == "blocked"
    assert "source_changed_during_read" in result["parser_blockers"]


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
