"""Keep numerical markers readable when the submitted method is in dispute."""

import hashlib

from _mcp_router_helpers import load_mcp_module


def test_static_diagnosis_preserves_the_scan_and_rejects_mixed_inputs(tmp_path):
    diagnose = load_mcp_module("servers.vasp_convergence").vasp_diagnose_convergence
    running = load_mcp_module("servers.vasp_compute_audit").vasp_running_family_status
    (tmp_path / "OSZICAR").write_text("DAV: 1 -1 1e-8 -1e-9\n1 F= -1 E0= -1\n")
    log = tmp_path / "OUTCAR"
    log.write_text(
        "vasp.6.2.1\n INCAR:\n MAGMOM=1 -1\n\n ENCUT = 360.0 eV\n ISPIN = 2\n"
        "free energy TOTEN = -1 eV\nGeneral timing and accounting informations\n"
    )
    tags = "NSW=0; IBRION=-1; EDIFF=1e-6; ENCUT=360; ISPIN=2; MAGMOM=1 -1\n"
    path = tmp_path / "INCAR"
    path.write_text(tags.replace("360", "750"))
    request = {"workdir": str(tmp_path), "task_type": "static"}
    blocks = []
    result = diagnose(request, observe_outcar=blocks.append)
    assert "".join(blocks) == log.read_text()
    assert result["failure_class"] == "output_alignment_unverified"
    assert result["convergence"]["status"] == "unknown"
    assert result["convergence"]["before_method_check"]["status"] == "converged"
    assert result["method_check"]["conflicts"] == [{
        "source": "outcar.parameters", "tag": "ENCUT", "reference": "INCAR",
        "declared": "750", "observed": "360.0",
    }]
    report = running(tmp_path, "static", {})
    assert "effective_setting_mismatch:ENCUT" in report["blockers"]
    assert report["status"] == "blocked"
    path.write_text(tags)
    repaired = diagnose(request)
    assert repaired["convergence"]["status"] == "converged"
    assert repaired["method_check"]["echo_only"] == ["MAGMOM"]
    assert repaired["outcar_summary"]["source_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()


def test_xml_crosscheck_exposes_parameter_mismatch_without_hiding_frame(tmp_path):
    parse = load_mcp_module("servers.vasp_convergence").vasp_parse_vasprun
    xml = tmp_path / "vasprun.xml"
    xml.write_text(
        '<modeling><parameters><i name="ENMAX">360.00000000</i><i name="ISPIN">2</i></parameters>'
        '<calculation><energy><i name="e_fr_energy">-1</i></energy></calculation></modeling>'
    )
    (tmp_path / "OUTCAR").write_text("vasp.6.2.1\nENCUT=360\nISPIN=2\n")
    incar = tmp_path / "INCAR"
    incar.write_text("ENCUT=360\nISPIN=1\n")
    args = {"path": str(xml), "ionic_steps": [1], "compare_local_outputs": True, "max_bytes": 128}
    result = parse(args)
    assert result["last_complete_ionic_frame"]["step"] == 1
    check = result["output_crosscheck"]
    assert check["source_sha256"]["INCAR"] == hashlib.sha256(incar.read_bytes()).hexdigest()
    assert "method_setting_mismatch:ISPIN" in check["issues"]
    assert check["method_check"]["checked"] == ["ENCUT"]
    incar.write_text("ENCUT=3.60D2\nISPIN=2\n")
    check = parse(args)["output_crosscheck"]
    assert check["method_check"]["status"] == "matched"
    # No complete force table, matching settings alone are insufficient.
    assert check["status"] == "attention"


def test_fortran_exponent_cannot_bypass_the_force_threshold():
    classify = load_mcp_module("servers.vasp_convergence").classify_vasp_convergence
    raw = {
        "completed": True, "reached_required_accuracy": True, "ionic_stop": {
            "final_accuracy": True, "final_force_seen": True,
        },
        "latest_force_block_complete": True, "active_max_force_ev_per_ang": .06,
        "electronic_cycles": {"last_cycle_converged": True, "cycles": 1},
    }
    for value in ("-5D-2", "-0.05"):
        result = classify(task_type="relax", incar={"EDIFFG": value, "EDIFF": "1d-6"},
                          oszicar_summary={}, outcar_summary=raw)
        assert result["thresholds"] == {"EDIFFG": -.05, "EDIFF": 1e-6}
        assert result["status"] == "not_converged"
        assert "active_force_not_converged" in result["evidence"]["blockers"]


def _frame_pair(tmp_path):
    content = (
        '<modeling><parameters><i name="IBRION">2</i><i name="EDIFFG">-.02</i></parameters>'
        '<atominfo><array name="atoms"><set><rc><c>Si</c><c>1</c></rc></set></array></atominfo>'
        '<calculation><scstep/><energy><i name="e_fr_energy">-1</i></energy>'
        '<structure><crystal><varray name="basis"><v>2 0 0</v><v>0 2 0</v><v>0 0 2</v></varray>'
        '</crystal><varray name="positions"><v>1.25 0 0</v></varray></structure>'
        '<varray name="forces"><v>.01 .5 0</v></varray></calculation></modeling>'
    )
    outcar = tmp_path / "OUTCAR"
    log = (
        "vasp.6.4\nVRHFIN =Si: s2p2\nions per type = 1\nNIONS=1\nIteration 1( 1)\nEDIFF is reached\n"
        "direct lattice vectors reciprocal lattice vectors\n2 0 0 .5 0 0\n0 2 0 0 .5 0\n0 0 2 0 0 .5\n"
        "POSITION TOTAL-FORCE\n---\n.5 0 0 .01 .5 0\n---\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM\nfree energy TOTEN = -1 eV\n"
        "reached required accuracy\nGeneral timing and accounting informations\n"
    )
    outcar.write_text(log)
    return content, log


def test_pair_only_last_evaluated_frame_is_not_a_restart_or_an_active_force_claim(tmp_path):
    parse = load_mcp_module("servers.vasp_convergence").vasp_parse_vasprun
    xml, outcar = tmp_path / "vasprun.xml", tmp_path / "OUTCAR"
    content, log = _frame_pair(tmp_path)

    def read(text):
        xml.write_text(text)
        return parse({"path": str(xml), "compare_local_outputs": True, "max_bytes": 128})

    result = read(content)
    checked = result["output_crosscheck"]
    aligned = checked["frame_alignment"]
    assert aligned["status"] == "matched" and aligned["max_position_delta_ang"] == 0
    assert aligned["outcar_step"] == aligned["xml_step"] == 1
    assert aligned["outcar_last_cycle_ediff_reached"] and aligned["outcar_ionic_accuracy_marker"]
    assert result["last_complete_ionic_frame"]["forces_ev_per_angstrom"] == [[.01, .5, 0]]
    assert checked["status"] == "attention" and checked["active_max_force_ev_per_ang"] is None
    assert checked["final_electronic_review"]["status"] == "unverified"
    assert "active_force_unverified" in checked["ionic_stop_review"]["blockers"]
    for edit, replacement, issue in (
        ("1.25", "1.35", "xml_outcar_final_positions_mismatch"),
        ("2 0 0", "3 0 0", "xml_outcar_final_cell_mismatch"),
        ("Si", "H", "xml_outcar_atom_order_mismatch"),
        (".01 .5", ".01 -.5", "xml_outcar_final_force_vectors_mismatch"),
    ):
        changed = read(content.replace(edit, replacement))["output_crosscheck"]
        assert issue in changed["issues"]
        assert changed["frame_alignment"]["status"] == "unverified"
    outcar.write_text(log.replace("VRHFIN", "unreported"))
    assert "xml_outcar_atom_order_unverified" in read(content)["output_crosscheck"]["frame_alignment"]["issues"]
    partial = read(content.replace("</modeling>", "<calculation><scstep>"))
    assert partial["last_complete_ionic_frame"]["step"] == 1
    assert partial["output_crosscheck"]["status"] == "incomplete"


def test_project_pair_alignment_survives_cache_but_not_changed_xml(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    root = tmp_path / "project"
    run = root / "run"
    run.mkdir(parents=True)
    xml = run / "vasprun.xml"
    content, _ = _frame_pair(run)
    tool = "chem_compute_project_analyze"
    req = skill_example("chem-vasp-real-compute-runbook", tool, case="output_alignment")
    req.update(project_root=str(root), local_outputs={"probe": str(run)}, backend="local", task_family="relax")
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)

        def read(body, ident):
            xml.write_text(body)
            return call_mcp_tool(proc, tool, req, ident)["results"][0]

        good = read(content, 2)
        repeat = read(content, 3)
        assert repeat["parse_reused"] and good["analysis_id"] == repeat["analysis_id"]
        assert repeat["metrics"]["diagnostic_summary"]["frame_alignment"] == "matched"
        bad = read(content.replace("1.25", "1.35"), 4)
        assert not bad["parse_reused"] and bad["analysis_id"] != good["analysis_id"]
        assert "xml_outcar_final_positions_mismatch" in bad["scientific_warnings"]
        assert bad["next_step"] != good["next_step"]
        task = call_mcp_tool(proc, "chem_compute_project_tasks", {
            "project_root": str(root), "task_id": "probe", "view": "full",
        }, 5)["task"]
        assert task["parser_parameters"]["xml_frame_alignment"] == "v1"
        data = task["operation_results"]["analyze"]["analysis_result"]
        assert data["diagnostic_summary"]["latest_frame_confirmed"] is False
        assert data["xml_observation"]["frame_alignment"]["status"] == "unverified"
        assert data["xml_observation"]["last_complete_ionic_frame"]["fractional_positions"] == [[1.35, 0, 0]]
        assert data["convergence"]["status"] != "converged"
        partial = read(content.replace("</modeling>", "<calculation><scstep>"), 6)
        metrics = partial["metrics"]["diagnostic_summary"]
        assert metrics["frame_alignment"] == "incomplete" and metrics["xml_last_complete_step"] == 1
