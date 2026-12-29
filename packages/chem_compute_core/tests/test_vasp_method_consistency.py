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
