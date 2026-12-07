from __future__ import annotations

from _mcp_router_helpers import load_mcp_module


def test_family_acceptance_applies_explicit_identity_beyond_force_convergence(tmp_path, monkeypatch):
    load_mcp_module("mcp_results")
    from servers import (
        vasp_compute_audit,
        vasp_family_checks,
        vasp_output_routes,
        vasp_qualification,
    )

    monkeypatch.setattr(vasp_family_checks, "vasp_family_result", lambda *a, **k: {"blockers": []})
    monkeypatch.setattr(vasp_output_routes, "parse_family_output", lambda *a: {"status": "ok"})
    monkeypatch.setattr(vasp_output_routes, "build_postprocess_route", lambda *a: {})
    monkeypatch.setattr(vasp_compute_audit, "vasp_task_readiness_audit", lambda *a: {"status": "PASS"})
    monkeypatch.setattr(vasp_qualification, "build_vasp_result_qualification_gate", lambda *a: {"status": "PASS"})
    monkeypatch.setattr(vasp_qualification, "vasp_output_present", lambda *a: True)
    initial = "NO\n1\n12 0 0\n0 12 0\n0 0 20\nN O\n1 1\nCartesian\n0 0 5\n0 0 6.5\n"
    (tmp_path / "POSCAR").write_text(initial)
    (tmp_path / "CONTCAR").write_text(initial.replace("6.5", "8.594"))
    (tmp_path / "INCAR").write_text("IBRION=2\nNSW=100\n")
    (tmp_path / "OUTCAR").write_text(
        "Iteration 1( 1)\nEDIFF is reached\nTOTAL-FORCE\n---\n"
        "0 0 5 .01 0 0\n0 0 8.594 0 .01 0\n\n"
        "reached required accuracy\nGeneral timing and accounting informations\n"
    )
    result = vasp_qualification.vasp_acceptance_by_family({
        "workdir": str(tmp_path), "task_family": "adsorption",
        "scientific_spec": {"method_profile": "fixture", "method_version": "1", "force_threshold_ev_per_ang": .02,
                            "bonds": [{"i_1based": 1, "j_1based": 2, "min_ang": 1, "max_ang": 1.8}]},
    })
    assert result["status"] == "rejected"
    assert result["scientific_assessment"]["summary"]["active_max_force_ev_per_ang"] == .01
    assert "chemical_bond_changed:1:2" in result["blockers"]
