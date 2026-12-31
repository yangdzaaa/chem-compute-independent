"""Review a declared restart boundary, keeping force windows and step numbers local."""

from __future__ import annotations

import hashlib

import pytest
from jsonschema import validate
from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server

from .test_relaxation_handoff import run_files
from .test_relaxation_progress import POSCAR


def _run(folder, moves, forces, **options):
    folder.mkdir()
    run_files(folder, forces, **options)
    start = POSCAR.replace("0 0 .2", f"{moves[0]/5} 0 .2")
    (folder / "POSCAR").write_text(start)
    (folder / "CONTCAR").write_text(POSCAR.replace("0 0 .2", f"{moves[-1]/5} 0 .2"))
    path = folder / "OUTCAR"
    header = (
        "VRHFIN =Cu:\nVRHFIN =H:\nions per type = 1 1\nNIONS = 2\n"
        "position of ions in fractional coordinates (direct lattice)\n"
        f"0 0 0\n{moves[0]/5} 0 .2\n"
    )
    text = path.read_text().replace("Iteration 1", header + "Iteration 1", 1)
    for x in moves:
        text = text.replace("\n 0 0 1 0 0 ", f"\n {x:.5f} 0 1 0 0 ", 1)
    path.write_text(text)


def _call(tool="vasp_recovery_advice", **arguments):
    server = load_chem_mcp_server()
    req = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**req, "detail": "input"})["tools"]
    validate(arguments, spec["inputSchema"])
    reply = server.chem_compute_call_tool({**req, "arguments": arguments, "execution_mode": "assist"})
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_continuation_keeps_independent_step_numbers_and_checks_the_join(tmp_path):
    previous, current = tmp_path / "z", tmp_path / "a"
    # Creation order and names are deliberately unhelpful; step 2 occurs twice.
    _run(current, [-.1, .2, .25], [.18, .08, .02])
    _run(previous, [4.2, 4.6, 4.9], [.9, .5, .2], failures=(2,), stop="")
    args = dict(workdir=str(current), previous_workdir=str(previous), compact=True, ionic_iterations=[2])
    report = _call(**args)
    prior = report["previous_run"]
    assert prior["workdir"] == str(previous)
    [first] = prior["step_review"]["frames"]
    [second] = report["step_review"]["frames"]
    assert first["scf_converged"] is False and second["scf_converged"] is True
    assert first["max_displacement_ang"] == pytest.approx(.4)
    assert second["max_displacement_ang"] == pytest.approx(.3)
    assert first["active_max_force_ev_per_ang"] == pytest.approx(.5)
    assert second["active_max_force_ev_per_ang"] == pytest.approx(.08)
    assert report["step_review"]["explicit_scf_failures"]["count"] == 0
    join = report["continuation_review"]
    assert join["status"] == "structure_matched"
    assert join["previous_terminal_force_geometry"] == "unverified"
    assert join["previous_contcar_sha256"] == hashlib.sha256((previous / "CONTCAR").read_bytes()).hexdigest()
    assert join["current_poscar_sha256"] != join["previous_contcar_sha256"]
    (previous / "CONTCAR").write_text(POSCAR)
    broken = _call(**args)
    assert "static_input_geometry_mismatch" in broken["continuation_review"]["blockers"]
    assert broken["step_review"] == report["step_review"]
    assert _call(**dict(args, previous_workdir=str(current)))["continuation_review"]["status"] == "same_directory"
