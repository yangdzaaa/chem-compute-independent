"""Review a declared restart boundary, keeping force windows and step numbers local."""

from __future__ import annotations

import hashlib

import pytest
from jsonschema import validate
from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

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
        "ISIF = 2\nVRHFIN =Cu:\nVRHFIN =H:\nions per type = 1 1\nNIONS = 2\n"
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
    args = skill_example("chem-vasp-real-compute-runbook", "vasp_recovery_advice", case="relax_continuation")[
        "arguments"
    ]
    args.update(workdir=str(current), previous_workdir=str(previous))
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


def test_frame_candidate_goes_to_inline_preview_not_the_last_or_failed_step(tmp_path):
    import io

    from ase.io import read

    source, dest = tmp_path / "run", tmp_path / "review"
    _run(source, [0., .2, .4, .6], [.7, .5, .1, .08], failures=(3,), stop="")
    args = dict(workdir=str(source), compact=True)
    # A copied VASP CONTCAR can include velocities. Preserve the source verbatim
    # but only transfer positions and flags into a geometry preview.
    with (source / "POSCAR").open("a") as out:
        out.write("\n 0 0 0\n 0 0 0\n")
    original = {f.name: f.read_bytes() for f in source.iterdir()}
    selected = skill_example("chem-vasp-real-compute-runbook", "vasp_recovery_advice", case="relax_frame_candidate")
    selected["arguments"].update(args)
    candidate = _call(**selected["arguments"])["geometry_candidate"]
    assert candidate["status"] == "candidate", candidate
    assert candidate["outcar_sha256"] == hashlib.sha256(original["OUTCAR"]).hexdigest()
    request = candidate["preview"]
    params = dict(request["arguments"], workdir=str(dest), kpoints=[2, 2, 1],
                  periodic_boundary_flags=[True, True, False])
    atoms = read(io.StringIO(params["poscar_content"]), format="vasp")
    assert not atoms.has("momenta")
    assert atoms.get_chemical_symbols() == ["Cu", "H"]
    assert atoms.positions[1] == pytest.approx([.2, 0., 1.])
    assert atoms.constraints[0].get_indices().tolist() == [0]
    response = _call(request["tool"], **params)
    assert response["status"] == "preview", response.get("blockers")
    assert not dest.exists()
    assert original == {f.name: f.read_bytes() for f in source.iterdir()}
    assert _call(**args, candidate_iteration=3)["geometry_candidate"]["reason"] == "selected_scf_not_confirmed"
    assert _call(**args, candidate_iteration=5)["geometry_candidate"]["reason"] == "outside_window_or_missing"
    path = source / "OUTCAR"
    path.write_text(path.read_text().replace("ISIF = 2", "ISIF = 3"))
    assert _call(**args, candidate_iteration=2)["geometry_candidate"]["reason"] == "force_frame_cell_unverified"


def test_compact_replay_matches_full_oszicar_after_append_and_replacement(tmp_path, monkeypatch):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_mcp_module

    from chem_compute_vasp import oszicar_electronic

    from .test_relaxation_handoff import SCF

    snapshots = load_mcp_module("servers.vasp_parser_snapshots")
    parse = snapshots.vasp_parse_oszicar
    source = tmp_path / "run"
    _run(source, [0., .2, .4], [.7, .5, .1], stop="")
    args = dict(workdir=str(source), compact=True, ionic_iterations=[1, 3])
    path = source / "OSZICAR"
    original = path.read_text()
    digests = []
    for text in (original, original + SCF, original.split("  2 F=")[0], original.replace("-1.20", "-1.10"), ""):
        path.write_text(text)
        with monkeypatch.context() as patch:
            patch.setattr(snapshots, "vasp_parse_oszicar", lambda request, **_: parse(request))
            expected = _call(**args)
        with monkeypatch.context() as patch:
            patch.setattr(oszicar_electronic, "_finite", lambda _: pytest.fail("materialized unused SCF columns"))
            actual = _call(**args)
        assert actual == expected
        digest = actual["diagnosis"]["oszicar_summary"]["source_sha256"]
        if digest:
            assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
            digests.append(digest)
    if digests:  # Optional pymatgen can be absent in a minimal installation.
        assert len(set(digests)) == 4
