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


def test_missing_incar_does_not_hide_oszicar_restart_or_failed_active_force(tmp_path):
    folder = tmp_path / "collected"
    _run(folder, [0., .12, .21], [.50, .31, .28])
    (folder / "INCAR").unlink()
    args = dict(workdir=str(folder), compact=True, include_static_recommendation=True, ionic_iterations=[3])
    report = _call(**args)
    check = report["diagnosis"]["convergence"]
    assert report["failure_class"] == "completed_without_required_accuracy"
    assert check["status"] == "not_converged"
    assert check["thresholds"]["EDIFFG"] is None
    assert check["evidence"]["observed_ediffg"] == -.03
    assert check["evidence"]["active_max_force_ev_per_ang"] == pytest.approx(.28)
    assert "active_force_not_converged" in check["evidence"]["blockers"]
    assert "EDIFFG" in report["recommendations"][0]
    assert report["static_recommendation"] is None
    assert report["step_review"]["nelm_contacts"]["count"] == 3
    [last] = report["step_review"]["frames"]
    assert last["scf_converged"] and last["nelm_contact"]
    assert not any("ALGO" in msg for msg in report["recommendations"])

    path = folder / "OUTCAR"
    original = path.read_text()
    path.write_text(original.replace("0 0 0.28", "0 0 0.01"))
    closed = _call(**args)
    assert closed["failure_class"] == "converged"
    assert closed["static_recommendation"] is None
    osz = folder / "OSZICAR"
    single = osz.read_text()
    osz.write_text(single * 2)
    mixed = _call(**args)
    assert mixed["failure_class"] == "output_alignment_unverified"
    assert "oszicar_contains_restarted_segments" in mixed["diagnosis"]["convergence"]["evidence"]["blockers"]
    assert "previous_workdir" in mixed["recommendations"][0]
    assert mixed["step_review"] == closed["step_review"]

    osz.write_text(single)
    near = original.replace("0 0 0.28", "0 0 0.029")
    path.write_text(near)
    rounded = _call(**args)["diagnosis"]["convergence"]
    assert rounded["status"] == "unknown"
    assert "rounded_ediffg_requires_original_incar" in rounded["evidence"]["blockers"]
    path.write_text(near.replace("NELM = 2", "INCAR:\n EDIFFG = -0.026\n\nNELM = 2"))
    precise = _call(**args)["diagnosis"]["convergence"]
    assert precise["status"] == "not_converged"
    assert precise["evidence"]["ediffg_source"] == "outcar.incar"
    assert precise["evidence"]["observed_ediffg"] == -.026

    path.write_text(original.replace("EDIFFG = -0.03", "EDIFFG = 0.001"))
    energy = _call(**args)["diagnosis"]["convergence"]
    assert energy["status"] == "converged"
    assert energy["evidence"]["energy_threshold_ev"] == .001
    assert energy["evidence"]["absolute_energy_change_ev"] == 0.
    assert energy["evidence"]["active_max_force_ev_per_ang"] == .28


def test_recovered_threshold_requires_agreement_and_active_force_evidence(tmp_path):
    folder = tmp_path / "collection"
    _run(folder, [0., .12, .21], [.50, .31, .01])
    (folder / "INCAR").unlink()
    path = folder / "OUTCAR"
    original = path.read_text()
    path.write_text(original.replace("NELM = 2", "INCAR:\n EDIFFG = -0.005\n\nNELM = 2"))
    report = _call(workdir=str(folder), compact=True)
    assert report["failure_class"] == "output_alignment_unverified"
    assert "effective_setting_mismatch:EDIFFG" in report["diagnosis"]["convergence"]["evidence"]["blockers"]
    assert "submitted INCAR" in report["diagnosis"]["suggested_next_action"]

    path.write_text(original)
    (folder / "POSCAR").unlink()
    unknown = _call(workdir=str(folder), compact=True)
    assert unknown["failure_class"] == "convergence_unknown"
    assert "active_force_unavailable" in unknown["diagnosis"]["convergence"]["evidence"]["blockers"]


def test_latest_review_uses_same_variable_cell_force_and_footer_not_the_pending_cycle(tmp_path):
    import io

    from ase.io import read

    from .test_relaxation_progress import CELL

    source = tmp_path / "run"
    _run(source, [0., .2, .5], [.7, .23, .08], failures=(3,),
         stop="Iteration 8( 1)\n free energy TOTEN = -7.75 eV\n")
    (source / "CONTCAR").unlink()
    path = source / "OUTCAR"
    header, *steps = path.read_text().replace("ISIF = 2", "ISIF = 3").split(" POSITION")
    for i in (3, 2, 1):
        header = header.replace(f"Iteration {i}", f"Iteration {i+4}")
        steps = [s.replace(f"Iteration {i}", f"Iteration {i+4}") for s in steps]
    cells = [CELL.replace("5 0 0", f"{5 + i / 10} 0 0") for i in range(3)]
    text = header + "".join(c + " POSITION" + s for c, s in zip(cells, steps, strict=True))
    footer = "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n free energy TOTEN = -1.5 eV"
    parts = text.split(footer)
    text = parts[0] + footer + parts[1] + footer.replace("-1.5", "-4.25") + parts[2] + footer + parts[3]
    path.write_text(text)
    args = skill_example("chem-vasp-real-compute-runbook", "vasp_recovery_advice",
                         case="relax_last_scf_candidate")["arguments"]
    args.update(workdir=str(source))
    report = _call(**args)
    health = report["diagnosis"]["trajectory_health"]
    assert health["last_scf_converged_step"] == 2 and health["last_scf_converged_iteration"] == 6
    selected = report["geometry_candidate"]
    assert selected["status"] == "candidate", selected
    assert selected["ionic_iteration"] == 6 and selected["force_step"] == 2
    assert selected["active_max_force_ev_per_ang"] == .23 and selected["free_energy_ev"] == -4.25
    [row] = report["step_review"]["frames"]
    assert row["force_table_line"] == selected["force_table_line"] and row["scf_converged"]
    preview = selected["preview"]
    atoms = read(io.StringIO(preview["arguments"]["poscar_content"]), format="vasp")
    assert atoms.cell[0, 0] == pytest.approx(5.1)
    assert atoms.positions[1, 0] == pytest.approx(.2)
    assert _call(preview["tool"], **preview["arguments"], workdir=str(tmp_path / "new"),
                 periodic_boundary_flags=[True] * 3, kpoints=[2] * 3)["status"] == "preview"

    path.write_text(text.split(" free energy TOTEN = -4.25")[0])
    interrupted = _call(**args)["geometry_candidate"]
    assert interrupted["status"] == "candidate" and interrupted["free_energy_ev"] is None
    path.write_text(text.replace(cells[1], ""))
    missing = _call(**dict(args, compact=False))
    assert missing["geometry_candidate"]["reason"] == "force_frame_cell_unverified"
    assert missing["diagnosis"]["trajectory_health"]["last_converged_geometry"] is None
    assert missing["recovery_evidence"]["geometry_for_review"] == "POSCAR"
    path.write_text(text.replace("Iteration 7", "Iteration 9").split("Iteration 8")[0])
    gap = _call(**args)
    assert gap["geometry_candidate"]["reason"] == "no_confirmed_scf_iteration"


@pytest.mark.parametrize("source_setting", ["INCAR", "OUTCAR"])
def test_missing_second_lattice_does_not_report_zero_projected_force(tmp_path, source_setting):
    from .test_relaxation_progress import CELL

    source = tmp_path / "run"
    _run(source, [0., .1, .2], [.9, .2, .1], stop="")
    poscar = source / "POSCAR"
    poscar.write_text(poscar.read_text().replace("T T T", "T F F"))
    path = source / "OUTCAR"
    text = path.read_text().replace("ISIF = 2", "ISIF = 3" if source_setting == "OUTCAR" else "")
    if source_setting == "INCAR":
        with (source / "INCAR").open("a") as incar:
            incar.write("ISIF=3\n")
    first, middle, last, end = text.split(" POSITION")
    tilted = CELL.replace("5 0 0", "5 0 5")
    path.write_text(first + CELL + " POSITION" + middle + " POSITION" + last + tilted + " POSITION" + end)
    report = _call(workdir=str(source), compact=True, ionic_iterations=[1, 2, 3])
    a, b, c = report["step_review"]["frames"]
    assert a["active_max_force_ev_per_ang"] == 0
    assert b["active_max_force_ev_per_ang"] is None and b["active_max_force_atom_1based"] is None
    assert b["max_force_ev_per_ang"] == 9
    assert c["active_max_force_ev_per_ang"] == pytest.approx(.1 / 2**.5)


def test_recovery_preview_and_new_inputs_keep_the_parent_record_without_rereading(tmp_path):
    import json

    from chem_compute_vasp.calculation_analysis import incar_values

    source = tmp_path / "run"
    _run(source, [0., .1, .2], [.9, .2, .1], failures=(3,), stop="")
    poscar = source / "POSCAR"
    poscar.write_text(poscar.read_text().replace("T T T", "T F T"))
    old = {p.name: p.read_bytes() for p in source.iterdir()}
    args = {"workdir": str(source), "compact": True}
    candidate = _call(**args, candidate_iteration="last_scf_converged")["geometry_candidate"]
    earlier = _call(**args, candidate_iteration=1)["geometry_candidate"]["preview"]["arguments"]
    # The preview record is a snapshot, not a claim about the current parent.
    source.rename(tmp_path / "archived")
    compiler = candidate["preview"]["tool"]
    base = dict(candidate["preview"]["arguments"], project_root=str(tmp_path),
                periodic_boundary_flags=[True, True, False], kpoints=[3, 3, 1])
    for family in ("relax", "static", "dos"):
        dest = tmp_path / family
        params = dict(base, workdir=str(dest), task_family=family)
        if family == "dos":
            default = _call(compiler, **params)
            assert incar_values(default["files"]["INCAR"]["content"])["ICHARG"] == "11"
            assert "CHGCAR_not_transferred" in default["recovery_frame"]["charge_density_review"]
            assert default["charge_density_review"]["required_density_file"] == "CHGCAR"
            assert "CHGCAR" in default["required_inputs"]
            params["incar_overrides"] = {"ISTART": 0, "ICHARG": 2}
        pre = _call(compiler, **params)
        assert pre["status"] == "preview" and not dest.exists()
        record = pre["recovery_frame"]
        assert record["parent_convergence"] == "unknown" and record["reported_scf_converged"]
        assert record["selected_ionic_convergence"] == "not_assessed"
        assert record["ionic_iteration"] == 2 and record["force_table_line"] == candidate["force_table_line"]
        assert record["source_files_rechecked"] is False
        for name in ("OUTCAR", "POSCAR"):
            assert record[name.lower() + "_sha256"] == hashlib.sha256(old[name]).hexdigest()
        reasons = {k: f"合成候选结构已复核 {k}" for k in pre["missing_incar_parameter_reasons"]}
        write = dict(params, write=True, parameter_reasons=reasons)
        crossed = _call(compiler, **dict(write, recovery_frame=earlier["recovery_frame"]))
        assert crossed["blockers"] == ["recovery_frame_mismatch"] and not dest.exists()
        saved = _call(compiler, **write)
        assert saved["status"] == "partial" and saved["recovery_frame"] == record
        assert json.loads((dest / "runbook.md").read_text().split("recovery_frame: ")[1]) == record
        assert record["candidate_sha256"] == record["planned_poscar_sha256"]
        assert hashlib.sha256((dest / "POSCAR").read_bytes()).hexdigest() == record["planned_poscar_sha256"]
        assert (dest / "POSCAR").read_text().splitlines()[-2:] == ["0.0 0.0 0.0 F F F", "0.1 0.0 1.0 T F T"]
        active = incar_values((dest / "INCAR").read_text())
        assert (int(active.get("NSW", "0")) > 0) == (family == "relax")
        assert active.get("ICHARG") != "11"
        if family == "dos":
            assert "charge_density_review" not in record
            assert pre["charge_density_review"] == saved["charge_density_review"]
            assert not saved["charge_density_review"]["fixed_density"]
            assert saved["charge_density_review"]["required_density_file"] is None
            assert "CHGCAR" not in saved["required_inputs"]
            assert active["ICHARG"] == "2" and active["ISTART"] == "0"
    assert old == {p.name: p.read_bytes() for p in (tmp_path / "archived").iterdir()}


def test_only_oszicar_locates_contacts_and_separates_restart_and_pending(tmp_path):
    from .test_relaxation_handoff import SCF

    run_files(tmp_path, [.3, .1, .05], stop="", pending=SCF)
    args = dict(workdir=str(tmp_path), compact=True, ionic_iterations=[1, 2, 3])
    assert "oszicar" not in _call(**args)["step_review"]
    (tmp_path / "OUTCAR").unlink()
    log = tmp_path / "OSZICAR"
    log.write_text(log.read_text() + " 4 F= -1.")
    result = _call(**args)
    review = result["step_review"]
    assert review["frames"] == [] and review["nelm_contacts"] is None
    rows = review["oszicar"]
    assert rows["source_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert rows["observed_contacts"]["inclusive_ranges"] == [[1, 3]]
    assert rows["scf_convergence"] == "not_assessed_from_counts"
    assert rows["closed_footers"] == 3 and rows["incomplete_line"] == 13
    assert rows["pending"]["electronic_line"] == 12 and rows["pending"]["at_configured_nelm"]
    assert [r["footer_line"] for r in rows["rows"]] == [4, 7, 10]
    assert all("ALGO =" not in rec for rec in result["recommendations"])
    with log.open("a") as stream:
        stream.write("5 E0= -1.5 d E = -1\n")
        stream.write(SCF + SCF.splitlines()[0] + "\n 1 F= -2 E0= -2 d E = -1\n")
        stream.write("CGA: 2 -2 -1 -1 4 1\n 2 F= -2 E0= -2 d E = -1\n 3 F= -2 E0= -2 d E = -1\n")
    restarted = _call(**args)["step_review"]["oszicar"]
    assert restarted["segment"] == 2 and restarted["pending"] is None
    assert restarted["unclosed_groups_before_electronic_resets_in_file"] == 1
    assert restarted["observed_contacts"]["inclusive_ranges"] == [[2, 2]]
    one, two, missing = restarted["rows"]
    assert one["observed_electronic_rows"] == 1 and not one["at_configured_nelm"]
    assert two["electronic_line"] == 18 and two["printed_n"] == 2
    assert two["observed_electronic_rows"] == 1 and two["at_configured_nelm"]
    assert missing["printed_n"] is missing["at_configured_nelm"] is None
    assert restarted["unknown_contact_count"] == 1
    for text in ("NSW=10\n", "NELM=2; NELM=3\n"):
        (tmp_path / "INCAR").write_text(text)
        limited = _call(**args)["step_review"]["oszicar"]
        assert limited["configured_nelm"] is limited["observed_contacts"] is None
        assert limited["rows"][1]["printed_n"] == 2
        assert limited["rows"][1]["at_configured_nelm"] is None


def test_oszicar_only_short_report_without_upstream_header_is_bounded(tmp_path):
    (tmp_path / "INCAR").write_text("NELM=2\n")
    body = "".join(
        f"DAV: {1+i%2} -2 -1 -1 4 1\n {i} F= -2 E0= -2 d E = -1\n" for i in range(1, 102)
    )
    (tmp_path / "OSZICAR").write_text(body + "DAV: 1 -2")
    report = _call(workdir=str(tmp_path), compact=True)
    index = report["step_review"]["oszicar"]
    assert index["observed_contacts"] == {
        "count": 51, "inclusive_ranges": [[i, i] for i in range(55, 102, 2)], "earlier_ranges": 27,
    }
    assert index["incomplete_line"] == 203 and index["pending"] is None
    assert [r["ionic_iteration"] for r in index["rows"]] == list(range(97, 102))
    assert index["rows"][-1]["footer_line"] == 202
    assert not report["restart_eligible"]


def test_middle_step_force_and_gradient_match_selected_geometry_in_skew_cell(tmp_path):
    import io

    import numpy as np
    from ase.io import read

    source = tmp_path / "relax"
    _run(source, [0., 0., 0.], [.6, .5, .3], failures=(3,), stop="")
    poscar = source / "POSCAR"
    poscar.write_text(poscar.read_text().replace("5 0 0", "5 5 0").replace("T T T", "T F F"))
    outcar = source / "OUTCAR"
    outcar.write_text(
        outcar.read_text().replace("5 0 0\n0 5 0", "5 5 0\n0 5 0")
        .replace("0.00000 0 1 0 0 0.5", "0.2 0.2 1 0.5 -0.1 0.8")
    )
    args = dict(workdir=str(source), compact=True)
    result = _call(**args, candidate_iteration=2)["geometry_candidate"]
    peaks = result["force_peaks"]
    assert peaks["basis"] == "cartesian" and peaks["unit"] == "eV/angstrom"
    substrate, mobile = peaks["atoms"]
    assert substrate["max_raw"] and not substrate["max_active"]
    assert substrate["force"] == [9, 0, 0] and substrate["active_force_norm"] == 0
    assert mobile["poscar_row_1based"] == 2 and mobile["mobile_direct"] == [True, False, False]
    assert mobile["max_active"] and not mobile["max_raw"]
    assert mobile["force"] == [.5, -.1, .8] and mobile["gradient"] == [-.5, .1, -.8]
    preview = result["preview"]
    atoms = read(io.StringIO(preview["arguments"]["poscar_content"]), format="vasp")
    assert atoms.positions[1] == pytest.approx(mobile["position_ang"])
    axis = np.asarray(atoms.cell[0])
    expected = abs(axis @ mobile["force"]) / np.linalg.norm(axis)
    assert mobile["active_force_norm"] == pytest.approx(expected)
    assert result["active_max_force_ev_per_ang"] == pytest.approx(expected)
    assert _call(**args, candidate_iteration="last_scf_converged")["geometry_candidate"]["force_peaks"] == peaks
    assert "force_peaks" not in _call(**args, candidate_iteration=3)["geometry_candidate"]
    static = _call(preview["tool"], **dict(preview["arguments"], workdir=str(tmp_path / "new"),
                   task_family="static", periodic_boundary_flags=[True, True, False], kpoints=[2, 2, 1]))
    assert static["status"] == "preview"
    assert static["recovery_frame"]["planned_poscar_sha256"] == preview["arguments"]["expected_structure_sha256"]
    outcar.write_text(outcar.read_text().replace("0 0 0 9 0 0", "0 0 0 0.02 0 0"))
    [peak] = _call(**args, candidate_iteration=2)["geometry_candidate"]["force_peaks"]["atoms"]
    assert peak == dict(mobile, max_raw=True)


def test_variable_cell_snapshot_recommends_its_own_static_grid_without_staging(tmp_path):
    from .test_relaxation_progress import CELL

    source = tmp_path / "run"
    _run(source, [0., .2, .4], [.6, .4, .2], stop="")
    poscar = source / "POSCAR"
    poscar.write_text(poscar.read_text().replace("T T T", "T F F"))
    outcar = source / "OUTCAR"
    header, *parts = outcar.read_text().replace("ISIF = 2", "ISIF = 3").split(" POSITION")
    outcar.write_text(header + "".join(
        CELL.replace("5 0 0", f"{length} 0 0") + " POSITION" + part
        for length, part in zip([5, 7, 9], parts, strict=True)
    ))
    frames = []
    for step in [1, 2]:
        candidate = _call(workdir=str(source), compact=True, candidate_iteration=step)["geometry_candidate"]
        preview = candidate["preview"]["arguments"]
        frames.append({k: preview[k] for k in ("poscar_content", "expected_structure_sha256", "recovery_frame")})
    source.rename(tmp_path / "archive")
    tool = "vasp_recommend_task_settings"
    params = dict(workdir=str(source), task_family="static", periodic_boundary_flags=[True, True, False],
                  maximum_reciprocal_spacing_inv_angstrom=.2)
    for frame, mesh in zip(frames, [[7, 7, 1], [5, 7, 1]], strict=True):
        grid = _call(tool, **params, **frame)
        assert grid["status"] == "REVIEW" and grid["structure_path"] is None
        assert grid["recovery_frame"] == frame["recovery_frame"] and not grid["source_files_rechecked"]
        assert grid["recommendation"]["selective_dynamics"]["partial_atom_indices"] == [2]
        compiler = grid["application_plan"]["preview_tool"]
        args = grid["application_plan"]["preview_parameters"]
        assert args["kpoints"] == args["expected_kpoints"]["mesh"] == mesh
        assert all(args[k] == v for k, v in frame.items())
        dest = tmp_path / f"static-{mesh[0]}"
        args.update(workdir=str(dest), project_root=str(tmp_path))
        pre = _call(compiler, **args)
        assert pre["status"] == "preview"
        assert [int(n) for n in pre["files"]["KPOINTS"]["content"].splitlines()[3].split()] == mesh
        assert not source.exists() and not dest.exists()
    override = [9, 9, 1]
    args["kpoints"] = override
    assert "kpoints_expectation_mismatch" in _call(compiler, **args)["blockers"]
    args["expected_kpoints"]["mesh"] = override
    manual = _call(compiler, **args)
    reasons = {k: f"合成中间帧静态网格已核验 {k}" for k in manual["missing_incar_parameter_reasons"]}
    written = _call(compiler, **dict(args, write=True, parameter_reasons=reasons))
    assert written["status"] == "partial" and written["deferred_inputs"] == ["POTCAR"], written.get("blockers")
    assert (dest / "POSCAR").read_text() == frames[1]["poscar_content"]
    assert (dest / "KPOINTS").read_text().splitlines()[3].split() == ["9", "9", "1"]
    assert not source.exists()
    invalid = dict(params, **frames[0])
    assert _call(tool, **dict(invalid, recovery_frame=frames[1]["recovery_frame"]))["blockers"] == [
        "recovery_frame_mismatch"
    ]
    assert _call(tool, **dict(invalid, poscar_content=frames[1]["poscar_content"]))["blockers"] == [
        "structure_identity_changed"
    ]
    assert "conflict" in _call(tool, **invalid, structure_path="CONTCAR")["blockers"][0]
    assert _call(tool, **dict(invalid, backend="remote"))["status"] == "BLOCK"
    unconfirmed = dict(invalid, task_family="relax")
    del unconfirmed["periodic_boundary_flags"]
    assert _call(tool, **unconfirmed)["application_plan"]["preview_parameters"] is None
    relaxed = _call(tool, **unconfirmed, periodic_boundary_flags=[True, False, True])
    child = relaxed["application_plan"]["preview_parameters"]
    assert child["task_family"] == "relax" and child["kpoints"] == [7, 1, 7]
    assert _call(compiler, **child, workdir=str(tmp_path / "trial"))["status"] == "preview"
    del invalid["recovery_frame"]
    assert _call(tool, **invalid)["blockers"] == ["recovery_frame_mismatch"]


@pytest.mark.parametrize("second", ["vasp.6.4.3\nIteration 1( 1)\n", "Iteration 1( 1)\n", "repeat"])
def test_mixed_outcar_does_not_offer_prior_contcar_for_restart(tmp_path, second):
    from .test_ionic_health import frame

    run_files(tmp_path, [.8, .6], stop="")
    (tmp_path / "OSZICAR").unlink()
    log = tmp_path / "OUTCAR"
    original = log.read_text()
    log.write_text(original + (frame(2, .3) if second == "repeat" else second))
    report = _call(workdir=str(tmp_path), compact=True, ionic_iterations=[1, 2])
    evidence = report["recovery_evidence"]
    assert evidence["contcar_structure_and_constraints_valid"]
    assert evidence["restart_source_conflict"] == (
        "outcar_multiple_run_headers" if second.startswith("vasp") else "outcar_ionic_iteration_reset"
    )
    assert not report["restart_eligible"] and "previous_workdir" in report["recommendations"][0]
    plan = _call("vasp_restart_plan", workdir=str(tmp_path), backend="local")
    assert plan["status"] == "blocked" and "CONTCAR" not in plan["copy_files"]
    if second == "repeat":
        review = report["step_review"]
        assert review["outcar_window"]["numbering"] == "reset_or_duplicate"
        [last] = review["frames"]
        assert last["active_max_force_ev_per_ang"] == pytest.approx(.3)
        assert last["scf_converged"] and last["wall_seconds"] == 2.
    else:
        assert not report["step_review"]["frames"]
    log.write_text(original)
    assert _call(workdir=str(tmp_path), compact=True)["restart_eligible"]


def test_window_locates_gap_and_changed_optimizer_without_pooling_wall_time(tmp_path):
    from .test_ionic_health import frame

    run_files(tmp_path, [.7, .5], stop="")
    (tmp_path / "OSZICAR").unlink()
    log = tmp_path / "OUTCAR"
    original = log.read_text()
    for change, start in (("", 5), ("IBRION = 1\n", 3)):
        text = original + change + frame(start, .3) + frame(start + 1, .2)
        log.write_text(text)
        result = _call(workdir=str(tmp_path), compact=True)
        window = result["step_review"]["outcar_window"]
        lines = [i for i, line in enumerate(text.splitlines(), 1) if "TOTAL-FORCE" in line]
        assert window["force_table_lines_1based"] == lines[-2:]
        assert window["earlier_force_tables_in_last_run"] == window["previous_ionic_iteration"] == 2
        assert window["ionic_iterations"] == [start, start + 1]
        assert window["numbering"] == ("consecutive" if change else "gap")
        if change:
            assert window["parameter_changes"] == {"IBRION": ["2", "1"]}
        health = result["diagnosis"]["trajectory_health"]
        assert health["progress"]["wall_seconds"]["observed_sum"] == 4.
        assert health["complete_steps"] == 4
        assert "restart_source_conflict" not in result["recovery_evidence"]


def test_fixed_atom_contradiction_survives_campaign_restart_and_candidate_selection(tmp_path):
    folder = tmp_path / "sample_relax"
    _run(folder, [0., .2], [.5, .01])
    log = folder / "OUTCAR"
    good = log.read_text()
    original = (folder / "POSCAR").read_bytes()

    def stage():
        campaign = _call("classify_vasp_campaign_dag", backend="local", include_scheduler_state=False,
                         task_dirs=[str(folder)])
        return campaign["tasks"][0]["stages"][0]

    assert stage()["state"] == "finished"
    left, last = good.rsplit(" 0 0 0 9 0 0", 1)
    moved = left + " .1 0 0 9 0 0" + last
    log.write_text(moved)
    check = stage()
    assert check["state"] == "blocked" and check["next_action"] == "manual_or_recovery_review"
    assert check["metrics"]["fixed_coordinate_conflict_atom_1based"] == 1
    assert check["metrics"]["max_force_ev_per_ang"] == 9
    assert check["metrics"]["active_max_force_ev_per_ang"] is None
    assert check["metrics"]["poscar_projected_max_force_ev_per_ang"] == .01

    # A valid trial CONTCAR may coexist with an interrupted, incompatible force frame.
    incomplete = moved.partition("reached required accuracy")[0]
    log.write_text(incomplete)
    args = dict(workdir=str(folder))
    current = _call(**args, compact=True, candidate_iteration="last_scf_converged")
    assert not current["restart_eligible"]
    assert current["step_review"]["active_force_limitation"] == "conditional_on_conflicting_poscar_mask"
    candidate = current["geometry_candidate"]
    assert candidate["status"] == "unavailable" and candidate["active_max_force_ev_per_ang"] is None
    assert candidate["poscar_projected_max_force_ev_per_ang"] == .01
    earlier = _call(**args, compact=True, candidate_iteration=1)["geometry_candidate"]
    assert earlier["status"] == "candidate" and earlier["scf_converged"]
    assert earlier["preview"]["arguments"]["recovery_frame"]["parent_convergence"] == "unknown"
    for mode, padding in (("auto", ""), ("continue", "extra log line\n" * 20000)):
        log.write_text(incomplete + padding)
        preview = _call("prepare_vasp_restart", **args, dry_run=True, mode=mode)
        assert "fixed_coordinate_moved_in_force_frame" in preview["blockers"]
        assert preview["planned_file_ops"] == []
    log.write_text(good.partition("reached required accuracy")[0])
    assert _call("prepare_vasp_restart", **args, dry_run=True)["restart_action"] == "continue_from_contcar"
    assert (folder / "POSCAR").read_bytes() == original



@pytest.mark.parametrize("icharg, checkpoint", [(10, "WAVECAR"), (11, "CHGCAR"), (12, None)])
def test_line_preview_uses_rendered_fixed_density_source(tmp_path, icharg, checkpoint):
    result = _call(
        "vasp_input_bundle_compile", workdir=str(tmp_path), task_family="band", kpoints_strategy="line",
        line_path=["G 0 0 0", "X 0.5 0 0"], defer_potcar=True, incar_overrides={"ICHARG": icharg}, write=False,
    )
    assert result["status"] == "preview"
    review = result["charge_density_review"]
    assert review["icharg"] == icharg and review["fixed_density"]
    assert review["required_density_file"] == checkpoint
    assert {"WAVECAR", "CHGCAR"}.intersection(result["required_inputs"]) == ({checkpoint} if checkpoint else set())
    assert not list(tmp_path.iterdir())


def test_static_handoff_distinguishes_input_match_from_evaluated_positions(tmp_path):
    previous, current = tmp_path / "relax", tmp_path / "static"
    _run(previous, [0., .1], [.12, .01])
    _run(current, [.1], [.01], stop="General timing and accounting informations\n")
    (current / "CONTCAR").unlink()
    for name in ("INCAR", "OUTCAR"):
        path = current / name
        path.write_text(path.read_text().replace("IBRION = 2", "IBRION = -1").replace("NSW = 18", "NSW = 0")
                        .replace("IBRION=2", "IBRION=-1").replace("NSW=18", "NSW=0"))

    def check(compact=True):
        return _call(workdir=str(current), previous_workdir=str(previous), compact=compact)["continuation_review"]

    match = check()
    assert match["status"] == "structure_matched", match
    assert match["current_terminal_force_geometry"] == "matched"
    path = current / "OUTCAR"
    original = path.read_text()
    path.write_text(original.replace("0.10000 0 1", "5.10000 0 1"))
    assert check()["status"] == "structure_matched"
    path.write_text(original.replace("0.10000 0 1", "0.40000 0 1"))
    conflict = check(False)
    assert conflict["status"] == "unverified" and conflict["static_input_matches_previous_contcar"]
    assert conflict["current_terminal_force_geometry"] == "mismatch"
    assert "static_final_force_geometry_mismatch" in conflict["blockers"]
    assert conflict["static_outcar_max_position_delta_ang"] == pytest.approx(.3)
    assert conflict["current_max_position_delta_atom_1based"] == 2
    path.write_text(original.split(" POSITION")[0] + "General timing and accounting informations\n")
    unknown = check()
    assert unknown["status"] == unknown["current_terminal_force_geometry"] == "unverified"
