"""From an evaluated force frame to restart advice via the documented compute router."""

import hashlib
from itertools import count

import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

from .test_ionic_health import frame
from .test_relaxation_progress import HEADER, POSCAR

SCF = "DAV:   1    -1.20 -0.30 -0.23 24 0.3\nDAV:   2    -1.50 -0.1E-08 -0.1E-08 24 0.001\n"
STOP = "reached required accuracy\nGeneral timing and accounting informations\n"


def run_files(folder, forces, *, stop=STOP, pending="", failures=()):
    (folder / "INCAR").write_text("IBRION=2\nNSW=18\nEDIFFG=-0.03\nNELM=2\nEDIFF=1E-5\n")
    (folder / "POSCAR").write_text(POSCAR)
    (folder / "CONTCAR").write_text(POSCAR)
    text = "vasp.6.4.3\nNELM = 2\n" + HEADER
    osz = "       N       E                     dE             d eps       ncg    rms          rms(c)\n"
    for i, force in enumerate(forces, 1):
        text += frame(i, force, converged=i not in failures).replace(
            " ----\n free energy", " ----\n FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n free energy"
        )
        osz += SCF + f"  {i} F= -1.5 E0= -1.5 d E =-.1E-05\n"
    (folder / "OUTCAR").write_text(text + stop)
    (folder / "OSZICAR").write_text(osz + pending)


@pytest.fixture(scope="module")
def compute():
    yield from _compute_session({})


def _compute_session(env):
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(2)

        def call(folder, tool="vasp_recovery_advice", **opts):
            request = {"server": "vasp", "tool": tool, "arguments": {}}
            if tool in {"vasp_recovery_advice", "vasp_diagnose_convergence"}:
                case = "relax_progress" if opts.get("compact") else "tilted_relax"
                if opts.get("include_static_recommendation"):
                    case = "relax_static_selection"
                request = skill_example("chem-vasp-real-compute-runbook", tool, case=case)
            request["arguments"].update(workdir=str(folder), **opts)
            envelope = call_mcp_tool(server, "chem_compute_call_tool", request, next(ids))
            assert envelope.get("result"), envelope.get("error")
            return envelope["result"]

        yield call


def test_terminal_force_handoff_blocks_stale_mobile_atom_not_periodic_images(tmp_path, compute):
    run_files(tmp_path, [.4, .3, .2, .15, .1, .01])
    contcar = tmp_path / "CONTCAR"
    contcar.write_text(POSCAR.replace("0 0 .2", "1 0 .2"))
    matched = compute(tmp_path)
    assert matched["diagnosis"]["terminal_geometry_review"]["status"] == "matched"
    assert matched["diagnosis"]["trajectory_health"]["remaining_steps"]["status"] == "observed_converged"
    assert matched["restart_eligible"]
    contcar.write_text(POSCAR.replace("0 0 .2", ".45 0 .2"))
    stale = compute(tmp_path)
    d = stale["diagnosis"]
    assert d["convergence"]["status"] == "converged"
    assert d["failure_class"] == "converged_invalid_contcar"
    assert d["structure_issues"] == ["relaxation_final_force_geometry_mismatch"]
    review = d["terminal_geometry_review"]
    assert review["max_position_delta_atom_1based"] == 2
    assert review["max_position_delta_ang"] == pytest.approx(2.25)
    assert d["trajectory_health"]["remaining_steps"]["status"] != "observed_converged"
    assert "_terminal_frame" not in d["outcar_summary"]
    assert stale["trajectory_advice"]["action"] == "review_geometry"
    assert stale["recovery_evidence"]["geometry_for_review"] == "last_converged_geometry"
    assert stale["recovery_evidence"]["contcar_structure_and_constraints_valid"]
    assert stale["recovery_evidence"]["terminal_geometry_review"]["status"] == "needs_review"
    assert not stale["restart_eligible"] and stale["restart_mode"] == "not_restartable"
    plan = compute(tmp_path, "vasp_restart_plan")
    assert plan["status"] == "blocked" and "CONTCAR" not in plan["copy_files"]
    dry = compute(tmp_path, "prepare_vasp_restart", dry_run=True)
    assert dry["blockers"] == d["structure_issues"] and not dry["planned_file_ops"]
    assert (tmp_path / "POSCAR").read_text() == POSCAR
    contcar.write_text(POSCAR.replace("0 0 0 F F F", ".1 0 0 F F F"))
    moved = compute(tmp_path, compact=True)
    assert not moved["recovery_evidence"]["contcar_structure_and_constraints_valid"]
    assert not moved["restart_eligible"]
    # Without the ionic stop this could be an unevaluated next CG trial.
    run_files(tmp_path, [.4, .3], stop="General timing and accounting informations\n")
    contcar.write_text(POSCAR.replace("0 0 .2", ".45 0 .2"))
    trial = compute(tmp_path, "vasp_diagnose_convergence")
    assert trial["terminal_geometry_review"] is None and not trial["structure_issues"]


def test_short_review_separates_pending_contact_decline_and_oscillation(tmp_path, compute):
    run_files(tmp_path, [], stop="", pending=SCF)
    first = compute(tmp_path, compact=True)
    assert first["trajectory_advice"]["action"] == "observe"
    assert "stall" in first["recommendations"][0]
    assert first["diagnosis"]["iteration_limits"]["pending_at_configured_nelm"]
    assert first["diagnosis"]["trajectory_health"]["recent_force_frames"] == []
    run_files(tmp_path, [.6, .4, .3, .2, .15], stop="", pending=SCF)
    brief = compute(tmp_path, compact=True)
    full = compute(tmp_path)
    assert brief["trajectory_advice"] == full["trajectory_advice"]
    assert brief["trajectory_advice"]["action"] == "continue_monitoring"
    d = brief["diagnosis"]
    limits = d["iteration_limits"]
    assert limits["pending_electronic_steps"] == 2
    assert limits["force_frame_nelm_contacts"] == 5 and limits["force_frame_explicit_scf_failures"] == 0
    assert limits["nelm_limit_contacts"] in (None, 6)
    assert "electronic_history" not in d["oszicar_summary"]
    assert "segments" not in d["trajectory_health"]
    assert d["outcar_summary"]["source_sha256"] == full["diagnosis"]["outcar_summary"]["source_sha256"]
    latest = d["trajectory_health"]["recent_force_frames"][-1]
    assert latest["max_force_ev_per_ang"] == 9 and latest["active_max_force_ev_per_ang"] == .15
    assert latest["active_max_force_atom_1based"] == 2
    run_files(tmp_path, [.9, .7, .4, .6, .3, .5], stop="")
    out = tmp_path / "OUTCAR"
    out.write_text(out.read_text().replace("0 0 1 0 0 0.5", "0 0 1.7 0 0 0.5"))
    oscillation = compute(tmp_path, compact=True)
    assert oscillation["trajectory_advice"]["action"] == "review_optimizer"
    rows = oscillation["diagnosis"]["trajectory_health"]["recent_force_frames"]
    assert [r["ionic_iteration"] for r in rows] == [2, 3, 4, 5, 6]
    assert rows[-1]["max_displacement_atom_1based"] == 2
    assert rows[-1]["max_displacement_ang"] == pytest.approx(.7)
    out.write_text(out.read_text().replace("Iteration 6(", "Iteration 8("))
    gap = compute(tmp_path, compact=True)
    assert gap["diagnosis"]["iteration_limits"]["outcar_contiguous_force_frames"] == 1
    assert gap["trajectory_advice"]["action"] == "observe"


def test_explicit_final_scf_failure_and_recovered_history_are_different(tmp_path, compute):
    run_files(tmp_path, [.3, .2, .01], failures=(1,))
    assert compute(tmp_path, compact=True)["failure_class"] == "earlier_electronic_nonconvergence"
    run_files(tmp_path, [.3, .2, .01], failures=(2, 3))
    failed = compute(tmp_path, compact=True)
    assert failed["failure_class"] == "electronic_nonconvergence"
    assert failed["diagnosis"]["convergence"]["status"] == "not_converged"
    assert failed["diagnosis"]["trajectory_health"]["trailing_failed_streak"] == 2
    assert all("ALGO =" not in item for item in failed["recommendations"])
    out = tmp_path / "OUTCAR"
    out.write_text(out.read_text().replace("EDIFF was not reached (unconverged)", ""))
    unknown = compute(tmp_path, compact=True)
    assert unknown["diagnosis"]["iteration_limits"]["force_frame_unknown_scf"] == 2
    assert unknown["diagnosis"]["convergence"]["status"] == "unknown"


def test_unfinished_oszicar_does_not_replace_a_closed_outcar_or_absent_file(tmp_path, compute):
    run_files(tmp_path, [.5, .3, .01])
    osz = tmp_path / "OSZICAR"
    osz.write_text(SCF)
    mixed = compute(tmp_path, compact=True)
    assert mixed["failure_class"] == "output_alignment_unverified"
    assert "oszicar_newer_electronic_cycle_pending" in mixed["diagnosis"]["convergence"]["evidence"]["blockers"]
    osz.unlink()
    out_only = compute(tmp_path, compact=True)
    assert out_only["failure_class"] == "converged"
    limits = out_only["diagnosis"]["iteration_limits"]
    assert limits["force_frame_nelm_contacts"] == 3 and limits["pending_electronic_steps"] is None


def test_repeated_contacts_do_not_prove_failure_or_override_cross_log_conflicts(tmp_path, compute):
    run_files(tmp_path, [.6, .5, .3, .25, .01])
    initial = compute(tmp_path, compact=True)
    assert initial["failure_class"] == "converged"
    limits = initial["diagnosis"]["iteration_limits"]
    review = limits["nelm_contact_review"]
    assert review["contact_fraction"] == 1 and review["contacts_scf_converged"] == 5
    assert review["contacts_scf_failed"] == review["contacts_scf_unknown"] == 0
    log = tmp_path / "OSZICAR"
    clean = log.read_text()
    for bad, blocker in (
        (clean.replace("2 F=", "1 F="), "oszicar_contains_restarted_segments"),
        (clean.replace("5 F= -1.5", "5 F= ******"), "oszicar_final_energy_incomplete"),
        (clean.replace("   2    -1.50", "   3    -1.50"), "relaxation_oszicar_electronic_step_mismatch"),
    ):
        log.write_text(bad)
        result = compute(tmp_path, compact=True)
        assert result["failure_class"] == "output_alignment_unverified"
        d = result["diagnosis"]
        assert d["convergence"]["status"] == "unknown"
        assert blocker in d["convergence"]["evidence"]["blockers"]
        assert d["trajectory_health"]["remaining_steps"]["status"] != "observed_converged"
        assert d["iteration_limits"]["nelm_contact_review"] == review


def test_nelm_observations_do_not_bridge_gaps_or_require_incar(tmp_path, compute):
    run_files(tmp_path, [], stop="", pending=SCF)
    (tmp_path / "INCAR").unlink()
    first = compute(tmp_path, compact=True)["diagnosis"]["iteration_limits"]
    assert first["outcar_observed_nelm"] == 2 and first["configured_nelm"] is None
    assert first["nelm_contact_review"]["contact_fraction"] is None
    run_files(tmp_path, [.6, .5, .3, .25, .2], stop="", pending=SCF, failures=(4,))
    incar = tmp_path / "INCAR"
    incar.write_text(incar.read_text().replace("NELM=2", "NELM=60"))
    out = tmp_path / "OUTCAR"
    out.write_text(out.read_text().replace("Iteration 4(", "Iteration 7(").replace("Iteration 5(", "Iteration 8("))
    observed = compute(tmp_path, compact=True)["diagnosis"]["iteration_limits"]
    review = observed["nelm_contact_review"]
    assert review["source"] == "OUTCAR" and review["limit"] == 2 and review["configured_limit_differs"]
    assert review["observed_frames"] == 2 and review["recent_contact_iterations"] == [7, 8]
    assert review["contacts_scf_failed"] == review["contacts_scf_converged"] == 1
    assert observed["pending_electronic_steps"] == 2


def test_static_selection_is_bound_across_advice_recommendation_and_compilation(tmp_path, compute):
    parent = tmp_path / "relax"
    parent.mkdir()
    run_files(parent, [.4, .3, .2, .15, .1, .01])
    final = parent / "CONTCAR"
    checked = POSCAR.replace("\n", "\r\n").encode()
    final.write_bytes(checked)
    digest = hashlib.sha256(checked).hexdigest()
    assert "static_recommendation" not in compute(parent)
    result = compute(parent, include_static_recommendation=True)
    next_call = result["static_recommendation"]
    assert next_call["server"] == "vasp" and next_call["tool"] == "vasp_recommend_task_settings"
    args = dict(next_call["arguments"])
    assert args["expected_structure_sha256"] == digest
    assert args.pop("workdir") == str(parent)
    assert args["structure_path"] == "CONTCAR" and args["task_family"] == "static"
    args.update(periodic_boundary_flags=[True, True, False], maximum_reciprocal_spacing_inv_angstrom=.5)
    plan = compute(parent, next_call["tool"], **args)["application_plan"]
    preview = plan["preview_parameters"]
    assert preview["expected_structure_sha256"] == digest and preview["kpoints"] == [3, 3, 1]
    child = tmp_path / "static"
    assert compute(child, plan["preview_tool"], **preview)["status"] == "preview"
    # New bytes invalidate the selection, even if they describe equivalent positions.
    final.write_text(POSCAR)
    assert compute(parent, next_call["tool"], **args)["blockers"] == ["structure_identity_changed"]
    assert compute(child, plan["preview_tool"], **preview)["blockers"] == ["structure_identity_changed"]
    assert not child.exists()
    final.write_text(POSCAR.replace("0 0 .2", ".45 0 .2"))
    assert compute(parent, include_static_recommendation=True)["static_recommendation"] is None
    # Choosing an independent input file is not a claim of relaxation convergence.
    args.pop("expected_structure_sha256")
    assert compute(parent, next_call["tool"], **args)["status"] == "REVIEW"
    run_files(parent, [.4, .3, .2], stop="")
    assert compute(parent, include_static_recommendation=True)["static_recommendation"] is None


@pytest.fixture
def local_compute(tmp_path):
    yield from _compute_session({"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})


def test_selected_relaxed_site_projections_bind_static_and_dos_previews(tmp_path, local_compute):
    from chem_compute_vasp.calculation_analysis import incar_values

    parent = tmp_path / "relax"
    parent.mkdir()
    table = (
        " magnetization (x)\n # of ion      s      p      d      tot\n -----\n"
        " 1 0 0 1.27 1.27\n 2 0 0 -0.31 -0.31\n -----\n tot 0 0 0.96 0.96\n"
    )
    run_files(parent, [.4, .3, .2, .15, .1, .01], stop=table + STOP)
    incar, output = parent / "INCAR", parent / "OUTCAR"
    incar.write_text(incar.read_text() + "ISPIN = 2\nMAGMOM = 2 -1\n")
    output.write_text(output.read_text().replace(
        "NELM = 2", "ISPIN = 2\nnumber of ions NIONS = 2\nVRHFIN =Cu:\nVRHFIN =H:\nions per type = 1 1\nNELM = 2",
    ))
    (parent / "POSCAR").write_text(POSCAR.replace("0 0 .2", "0 0 .3"))
    original = {file: file.read_bytes() for file in parent.iterdir()}
    advice = local_compute(parent, compact=True, include_static_recommendation=True)
    followup = advice["static_recommendation"]
    args = dict(followup["arguments"])
    args.pop("workdir")
    args.update(periodic_boundary_flags=[True, True, False], maximum_reciprocal_spacing_inv_angstrom=.5)
    assert "expected_collinear_moments_mu_b" not in local_compute(
        parent, followup["tool"], **args,
    )["application_plan"]["preview_parameters"]
    # Existing bulk mappings are candidates, not an automatic seed selection.
    bulk = local_compute(parent, followup["tool"], **args, magnetic_order={
        "mode": "inherit_bulk", "bulk_workdir": str(parent), "bulk_site_map": [0, 1], "scale": 1,
    })
    candidate = bulk["recommendation"]["magnetic_order"]["candidates"][0]
    plan = bulk["application_plan"]
    proposed = plan["preview_parameters"]
    unselected = local_compute(tmp_path / "candidate", plan["preview_tool"], **proposed)
    assert "MAGMOM" not in incar_values(unselected["files"]["INCAR"]["content"])
    proposed["incar_overrides"].update(candidate["incar_overrides"])
    proposed["expected_collinear_moments_mu_b"] = candidate["moments_mu_b"]
    confirmed = local_compute(tmp_path / "candidate", plan["preview_tool"], **proposed)
    active = incar_values(confirmed["files"]["INCAR"]["content"])
    assert active["MAGMOM"] == "1.27 -0.31" and active["ISPIN"] == "2"
    args["magnetic_order"] = {
        "mode": "relaxed_sites",
        "expected_source_outcar_sha256": advice["diagnosis"]["outcar_summary"]["source_sha256"],
    }
    for target in ("static", "dos"):
        args["task_family"] = target
        selected = local_compute(parent, followup["tool"], **args)
        plan = selected["application_plan"]
        preview = plan["preview_parameters"]
        assert preview["expected_collinear_moments_mu_b"] == [1.27, -.31]
        assert preview["task_family"] == target and "electronic_next" not in plan
        child = tmp_path / target
        result = local_compute(child, plan["preview_tool"], **preview)
        assert result["status"] == "preview"
        assert not child.exists()
        altered = dict(preview, write=True, incar_overrides={"ISPIN": 2, "MAGMOM": "-0.31 1.27"})
        rejected = local_compute(child, plan["preview_tool"], **altered)
        assert rejected["blockers"] == ["magmom_mismatch_at_zero_based_site:0"]
        assert not child.exists()
        reasons = {
            "NSW": "离子已达到弛豫停止条件。固定末帧不做离子步。",
            "ENCUT": "用模板的 400 eV 测试交接。仍须对照实际赝势并检验截断能。",
            "EDIFF": "以模板的 1E-5 eV 试算电子收敛。待检查投影稳定性。",
            "ISMEAR": "使用高斯展宽作为试算起点。还需核对占据。",
            "SIGMA": "用 0.05 eV 作小展宽起点。待核对网格依赖。",
            "ISPIN": "沿用母计算的两通道共线自旋设置。",
            "MAGMOM": "保留母计算末步两个位点的有符号投影顺序用于磁对称性。",
            "LWAVE": "在静态阶段保留波函数。便于后续复核。",
            "LCHARG": "静态阶段输出自洽密度。" if target == "static" else "固定密度阶段不重写源密度。",
            "LORBIT": "DOS 阶段需要逐原子分波投影。",
            "NEDOS": "试用 2001 个能量点。仍需核对峰宽与能量范围。",
            "ICHARG": "DOS 使用固定密度。必须另行提供核对过的自旋极化 CHGCAR。",
        }
        preview["parameter_reasons"] = {k: reasons[k] for k in result["missing_incar_parameter_reasons"]}
        published = local_compute(child, plan["preview_tool"], **dict(preview, write=True))
        assert published["status"] == "partial", published.get("blockers")  # POTCAR is deferred
        assert (child / "POSCAR").read_bytes() == original[parent / "CONTCAR"]
        actual = incar_values((child / "INCAR").read_text())
        assert actual["MAGMOM"] == "1.27 -0.31" and actual["ISPIN"] == "2"
        assert actual["NSW"] == "0"
        if target == "dos":
            assert actual["ICHARG"] == "11"
            assert "fixed_density_dos_requires_matching_spin_polarized_chgcar" in selected["warnings"]
            assert not (child / "CHGCAR").exists()
    assert {file: file.read_bytes() for file in parent.iterdir()} == original
    for text, reason in (
        (output.read_text() + "\n", "magnetic_source_outcar_changed"),
        (output.read_text().replace("ISPIN = 2", "ISPIN = 2\nLSORBIT = T"), "final_collinear_magnetization_table_required"),
        (output.read_text().replace("VRHFIN =Cu:", "VRHFIN =H:"), "magnetic_source_species_mismatch"),
        (output.read_text().replace(table, ""), "final_collinear_magnetization_table_required"),
    ):
        output.write_text(text)
        if reason != "magnetic_source_outcar_changed":
            args["magnetic_order"]["expected_source_outcar_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        rejected = local_compute(parent, followup["tool"], **args)
        assert rejected["recommendation"]["magnetic_order"] == {"status": "unavailable", "reason": reason}
        assert rejected["application_plan"]["preview_parameters"] is None


def test_short_review_locates_earlier_failure_atom_and_missing_poscar(tmp_path):
    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server

    def call(request):
        response = load_chem_mcp_server().chem_compute_call_tool({**request, "execution_mode": "assist"})
        assert response["call_status"] == "ok", response.get("error")
        return response["result"]

    run_files(tmp_path, [.93, .76, .72, .68, .43, .34, .21, .1, .07, .02], failures=(2,))
    out = tmp_path / "OUTCAR"
    text = out.read_text().replace("0 0 1 0 0 0.76", "0.4 0 1 0 0 0.76")
    out.write_text(text)
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_recovery_advice", case="relax_progress")
    request["arguments"]["workdir"] = str(tmp_path)
    short = call(request)
    assert short["failure_class"] == "earlier_electronic_nonconvergence"
    review = short["step_review"]
    assert review["explicit_scf_failures"]["inclusive_ranges"] == [[2, 2]]
    assert review["nelm_contacts"]["inclusive_ranges"] == [[1, 10]]
    [failed] = review["frames"]
    assert failed["ionic_iteration"] == 2 and failed["scf_converged"] is False
    assert failed["max_force_atom_1based"] == 1 and failed["active_max_force_atom_1based"] == 2
    assert failed["max_displacement_atom_1based"] == 2 and failed["max_displacement_ang"] == pytest.approx(.4)
    assert "TOTAL-FORCE" in text.splitlines()[failed["force_table_line"] - 1]
    request["arguments"]["ionic_iterations"] = [2, 10, 11]
    selected = call(request)
    assert selected["trajectory_advice"] == short["trajectory_advice"]
    assert selected["step_review"]["outside_window_or_missing"] == [11]
    recovered = selected["step_review"]["frames"][-1]
    assert recovered["scf_converged"] and recovered["nelm_contact"]
    assert recovered["active_max_force_ev_per_ang"] == pytest.approx(.02)
    original = tmp_path / "original.vasp"
    (tmp_path / "POSCAR").rename(original)
    (tmp_path / "INCAR").unlink()
    only_outputs = call(request)["step_review"]
    assert only_outputs["active_force_limitation"] == "original_poscar_missing"
    assert only_outputs["frames"][0]["active_max_force_ev_per_ang"] is None
    follow = only_outputs["follow_up"]
    follow["arguments"][follow["required_additional_argument"]] = str(original)
    full = call({key: follow[key] for key in ("server", "tool", "arguments")})
    assert full["outcar_summary"]["active_max_force_ev_per_ang"] == pytest.approx(.02)
    # A second run's iteration 2 is not the first run's iteration 2.
    out.write_text(text + text)
    restarted = call(request)["step_review"]
    assert restarted["frames"][0]["force_table_line"] == failed["force_table_line"] + len(text.splitlines())


def test_step_review_binds_force_peak_to_reordered_shared_element(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from packages.chem_compute_core.tests._mcp_router_helpers import (
        load_chem_mcp_server,
        load_mcp_module,
    )

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))

    def call(tool, **arguments):
        response = load_chem_mcp_server().chem_compute_call_tool({
            "server": tool.split("_")[0], "tool": tool, "arguments": arguments, "execution_mode": "assist",
        })
        assert response["call_status"] == "ok", response.get("error")
        return response["result"]

    slab = project / "POSCAR.slab"
    slab.write_text(
        "O-containing support\n1\n12 0 0\n0 12 0\n2 0 24\nO Cu\n1 2\n"
        "Selective dynamics\nCartesian\n3 3 4 T F F\n6 3 4 T T T\n2 2 2 F F F\n"
    )
    oh = project / "OH.xyz"
    oh.write_text("2\nOH\nO 0 0 0\nH 0 0 1\n")
    built = call(
        "structure_build_adsorption_sites", slab_path=str(slab), adsorbate_path=str(oh),
        output_dir=str(project / "poses"), height=1.8,
        placement=dict(
            site_indices=[0], molecule_index=0, molecule_axis=[0, 0, 1], direction="surface_normal",
        ),
    )
    manifest = Path(built["manifest_path"])
    candidate = built["candidates"][0]
    assert candidate["adsorbate_indices"] == [1, 4]
    content = Path(candidate["path"]).read_bytes()
    (project / "POSCAR").write_bytes(content)
    parsed = load_mcp_module("servers.structure_poscar")._parse_poscar_bytes(content)
    (project / "INCAR").write_text("IBRION=2\nNSW=5\nEDIFFG=-0.01\nNELM=2\n")
    text = "vasp.6.4\nNELM = 2\nIBRION = 2\nNSW = 5\nEDIFFG = -0.01\n"
    text += "".join(f" VRHFIN ={symbol}:\n" for symbol in parsed["symbols"])
    text += " ions per type = " + " ".join(map(str, parsed["counts"])) + "\n NIONS = 5\n"
    text += "direct lattice vectors reciprocal lattice vectors\n12 0 0\n0 12 0\n2 0 24\n"
    text += " position of ions in fractional coordinates (direct lattice)\n"
    text += "".join(" ".join(map(str, row)) + "\n" for row in parsed["fractional"])
    for step in (1, 2):
        text += f" Iteration {step}( 1)\n Iteration {step}( 2)\n aborting loop because EDIFF is reached\n"
        text += " POSITION TOTAL-FORCE\n ---\n"
        for i, (x, y, z) in enumerate(parsed["cartesian"]):
            shift = 0.3 if step == 2 and i == 4 else 0
            # Row 1 is x-only, row 4 is frozen. Row 2 is the adsorbed O.
            force = [2, .4, .2, 9, .1][i]
            text += f" {x} {y} {z+shift} 0 0 {force}\n"
        text += " ---\n free energy TOTEN = -3 eV\n"
    out = project / "OUTCAR"
    out.write_text(text)
    name = "vasp_recovery_advice"
    for query in ("结构优化 卡住", "弛豫 电子步", "NELM 活动力", "OSZICAR OUTCAR CONTCAR"):
        catalog = load_chem_mcp_server().chem_compute_list_tools(
            {"server": "vasp", "query": query, "detail": "index"}
        )
        assert name in {tool["name"] for tool in catalog["tools"]}
    args = skill_example("chem-vasp-real-compute-runbook", name, case="relax_selected_step")["arguments"]
    args["workdir"] = str(project)
    assert project / args["candidate_manifest_path"] == manifest
    report = call(name, **args)
    review = report["step_review"]
    [selected] = review["frames"]
    assert selected["max_force_atom_1based"] == 4
    assert selected["active_max_force_atom_1based"] == 2
    assert selected["max_displacement_atom_1based"] == 5
    mapping = review["atom_mapping"]
    assert mapping["status"] == "initial_rows_matched", mapping
    assert mapping["atom_identity_map_sha256"] == candidate["atom_identity_map_sha256"]
    atoms = {item["poscar_row_1based"]: item for item in mapping["atoms"]}
    assert atoms[2]["role"] == "adsorbate" and atoms[2]["source_atom_1based"] == 1
    assert atoms[4]["role"] == "substrate" and atoms[4]["source_atom_1based"] == 3
    assert atoms[5]["element"] == "H" and atoms[5]["source_atom_1based"] == 2
    damaged = json.loads(manifest.read_text())
    damaged["candidates"][0]["atom_identity_map"][1]["source_atom_index"] = 99
    manifest.write_text(json.dumps(damaged))
    unbound = call("vasp_recovery_advice", **args)
    assert unbound["trajectory_advice"] == report["trajectory_advice"]
    assert unbound["step_review"]["atom_mapping"]["candidate_mapping"] == "unverified"
    assert all("source_atom_1based" not in row for row in unbound["step_review"]["atom_mapping"]["atoms"])
    # The same species and atom count do not establish the same starting geometry.
    prefix, marker, rest = text.partition("position of ions in fractional coordinates (direct lattice)\n")
    out.write_text(prefix + marker + "0.9 0.2 0.3\n" + rest.split("\n", 1)[1])
    mismatch = call("vasp_recovery_advice", **args)["step_review"]["atom_mapping"]
    assert "atoms" not in mismatch and mismatch["reason"] == "outcar_poscar_initial_geometry_mismatch"


def test_static_parent_input_options_survive_directory_change_and_site_seed(tmp_path, local_compute):
    from chem_compute_vasp.calculation_analysis import incar_values
    from pymatgen.io.vasp.inputs import Kpoints

    parent = tmp_path / "archive" / "relax-B"
    parent.mkdir(parents=True)
    table = (
        " magnetization (x)\n # of ion      s      p      d      tot\n -----\n"
        " 1 0 0 1.27 1.27\n 2 0 0 -0.31 -0.31\n -----\n tot 0 0 0.96 0.96\n"
    )
    run_files(parent, [.4, .3, .2, .15, .1, .01], stop=table + STOP)
    params = (
        "ENCUT = 530\nLDAU = T\nLDAUTYPE = 2\nLDAUL = 2 -1\nLDAUU = 4.1 0\n"
        "LDAUJ = 0 0\nISPIN = 2\n"
    )
    incar, output, grid = (parent / name for name in ("INCAR", "OUTCAR", "KPOINTS"))
    incar.write_bytes((incar.read_text() + params + "LMAXMIX=4;MAGMOM=1 -0.2\n").replace("\n", "\r\n").encode())
    output.write_text(output.read_text().replace(
        "NELM = 2", params + "number of ions NIONS = 2\nVRHFIN =Cu:\nVRHFIN =H:\nions per type = 1 1\n"
        "generate k-points for: 8 6 1\nk-points in reciprocal lattice and weights:\n"
        "0.0625 0.08333333 0 1\n\nNELM = 2",
    ))
    grid.write_text("MP\n0\nMonkhorst-Pack\n8 6 1\n0 0 0\n")
    # One partially fixed atom in addition to the fixed support.
    for name in ("POSCAR", "CONTCAR"):
        (parent / name).write_text(POSCAR.replace("T T T", "F T T"))
    original = {file: file.read_bytes() for file in parent.iterdir()}
    advice = local_compute(parent, compact=True, include_static_recommendation=True)
    review = advice["static_input_review"]
    assert "MAGMOM" not in str(advice["diagnosis"])
    assert review["incar_sha256"] == hashlib.sha256(original[incar]).hexdigest()
    assert review["grid_option"]["sha256"] == hashlib.sha256(original[grid]).hexdigest()
    assert review["grid_option"]["status"] == "outcar_grid_consistent"
    assert review["initial_magmom_declared"] and review["separate_choices"]["ISPIN"] == "2"
    option = review["method_option"]
    assert "ENCUT" in option["outcar_checked"] and "LMAXMIX" in option["input_only"]
    assert not set(option["incar_overrides"]).intersection({"MAGMOM", "ISPIN", "NSW", "IBRION", "EDIFFG"})

    followup = advice["static_recommendation"]
    args = dict(followup["arguments"])
    assert args.pop("workdir") == str(parent)
    assert args["expected_structure_sha256"] == review["expected_structure_sha256"]
    plan = local_compute(
        parent, followup["tool"], **args, periodic_boundary_flags=[True, True, False],
        maximum_reciprocal_spacing_inv_angstrom=.5,
        magnetic_order={"mode": "relaxed_sites", "expected_source_outcar_sha256": review["source_outcar_sha256"]},
    )["application_plan"]
    preview = plan["preview_parameters"]
    assert "LDAU" not in preview["incar_overrides"] and preview["kpoints"] == [3, 3, 1]
    preview.update(review["grid_option"]["preview_parameters"])
    preview["incar_overrides"].update(option["incar_overrides"])
    child = tmp_path / "selected"
    result = local_compute(child, plan["preview_tool"], **preview)
    assert result["status"] == "preview" and not child.exists()
    preview["parameter_reasons"] = {
        key: f"合成示例核对静态任务的 {key} 选择与预览一致。" for key in result["missing_incar_parameter_reasons"]
    }
    written = local_compute(child, plan["preview_tool"], **dict(preview, write=True))
    assert written["status"] == "partial"  # no potential file
    assert (child / "POSCAR").read_bytes() == original[parent / "CONTCAR"]
    active = incar_values((child / "INCAR").read_text())
    assert active["MAGMOM"] == "1.27 -0.31" and active["ISPIN"] == "2" and active["NSW"] == "0"
    assert option["incar_overrides"].items() <= active.items()
    generated = Kpoints.from_file(child / "KPOINTS")
    assert generated.style.name == "Monkhorst" and list(generated.kpts[0]) == [8, 6, 1]
    assert {file: file.read_bytes() for file in parent.iterdir()} == original

    # A different task's grid cannot be presented as this run's reusable input.
    grid.write_text("Gamma\n0\nGamma\n8 6 1\n0 0 0\n")
    mismatch = local_compute(parent, include_static_recommendation=True)
    assert mismatch["static_recommendation"] is None and "static_input_review" not in mismatch
    grid.unlink()
    no_grid = local_compute(parent, include_static_recommendation=True)
    assert no_grid["static_input_review"]["grid_option"] == {"status": "not_available"}


def test_unnumbered_force_table_cannot_reuse_previous_scf_evidence(tmp_path, compute):
    run_files(tmp_path, [.3, .01], stop="")
    out = tmp_path / "OUTCAR"
    # A partial log can retain the last force table but lose its SCF section.
    first, _, second = out.read_text().partition("Iteration 2( 1)")
    out.write_text(first + " POSITION" + second.partition(" POSITION")[2])
    health = compute(tmp_path, "vasp_diagnose_convergence")["trajectory_health"]
    segment = health["segments"][-1]
    last = segment["frames"][-1]
    assert health["complete_steps"] == 2
    assert last["ionic_iteration"] is None
    assert last["scf_iterations"] is None and last["scf_converged"] is None
    assert health["endpoint_scf_converged"] is None
    assert segment["unknown_scf_steps"] == 1
    assert segment["nelm_contact_steps"] is None
    assert segment["steps_below_negative_ediffg"]["active_max_force_ev_per_ang"] == 1
    assert segment["scf_converged_steps_below_negative_ediffg"]["active_max_force_ev_per_ang"] == 0


def test_outcar_only_prefix_keeps_unfinished_scf_separate_from_mobile_force_window(tmp_path, compute):
    run_files(tmp_path, [.6, .4, .3, .2, .15], stop="")
    (tmp_path / "OSZICAR").unlink()
    (tmp_path / "CONTCAR").unlink()
    out = tmp_path / "OUTCAR"
    prefix = out.read_text()
    brief = compute(tmp_path, compact=True, adsorbate_indices_1based=[2])
    assert brief["failure_class"] == "partial_progress"
    assert brief["trajectory_advice"]["action"] == "continue_monitoring"
    assert "declining" in brief["recommendations"][0]
    observed = brief["diagnosis"]["trajectory_health"]
    assert observed["outcar_iteration_without_force_frame"] is None
    frame = observed["recent_force_frames"][-1]
    assert frame["adsorbate_active_max_ev_per_ang"] == .15
    assert frame["adsorbate_nearest_other"]["distance_ang"] == pytest.approx(1)
    assert frame["substrate_motion"]["fixed_max_displacement_ang"] == 0
    assert frame["active_max_force_region"] == "adsorbate"

    tail = "Iteration 6( 1)\nIteration 6( 2)\n"
    for suffix, state in (
        ("", None),
        ("aborting loop because EDIFF is reached\nPOSITION TOTAL-FORCE\n----\n0 0 0 0 0 0\n", True),
        ("aborting loop because EDIFF was not reached\n", False),
    ):
        out.write_text(prefix + tail + suffix)
        pending = compute(tmp_path, compact=True, adsorbate_indices_1based=[2])
        diagnosis = pending["diagnosis"]
        health = diagnosis["trajectory_health"]
        assert health["outcar_iteration_without_force_frame"] == {
            "ionic_iteration": 6, "electronic_iteration": 2, "scf_converged": state,
        }
        assert health["endpoint_scf_converged"] is None and not health["latest_frame_confirmed"]
        assert health["complete_steps"] == 5 and health["progress"] == observed["progress"]
        assert diagnosis["iteration_limits"]["force_frame_explicit_scf_failures"] == 0
        assert pending["trajectory_advice"]["action"] == "observe"
        assert pending["trajectory_advice"]["advisory_only"] and not pending["restart_eligible"]
        if state is None:
            assert "stall" in pending["recommendations"][0]
        if state:
            assert "force table" in pending["recommendations"][0]


def test_fixed_atom_force_is_not_an_active_peak_or_a_stop_when_mask_conflicts(tmp_path, compute):
    run_files(tmp_path, [.4, .01])
    tool = "vasp_diagnose_convergence"
    outcar = tmp_path / "OUTCAR"
    # Equivalent periodic images do not count as motion along a frozen direction.
    outcar.write_text(outcar.read_text().replace("0 0 0 9 0 0", "5 0 0 9 0 0"))
    matched = compute(tmp_path, tool)
    raw = matched["outcar_summary"]
    assert raw["max_force_ev_per_ang"] == 9 and raw["max_force_atom_1based"] == 1
    assert raw["active_max_force_ev_per_ang"] == .01 and raw["active_max_force_atom_1based"] == 2
    assert matched["convergence"]["status"] == "converged"
    contcar = tmp_path / "CONTCAR"
    contcar.write_text(POSCAR.replace("F F F", "T T T"))
    changed = compute(tmp_path, tool)
    assert changed["convergence"]["status"] == "unknown"
    assert changed["outcar_summary"]["force_constraint_conflicts"] == ["selective_dynamics_mask_changed"]
    contcar.unlink()
    outcar.write_text(outcar.read_text().replace("5 0 0 9 0 0", "5.1 0 0 9 0 0"))
    conflict = compute(tmp_path, tool)
    raw = conflict["outcar_summary"]
    assert raw["fixed_coordinate_conflict_atom_1based"] == 1
    assert raw["max_force_ev_per_ang"] == 9
    assert raw["active_max_force_ev_per_ang"] is None and raw["poscar_projected_max_force_ev_per_ang"] == .01
    assert conflict["trajectory_health"]["endpoint_force_below_negative_ediffg"] is None
    assert conflict["trajectory_health"]["trajectory_advice"]["action"] == "review_geometry"
    assert conflict["failure_class"] == "force_constraints_unverified"
    assert conflict["convergence"]["status"] == "unknown"


def test_explicit_species_conflict_invalidates_partition_not_indexed_motion(tmp_path, compute):
    run_files(tmp_path, [.4, .01])
    out = tmp_path / "OUTCAR"
    source = out.read_text().replace("0 0 1 0 0 0.4", "0 0 1.1 0 0 0.4")
    opts = dict(adsorbate_indices_1based=[2], surface_normal=[0, 0, 1])

    def diagnose(elements, **extra):
        header = "".join(f"VRHFIN ={symbol}:\n" for symbol in elements) + "ions per type = 1 1\n"
        out.write_text(source.replace("NELM =", header + "NELM ="))
        return compute(tmp_path, "vasp_diagnose_convergence", **opts, **extra)

    for labels in (["Cu", "H"], ["H"]):
        result = diagnose(labels)
        assert not result["structure_issues"]
        assert result["convergence"]["status"] == "converged"
        frame = result["trajectory_health"]["segments"][-1]["frames"][-1]
        assert frame["adsorbate_active_max_ev_per_ang"] == .01
        assert frame["substrate_motion"]["fixed_max_displacement_ang"] == 0

    for labels in (["Ni", "H"], ["H", "Cu"]):
        result = diagnose(labels, include_force_reference=True)
        assert result["structure_issues"] == ["outcar_poscar_species_mismatch"]
        assert result["convergence"]["status"] == "unknown"
        raw = result["outcar_summary"]
        assert raw["species_conflict"] == {"first_atom_1based": 1, "poscar": "Cu", "outcar_vrhfin": labels[0]}
        assert raw["active_max_force_ev_per_ang"] is None
        assert raw["force_history"][-1]["active_max_force_atom_1based"] is None
        health = result["trajectory_health"]
        assert health["trajectory_advice"]["action"] == "review_geometry"
        assert health["first_force_reference"] is health["last_converged_geometry"] is None
        last = health["segments"][-1]["frames"][-1]
        assert last["partition_unavailable"] == "outcar_poscar_species_mismatch"
        assert not any(k.startswith(("active_max_force_region", "fixed_", "adsorbate_", "substrate_")) for k in last)
        assert last["max_force_ev_per_ang"] == 9 and last["scf_converged"] is True
        assert last["max_displacement_ang"] == pytest.approx(.1)
        assert last["free_energy_ev"] == -1.5
        advice = compute(tmp_path, compact=True, adsorbate_indices_1based=[2])
        assert advice["diagnosis"]["outcar_summary"]["species_conflict"] == raw["species_conflict"]
        assert not advice["restart_eligible"]


def test_static_spin_candidates_separate_seed_values_from_restart_controls(tmp_path, local_compute):
    from chem_compute_vasp.calculation_analysis import incar_values

    parent = tmp_path / "relax"
    parent.mkdir()
    run_files(parent, [.4, .3, .2, .15, .1, .01])
    (parent / "POSCAR").write_text(POSCAR.replace("0 0 .2", "0 0 .3"))
    followup = local_compute(parent, compact=True, include_static_recommendation=True)["static_recommendation"]
    args = dict(followup["arguments"])
    args.pop("workdir")
    rec = local_compute(
        parent, followup["tool"], **args, periodic_boundary_flags=[True, True, False],
        maximum_reciprocal_spacing_inv_angstrom=.5,
        magnetic_order={"mode": "site_groups", "site_groups": [
            {"symbol": "Cu", "indices": [0], "moment_mu_b": 2},
            {"symbol": "H", "indices": [1], "moment_mu_b": 1},
        ]},
    )
    plan = rec["application_plan"]
    candidates = rec["recommendation"]["magnetic_order"]["candidates"]
    for candidate, seed in zip(candidates, ("2 1", "2 -1"), strict=True):
        child = tmp_path / candidate["name"]
        child.mkdir()
        for name in ("CHGCAR", "WAVECAR"):
            (child / name).write_text("placeholder")
        params = dict(plan["preview_parameters"], expected_collinear_moments_mu_b=candidate["moments_mu_b"])
        for overrides, expected in (
            (candidate["incar_overrides"], "independent_spin_start_not_explicit"),
            (dict(candidate["incar_overrides"], ISTART=1, ICHARG=0), "review_magnetic_checkpoint"),
            (dict(candidate["incar_overrides"], ISTART=0, ICHARG=1), "review_magnetic_checkpoint"),
            (candidate["fresh_start_overrides"], "fresh_start_requested"),
        ):
            params["incar_overrides"] = overrides
            preview = local_compute(child, plan["preview_tool"], **params)
            assert preview["status"] == "preview"
            assert preview["spin_start_review"]["status"] == expected
            incar = preview["files"]["INCAR"]["content"]
            tags = incar_values(incar)
            assert tags["MAGMOM"] == seed and tags["ISPIN"] == "2"
            if expected == "fresh_start_requested":
                assert (tags["ISTART"], tags["ICHARG"]) == ("0", "2")
            else:
                assert expected in preview["warnings"]
            assert all((child / name).read_text() == "placeholder" for name in ("CHGCAR", "WAVECAR"))
        assert not (child / "INCAR").exists()
        (child / "POSCAR").write_bytes((parent / "CONTCAR").read_bytes())
        (child / "INCAR").write_text("ISTART=1\n" + incar)
        review = local_compute(child, "vasp_validate_input_set", expected_collinear_moments_mu_b=candidate["moments_mu_b"])
        assert review["input_settings"]["collinear_seed_matches"]
        assert "conflicting_spin_start_tags" in review["warnings"]


def test_terminal_cell_change_needs_same_segment_effective_isif(tmp_path, compute):
    from .test_relaxation_progress import CELL

    run_files(tmp_path, [.4, .01])
    incar = tmp_path / "INCAR"
    incar.unlink()
    (tmp_path / "CONTCAR").write_text(POSCAR.replace("5 0 0", "6 0 0"))
    path = tmp_path / "OUTCAR"
    before, _, after = path.read_text().rpartition(" POSITION")
    changed = before + CELL.replace("5 0 0", "6 0 0") + " POSITION" + after
    native = " ISIF = 3 stress and relaxation\n"

    def review(record, log=changed):
        path.write_text(log.replace("IBRION = 2\n", "IBRION = 2 ionic relax\n" + record))
        return compute(tmp_path, "vasp_diagnose_convergence")["terminal_geometry_review"]

    output_only = review(native)
    assert output_only["status"] == "matched"
    assert output_only["cell_policy"] == {"declared_isif": None, "outcar_segment_isif": "3"}
    assert "relaxation_final_outcar_cell_missing" in review(native, before + " POSITION" + after)["blockers"]
    incar.write_text("IBRION=2\nISIF=3\n")
    assert review(native)["status"] == "matched"
    stale = review(native.replace("3", "2"))
    assert {"effective_setting_mismatch:ISIF", "structure_cell_changed"} <= set(stale["blockers"])
    for ambiguous in ("", "ISIF = 3\n", native * 2):
        assert "relaxation_cell_policy_unverified" in review(ambiguous)["blockers"]
    assert review(native, changed * 2) is None
