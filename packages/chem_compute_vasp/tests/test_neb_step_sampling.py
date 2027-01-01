"""Measured NEB timing is meaningful only across matched image steps."""

import pytest
from chem_compute_vasp.neb_band import diagnose_band
from chem_compute_vasp.neb_band_reader import read_band
from chem_compute_vasp.neb_progress import advancement, image_progress, summarize_band
from chem_compute_vasp.neb_runtime import job_log_progress, measured_layout

from .test_neb_band import band as band

HEADER = " vasp.6.2.1\n executed on Linux\n"
END = " General timing and accounting informations\n Voluntary context switches: 5\n"


def _log(step, seconds):
    return (
        f" Iteration {step}( 1)\n POSITION TOTAL-FORCE\n ---\n 2 0 0 0.3 0 0\n 8 8 8 0 0 0\n ---\n"
        f" total drift: 0 0 0\n free energy TOTEN = -{step} eV\n NEB: Tangent\n"
        f" FORCES: max atom, RMS 0.3 0.01\n LOOP+: cpu time 8: real time {seconds}\n"
    )


def _setup(band):
    for name, values in (("01", [8, 2]), ("02", [1, 6])):
        (band / name / "OUTCAR").write_text(HEADER + _log(1, values[0]) + _log(2, values[1]) + END)


@pytest.mark.parametrize("fault", ["truncated", "restarted", "duplicate", "invalid", "missing", "newer"])
def test_compare_only_synchronized_steps(band, fault):
    _setup(band)
    initial = diagnose_band(read_band(band))
    assert initial["timing"]["mean_step_max_seconds"] == 7
    assert initial["timing"]["last_step"] == 2
    assert initial["timing"]["slowest_counts"] == {"01": 1, "02": 1}
    old, latest = initial["band_history"]
    assert old["slowest_images"] == ["01"] and latest["slowest_images"] == ["02"]
    assert old["fastest_images"] == ["02"] and latest["fastest_images"] == ["01"]
    assert latest["step_max_seconds"] == 6
    path = band / "02/OUTCAR"
    text = path.read_text()
    if fault == "truncated":
        text = text[:-4]
    elif fault == "restarted":
        text = text + text
    elif fault == "newer":
        text += " Iteration 3( 1)\n"
    elif fault == "duplicate":
        text = text.replace(END, " LOOP+: cpu time 1: real time 1\n" + END)
    elif fault == "invalid":
        text = text.replace("real time 6", "real time 6x")
    else:
        text = text.replace("LOOP+: cpu time 8: real time 6", "LOOP: cpu time 8: real time 6")
    path.write_text(text)
    result = diagnose_band(read_band(band))
    assert result["images"][1]["energy_ev"] == -2
    if fault in {"truncated", "restarted", "newer"}:
        assert result["timing"]["all_logs_closed"] is False
        if fault == "restarted":
            assert result["images"][1]["outcar_run"] == "multiple_runs"
            with pytest.raises(ValueError, match="multiple_runs"):
                read_band(band, restart=True)
    else:
        assert result["timing"]["mean_step_max_seconds"] is None
        assert "slowest_images" not in result["band_history"][-1]
        assert result["band_history"][0]["step_max_seconds"] == 8


@pytest.mark.parametrize("source", ["OUTCAR", "OSZICAR"])
def test_same_nominal_step_cannot_hide_a_restart(band, source):
    _setup(band)
    path = band / "01" / source
    text = path.read_text()
    path.write_text(text + text)
    assert diagnose_band(read_band(band))["force_ratio"] is None
    with pytest.raises(ValueError, match="multiple_runs"):
        read_band(band, restart=True)


def sample(scf, *, stamp=1):
    rows = [
        image_progress(f"{i:02d}", {"OSZICAR": f"DAV: {step} -3\n", "OUTCAR": f" LOOP: cpu time 1: real time {i}\n"},
                       False)
        for i, step in enumerate(scf, 1)
    ]
    return dict(**summarize_band(rows), allocation_epoch="abc", observed_at_ns=stamp,
                job_id="10", image_sequence_verified=True)


def test_consecutive_snapshots_do_not_compare_different_iterations_or_jobs():
    before = sample([2]*8)
    after = sample([3, 4]*4, stamp=2)
    assert "slowest_last_loop_images" not in after
    measured = advancement(before, after)
    assert measured["all_advanced"] and measured["least_scf_advance_images"] == ["01", "03", "05", "07"]
    assert measured["most_scf_advance_images"] == ["02", "04", "06", "08"]
    for item in before, after:
        item["images"][0]["job_id"] = "11"
    assert not advancement(before, after)["all_advanced"]


def test_torn_scf_cannot_prove_zero_completed_or_advancement():
    before = sample([1])
    for text in ("DAV: 1 -2\nCG : 2 ****\n", "DAV: 2 -3", "DAV: 2 -3e+\n", "DAV: 1 -3\nDAV: 2 ****\n"):
        row = image_progress("01", {"OSZICAR": text}, False)
        assert row["completed_ionic_steps"] is None
        assert row["errors"]
        assert not advancement(before, {**sample([2], stamp=2), "images": [row]})["all_advanced"]


@pytest.mark.parametrize("logs", [
    {"OSZICAR": "DAV: 1 -1\nDAV: 1 -2\nCG : 3 -3\n"},
    {"OSZICAR": "DAV: 1 -1\nDAV: 5 -2\nDAV: 1 -3\nDAV: 3 -4\n"},
    {"OSZICAR": "DAV: 1 -1\nRMM: 3 -2\n", "OUTCAR": "Iteration 1(4)\nIteration 1(1)\n"},
    {"OSZICAR": "DAV: 3 -2\n", "OUTCAR": "Iteration 1(2)\n vasp.6.1\n"},
    {"OSZICAR": "DAV: 3 -2\n", "OUTCAR": "Iteration 2(1)\n"},
])
def test_advancement_excludes_reset_or_ambiguous_early_cycle(logs):
    after = sample([3], stamp=2)
    row = image_progress("01", logs, False)
    assert row["errors"]
    assert not advancement(sample([1]), {**after, "images": [row]})["all_advanced"]


def test_previous_electronic_timing_is_not_the_latest_iteration():
    rows = [image_progress(name, {"OSZICAR": "DAV: 2 -2\n", "OUTCAR":
        "Iteration 1(1)\n LOOP: cpu time 1: real time 3\n Iteration 1(2)\n"}, False)
            for name in ("01", "02")]
    assert "slowest_last_loop_images" not in summarize_band(rows)


def test_snapshot_iteration_tags_must_match_for_speed():
    rows = [image_progress(f"{i:02d}", {"OSZICAR": "1 F= -2 E0= -2\n", "OUTCAR":
        f"Iteration 1({i})\n LOOP: cpu time 1: real time 3\n"}, False) for i in (1, 2)]
    assert "slowest_last_loop_images" not in summarize_band(rows)


def test_native_envelope_after_a_previous_tail_cannot_prove_closure(band):
    _setup(band)
    path = band / "01/OUTCAR"
    path.write_text(_log(1, 7) + END + path.read_text())
    result = diagnose_band(read_band(band))
    assert not result["timing"]["all_logs_closed"]
    assert result["images"][0]["outcar_run"] == "multiple_runs"
    assert result["force_ratio"] is None
    with pytest.raises(ValueError, match="multiple_runs"):
        read_band(band, restart=True)


@pytest.mark.parametrize("seconds", [True, 0, -1, float("inf"), "5"])
def test_unverified_timing_is_not_a_rank_advice(seconds):
    recommendation = measured_layout([dict(same_inputs=True, ntasks=8, seconds_per_ionic_step=seconds)], 8, 16)
    assert recommendation["status"] == "no_comparable_timing"


@pytest.mark.parametrize("line, seen", [(" 1 F= -2 E0= -2", True), (" 2 F = ***", True),
                                        ("CHEM_FP F=1", False), ("DAV: 1 -10", False)])
def test_job_log_ionic_footer_is_a_veto_not_an_image_counter(line, seen):
    result = job_log_progress(f"vasp.6.2.1\n{line}\nDAV: 1 -11\n", truncated=False)
    assert result["job_log_ionic_footer_seen"] is seen
    assert result["job_log_scf_max"] == 1


def test_log_must_identify_one_actual_scalapack_message():
    head = "CHEM_FP LSCALAPACK=.FALSE.\nCHEM_FP library=libscalapack\nvasp.6.1\n"
    enabled = head + "scalapack will be used\nDAV: 4 -1\n"
    disabled = head + "ScaLAPACK will not be used.\n"
    assert job_log_progress(head, truncated=False)["scalapack_log"] == "unknown"
    assert job_log_progress(enabled, truncated=False)["scalapack_log"] == "enabled"
    assert job_log_progress(disabled, truncated=False)["scalapack_log"] == "disabled"
    assert job_log_progress(disabled, truncated=True)["scalapack_log"] == "unknown"
    assert job_log_progress(disabled.rstrip(), truncated=False)["scalapack_log"] == "unknown"
    repeated = job_log_progress(enabled + disabled, truncated=False)
    assert repeated["multiple_launches"] and repeated["scalapack_log"] == "unknown"
    assert repeated["job_log_scf_max"] == 4


def test_disabled_scalapack_banner_is_scoped_to_one_real_launch():
    start = "  vasp.6.2.1\n"
    off = " scaLAPACK is switched off\r\n"
    assert job_log_progress(start + off, truncated=False)["scalapack_log"] == "disabled"
    assert job_log_progress(start + "scaLAPACK is switched on\n", truncated=False)["scalapack_log"] == "enabled"
    for text in (off + start, start + off.rstrip(), start + off + "scaLAPACK will be used\n",
                 start + off * 2, start + "if scaLAPACK is switched off\n", start * 2 + off):
        assert job_log_progress(text, truncated=False)["scalapack_log"] == "unknown"
    assert job_log_progress(start + off, truncated=True)["scalapack_log"] == "unknown"


def test_image_separates_current_outcar_iteration_and_completed_electronic_record():
    def progress(s, line="DAV: 2 -3\n", cycle=1):
        return image_progress("01", {"OSZICAR": line, "OUTCAR": f" Iteration {cycle}( {s})\n"}, False)

    r = progress(3)
    assert (r["electronic_step"], r["completed_ionic_steps"], r["ionic_step"]) == (3, 0, 1)
    assert r["outcar_electronic_step"] == 3 and r["oszicar_electronic_step"] == 2
    assert progress(2)["electronic_step"] == 2
    assert progress(3, " 1 F= -2 E0= -2\nDAV: 2 -3\n", 2)["electronic_step"] == 3
    assert progress(4)["electronic_step"] == 2
    assert progress(3, cycle=2)["errors"]
    assert progress(3, "DAV: 2 -3")["completed_ionic_steps"] is None
    assert progress(3, "DAV: 2 -3")["errors"]


def test_profile_separates_peak_energy_from_force_and_ionic_stop(band, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    _setup(band)
    stop = " reached required accuracy - stopping structural energy minimisation\n"
    scf = " aborting loop because EDIFF is reached\n"
    first = band / "01/OUTCAR"
    second = band / "02/OUTCAR"
    first.write_text(first.read_text().replace("RMS 0.3", "RMS 0.015").replace(END, stop + END))
    other = (second.read_text().replace("RMS 0.3", "RMS 0.01").replace("TOTEN = -2", "TOTEN = -1.5")
             .replace(" Iteration 2", stop+" Iteration 2").replace(END, scf+END))
    second.write_text(other)
    osz = band / "02/OSZICAR"
    osz.write_text(osz.read_text().replace("F= -2", "F= -1.5"))
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_band_diagnostics")
    request["arguments"].update(project_root=str(band), source_dir=".")
    with start_mcp_server("compute") as proc:
        initialize_mcp(proc)
        data = call_mcp_tool(proc, "chem_compute_call_tool", request, 2)["result"]
        assert data["collection_issues_by_image"] == {}
        profile = data["internal_energy_profile"]
        assert profile["relative_energy_ev_by_image"] == {"01": 0.0, "02": 0.5}
        assert profile["zero_energy_ev"] == -2
        assert not profile["transition_state_verified"] and not profile["electronic_markers_complete"]
        assert data["image_review"]["electronic_unconfirmed_images"] == ["01"]
        assert data["image_review"]["closed_without_ionic_stop"] == ["02"]
        # An explicit SCF failure is not overruled by a small force or ionic stop.
        failed = " aborting loop because EDIFF was not reached\n"
        second.write_text(other.replace(scf, failed + stop))
        bad = call_mcp_tool(proc, "chem_compute_call_tool", request, 10)["result"]
        assert bad["status"] == "partial" and bad["image_review"]["electronic_failure_images"] == ["02"]
        assert bad["images"][1]["energy_ev"] == -1.5
        assert bad["images"][1]["optimizer_max_ev_per_ang"] == 0.01
        assert not bad["internal_energy_profile"]["highest_internal_images"]
        assert not bad["internal_energy_profile"]["relative_energy_ev_by_image"]
        assert bad["internal_energy_profile"]["max_energy_ev"] is None
        second.write_text(other)
        for msg, missing in enumerate(("00/POSCAR", "02/OUTCAR", "02/OSZICAR", "02"), 11):
            original = band / missing
            held = band / "held"
            original.rename(held)
            partial = call_mcp_tool(proc, "chem_compute_call_tool", request, msg)["result"]
            held.rename(original)
            assert partial["status"] == "partial"
            issue = partial["collection_issues_by_image"][missing[:2]]
            if missing == "02":
                assert issue["error"] == "neb_image_directory_missing:02"
            else:
                assert issue["failed_file"] == missing and issue["file_issue"] == "missing"
                assert issue["missing_files"] == [missing]
            assert partial["images"][0]["energy_ev"] == -2
            if missing.startswith("02"):
                assert not partial["internal_energy_profile"]["highest_internal_images"]
                assert partial["force_ratio"] is None
            else:
                assert partial["internal_energy_profile"]["highest_internal_images"] == ["02"]
        # Low optimizer force and a clean stop are not a band comparison
        # when a POSCAR from another mapping or simulation enters the collection.
        second.write_text(other.replace(END, stop + END))
        for msg, (target, old, new, issue) in enumerate((
            ("02", "H O", "O H", "species_order"),
            ("01", "F F F", "T T T", "selective_dynamics"),
            ("03", "10 0 0", "11 0 0", "lattice"),
        ), 20):
            path = band / target / "POSCAR"
            raw = path.read_text()
            path.write_text(raw.replace(old, new))
            mixed = call_mcp_tool(proc, "chem_compute_call_tool", request, msg)["result"]
            path.write_text(raw)
            assert mixed["status"] == "partial"
            assert mixed["structure_review"]["conflicting_images"] == {target: [issue]}
            assert mixed["structure_review"]["reference_image"] == "00"
            assert not mixed["internal_energy_profile"]["highest_internal_images"]
            assert mixed["ionic_stop_review"]["optimizer_below_force_threshold"] is None
            assert not mixed["ionic_stop_review"]["all_terminal_accuracy_markers_aligned"]
            assert mixed["images"][1]["optimizer_max_ev_per_ang"] == .01
            assert mixed["images"][1]["energy_ev"] == -1.5
        recovered = call_mcp_tool(proc, "chem_compute_call_tool", request, 23)["result"]
        assert recovered["status"] == "ok"
        assert recovered["internal_energy_profile"]["highest_internal_images"] == ["02"]
        assert recovered["ionic_stop_review"]["all_terminal_accuracy_markers_aligned"]
        assert not recovered["structure_review"]["same_element_mapping_verified"]
    assert data["status"] == "ok", data.get("blockers")
    assert data["peak_images"] == ["01"]
    assert data["peak_images_metric"] == "optimizer_max_ev_per_ang"
    profile = data["internal_energy_profile"]
    assert profile["highest_internal_images"] == ["02"]
    assert profile["max_energy_ev"] == -1.5 and not profile["barrier_verified"]
    review = data["ionic_stop_review"]
    assert review["optimizer_below_force_threshold"] and not review["convergence_verified"]
    assert review["images_without_confirmed_marker"] == ["02"]
    assert not review["all_terminal_accuracy_markers_aligned"]
    second.write_text(other.replace(END, stop + END))
    assert diagnose_band(read_band(band))["ionic_stop_review"]["all_terminal_accuracy_markers_aligned"]
    osz.write_text(osz.read_text()+" DAV: 1 -2\n")
    assert not diagnose_band(read_band(band))["ionic_stop_review"]["all_terminal_accuracy_markers_aligned"]
    second.write_text(other.replace("TOTEN = -1.5", "TOTEN = -1.4"))
    broken = diagnose_band(read_band(band))
    assert not broken["internal_energy_profile"]["highest_internal_images"]
    assert broken["ionic_stop_review"]["optimizer_below_force_threshold"] is None



def test_local_collection_does_not_relax_restart_or_mixed_directory_checks(band):
    for leaf in ("OUTCAR", "OSZICAR"):
        (band / "02" / leaf).unlink()
    result = diagnose_band(read_band(band, allow_missing_images=True))
    assert result["collection_issues_by_image"]["02"]["missing_files"] == ["02/OSZICAR", "02/OUTCAR"]
    (band / "02").rename(band / "held")
    for kwargs in ({}, {"restart": True, "allow_missing_images": True}):
        with pytest.raises(ValueError, match="neb_image_sequence_invalid"):
            read_band(band, **kwargs)
    (band / "held").rename(band / "04")
    with pytest.raises(ValueError, match="neb_image_sequence_invalid"):
        read_band(band, allow_missing_images=True)



def test_review_electronic_markers_are_scoped_to_last_matched_iteration(band):
    _setup(band)
    (band / "INCAR").write_text("IMAGES=2; EDIFFG=-3D-1\n")
    old_failure = " aborting loop because NELM reached\n"
    success = " aborting loop because EDIFF is reached\n"
    for image in ("01", "02"):
        log = band / image / "OUTCAR"
        text = log.read_text().replace(" Iteration 1( 1)\n", " Iteration 1( 1)\n" + old_failure)
        text = text.replace(" Iteration 2( 1)\n", " Iteration 2( 1)\n" + old_failure + " Iteration 2( 2)\n" + success)
        log.write_text(text)
    result = diagnose_band(read_band(band))
    assert result["status"] == "ok"
    assert result["internal_energy_profile"]["electronic_markers_complete"]
    assert result["internal_energy_profile"]["highest_internal_images"] == ["01", "02"]
    assert result["image_review"]["at_or_above_force_target"] == ["01", "02"]
    assert result["threshold_ev_per_ang"] == 0.3
    log.write_text(text.replace(END, " Iteration 3( 1)\n" + old_failure))
    pending = diagnose_band(read_band(band))
    assert pending["image_review"]["newer_cycle_images"] == ["02"]
    assert not pending["image_review"]["electronic_failure_images"]
    assert pending["internal_energy_profile"]["ionic_step"] == 2
    (band / "INCAR").write_text("IMAGES=2; EDIFFG=0.005\n")
    assert diagnose_band(read_band(band))["image_review"]["at_or_above_force_target"] is None

def test_diagnostic_fixed_cell_check_respects_explicit_variable_cell_and_missing_data(band):
    _setup(band)
    path = band / "02/POSCAR"
    path.write_text(path.read_text().replace("10 0 0", "11 0 0"))
    assert diagnose_band(read_band(band))["status"] == "partial"
    (band / "INCAR").write_text("IMAGES=2; LNEBCELL=.TRUE.\n")
    variable = diagnose_band(read_band(band))
    assert not variable["structure_review"]["fixed_cell_checked"]
    assert not variable["structure_review"]["conflicting_images"]
    assert variable["status"] == "ok"
    (band / "03/POSCAR").write_text("incomplete\n")
    broken = diagnose_band(read_band(band))
    assert broken["structure_review"]["unreadable_images"] == ["03"]
    assert broken["status"] == "partial"
    assert broken["internal_energy_profile"]["highest_internal_images"] == ["01", "02"]


def test_last_common_peak_requires_intact_rows_and_same_iteration_scf(band):
    _setup(band)
    first = band / "01/OUTCAR"
    second = band / "02/OUTCAR"
    projection = " NEB: projections on to tangent (spring, REAL) 0.03 0.3\n"
    prior = _log(1, 1).replace(" FORCES:", projection + " FORCES:")
    first.write_text(HEADER + prior + _log(2, 2))
    second.write_text(HEADER + prior.replace("TOTEN = -1", "TOTEN = -1.5") + _log(2, 2))
    osz = band / "02/OSZICAR"
    osz.write_text(" 1 F= -1.5 E0= -1.5\n 2 F= -2 E0= -2\n")
    matched = diagnose_band(read_band(band))
    assert matched["last_common_sample"]["highest_internal_images"] == ["01", "02"]
    assert matched["last_common_sample"]["missing_tangent_projection"] == ["01", "02"]
    previous = matched["last_common_sample_with_tangent"]
    assert previous["step"] == 1 and previous["highest_internal_images"] == ["01"]
    assert not previous["electronic_markers_complete"]
    osz.write_text(" 1 F= -1.5 E0= -1.5\n")
    second.write_text(second.read_text().partition(" Iteration 2")[0])
    lagged = diagnose_band(read_band(band))
    assert lagged["common_step"] is None and lagged["last_common_sample"] == previous
    assert not lagged["internal_energy_profile"]["highest_internal_images"]
    for bad in (
        prior.replace(" 8 8 8 0 0 0\n", ""),
        prior.replace(" POSITION", " aborting loop because EDIFF was not reached\n POSITION"),
        prior.replace("TOTEN = -1", "TOTEN = -1.2"),
    ):
        first.write_text(HEADER + bad + _log(2, 2))
        report = diagnose_band(read_band(band))
        assert report["last_common_sample"] is None
        assert report["images"][0]["energy_ev"] == -2
