"""Trajectory advice stays local to one optimizer and never invents future steps."""

import pytest
from chem_compute_vasp.text_output import stream_outcar_summary

from .test_ionic_health import frame

CELL = "direct lattice vectors reciprocal lattice vectors\n5 0 0\n0 5 0\n0 0 5\n"
HEADER = "IBRION = 2\nPOTIM = 0.2\nEDIFFG = -0.03\nNSW = 18\nSIGMA = 0.05\n" + CELL
POSCAR = (
    "CuH\n1\n5 0 0\n0 5 0\n0 0 5\nCu H\n1 1\nSelective dynamics\nDirect\n"
    "0 0 0 F F F\n0 0 .2 T T T\n"
)


def trace(values, positions=None, start=1):
    return "".join(
        frame(i + start, force).replace("0 0 1 0 0", f"{positions[i] if positions else i} 0 1 0 0")
        for i, force in enumerate(values)
    )


def read(root, text, *, with_mask=True):
    if with_mask:
        (root / "POSCAR").write_text(POSCAR)
    path = root / "OUTCAR"
    path.write_text(text)
    return stream_outcar_summary(path, 128, health_options={"capture_restart_frame": True})[
        "trajectory_health"
    ]


@pytest.mark.parametrize("change", ["SIGMA = 0.2", "ISMEAR = 0", "POTIM = .5", "IBRION = 1"])
def test_current_method_must_not_borrow_restart_geometry(tmp_path, change):
    old = HEADER + trace([0.8, 0.6, 0.8, 0.6, 0.8])
    new = old + change + "\n" + frame(6, 0.4, False)
    h = read(tmp_path, new)
    assert len(h["segments"]) == 2
    assert h["last_scf_converged_step"] is None
    assert h["last_converged_geometry"] is None
    assert h["segments"][-1]["progress"]["observed_steps"] == 1
    assert h["remaining_steps"]["status"] == "insufficient_evidence"


@pytest.mark.parametrize("printed", ["-.3E-01", "-.2D-01"])
def test_rounded_threshold_never_replaces_more_precise_input_echo(tmp_path, printed):
    echo = "vasp.6.4.3\nINCAR:\n EDIFFG = -0.025\n\n"
    header = HEADER.replace("-0.03", printed)
    state = read(tmp_path, echo + header + trace([0.027, 0.023]))
    segment, = state["segments"]
    assert segment["steps_below_negative_ediffg"]["active_max_force_ev_per_ang"] == 1
    assert segment["parameters"]["EDIFFG"] == "-0.025"
    assert state["endpoint_force_below_negative_ediffg"] is True
    assert not read(tmp_path, echo + header + trace([0.027]))["endpoint_force_below_negative_ediffg"]
    # Later parameter changes and new runs must not inherit that old echo.
    restarted = read(tmp_path, echo + header + trace([0.027]) + "vasp.6.4.3\n" + header + trace([0.023]))
    assert restarted["segments"][-1]["parameters"]["EDIFFG"] == printed
    conflict = read(tmp_path, echo + HEADER.replace("-0.03", "-.6E-01") + trace([.04]))
    assert conflict["segments"][0]["parameters"]["EDIFFG"] == "-.6E-01"


def test_reversals_under_pbc_and_unfinished_tail(tmp_path):
    text = HEADER + trace([0.7, 0.4, 0.6, 0.3, 0.5], [4.9, 0.1, 4.9, 0.1, 4.9])
    h = read(tmp_path, text)
    s = h["segments"][-1]
    p = s["progress"]
    assert p["geometry"]["configuration_path_ang"] == pytest.approx(0.8)
    assert p["geometry"]["maximum_step_ang"] == pytest.approx(0.2)
    assert p["geometry"]["opposing_move_pairs"] == 3
    assert p["geometry"]["last_move_cosine"] == pytest.approx(-1)
    assert p["geometry"]["two_step_printed_returns"] == 3
    assert p["force"]["turns"] == 3 and p["force"]["turn_fraction"] == 1
    assert p["force"]["initial_ev_per_ang"] == 0.7
    assert p["force"]["change_ev_per_ang"] == pytest.approx(-0.2)
    assert p["wall_seconds"]["observed_sum"] == 10
    assert p["wall_seconds"]["median"] == 2
    assert h["remaining_steps"]["unused_nsw_after_complete_step"] == 13
    assert h["remaining_steps"]["prediction_interval"] is None
    assert h["trajectory_advice"]["action"] == "review_optimizer"
    partial = read(tmp_path, text + "Iteration 6( 1)\nTOTAL-FORCE\n----\n0 0 0 1 2 3\n")
    assert partial["trajectory_advice"]["action"] == "observe"
    assert partial["remaining_steps"]["unused_nsw_after_complete_step"] is None
    assert partial["last_scf_converged_step"] == 5


def test_gap_isolates_energy_geometry_force_and_timing(tmp_path):
    h = read(tmp_path, HEADER + trace([1.0, 0.2]) + trace([0.5, 0.4, 0.4], start=6))
    s = h["segments"][-1]
    assert s["discontinuities"] == 1
    p = s["progress"]
    assert p["first_iteration"] == 6 and p["observed_steps"] == 3
    assert p["force"]["initial_ev_per_ang"] == 0.5
    assert p["force"]["trailing_no_decrease_steps"] == 1
    assert p["wall_seconds"]["observed_sum"] == 6
    assert p["geometry"]["configuration_path_ang"] == pytest.approx(2.0)
    assert p["geometry"]["opposing_move_pairs"] == 0
    assert h["trajectory_advice"]["action"] == "observe"
    assert h["remaining_steps"]["prediction_interval"] is None


def test_single_rebound_is_not_an_oscillation_and_zero_reference_is_absolute(tmp_path):
    h = read(tmp_path, HEADER + trace([0.9, 0.7, 0.5, 0.2, 0.25]))
    assert h["trajectory_advice"]["action"] == "continue_monitoring"
    f = h["segments"][-1]["progress"]["force"]
    assert f["turns"] == 1 and f["change_fraction"] == pytest.approx(-0.65 / 0.9)
    h = read(tmp_path, HEADER + trace([0.0, 0.1, 0.2]))
    f = h["segments"][-1]["progress"]["force"]
    assert f["change_fraction"] is None and f["change_ev_per_ang"] == pytest.approx(0.2)
    assert h["remaining_steps"]["prediction_interval"] is None


def test_no_projection_no_motion_or_non_relaxation(tmp_path):
    text = HEADER + trace([0.8, 0.6, 0.4, 0.2, 0.1])
    h = read(tmp_path, text, with_mask=False)
    assert h["trajectory_advice"]["action"] == "observe"
    assert h["segments"][0]["progress"]["force"] is None
    h = read(tmp_path, text.replace(CELL, ""))
    assert h["segments"][0]["progress"]["geometry"]["configuration_path_ang"] is None
    for optimizer in (0, 5, -1):
        h = read(tmp_path, text.replace("IBRION = 2", f"IBRION = {optimizer}"))
        assert h["trajectory_advice"]["action"] == "not_applicable"
        assert h["remaining_steps"]["status"] == "not_applicable"


def inspect(text, *, overrides=""):
    from chem_compute_vasp.run_inspection import EVIDENCE_SCHEMA, inspect_job

    path = "/fixture"
    summary = dict(job_id="123", workdir=path, identity="matched", status="running")
    job = {"StartTime": "2026-12-01T00:00:00+00:00"}
    files = {
        name: dict(
            path_status="observed",
            resolved_path=f"{path}/{name}",
            size=1024,
            mtime_epoch_seconds=1800000000,
        )
        for name in ("OUTCAR", "CONTCAR")
    }
    task = dict(path_status="observed", resolved_workdir=path, files=files)
    native = dict(
        schema=EVIDENCE_SCHEMA,
        workdir=path,
        status="window",
        window=text,
        outcar_mtime=1800000000,
        input_texts=dict(
            POSCAR=POSCAR,
            CONTCAR=POSCAR,
            INCAR="IBRION = 2\nNSW = 18\nEDIFFG = -0.03\n" + overrides,
        ),
    )
    return inspect_job(summary, task, job, native)


def test_monitor_only_compares_current_force_window():
    text = HEADER + trace([0.8, 0.6, 0.7, 0.6, 0.7]) + "ISMEAR = 1; SIGMA = 0.2\n"
    row = inspect(text + trace([0.6, 0.7], start=6))
    assert row["ionic"]["active_force_trend"]["window_steps"] == 2
    assert row["ionic"]["recent_fmax_ev_per_angstrom"] == [0.6, 0.7]
    assert row["ionic"]["trajectory_advice"]["action"] == "observe"
    assert row["ionic"]["remaining_steps"]["unused_nsw_after_complete_step"] == 11
    row = inspect(text)
    assert row["ionic"]["active_fmax_ev_per_angstrom"] is None
    assert row["ionic"]["active_force_trend"] is None
    assert row["ionic"]["remaining_steps"]["unused_nsw_after_complete_step"] is None


def test_one_rebound_does_not_declare_stall_or_qualify_convergence():
    row = inspect(HEADER + trace([0.5, 0.49, 0.48, 0.47, 0.51]))
    assert row["classification"]["state"] == "running"
    assert "force_flat" not in row["classification"]["blockers"]
    assert row["ionic"]["trajectory_advice"]["action"] == "observe"
    assert row["ionic"]["remaining_steps"]["prediction_interval"] is None


def test_cell_change_breaks_configuration_path(tmp_path):
    h = read(
        tmp_path,
        HEADER + trace([0.5, 0.4]) + CELL.replace("5 0 0", "6 0 0") + trace([0.3, 0.2], start=3),
    )
    motion = h["segments"][-1]["progress"]["geometry"]
    assert motion["observed_moves"] == 2
    assert motion["configuration_path_ang"] is None
    assert motion["last_move_cosine"] is None


def test_live_monitor_filter_preserves_method_boundaries():
    from io import BytesIO

    from chem_compute_vasp.monitor_convergence import _live_window

    prefix = HEADER + trace([0.4] * 5)
    for change in ("SIGMA = 0.1", "SYSTEM = fixture; POTIM = 0.3"):
        data = (prefix + change + "\n" + trace([0.4], start=6)).encode()
        row = inspect(_live_window(BytesIO(data), len(data)))
        assert row["classification"]["state"] == "running"
        assert row["ionic"]["recent_fmax_ev_per_angstrom"] == [0.4]
        assert row["ionic"]["recent_progress"]["geometry"]["observed_moves"] == 0
