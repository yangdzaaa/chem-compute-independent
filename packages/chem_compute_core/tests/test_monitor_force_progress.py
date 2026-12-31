"""Active-direction force diagnostics for the bounded background reader."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from chem_compute_vasp.monitor_convergence import _read_convergence

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))

from project_monitor_events import _vasp_scientific_progress
from servers import remote_monitor_snapshot as monitor

POSCAR = """H2
1
5 0 0
0 5 0
0 0 5
H
2
Selective dynamics
Direct
0 0 0 F F F
0 0 .3 T T T
"""
INCAR = "IBRION=2; NSW=30; EDIFFG=-.03; ISIF=2\n"
HEADER = " vasp.6.4\n NIONS = 2\n"


def _step(value):
    return f" POSITION TOTAL-FORCE (eV/Angst)\n-----\n0 0 0 3 0 0\n0 0 1.5 0 0 {value}\n-----\n"


def _files(tmp_path, poscar=POSCAR, incar=INCAR, suffix=""):
    for name, content in [("POSCAR", poscar), ("INCAR", incar)]:
        (tmp_path / name).write_text(content)
        os.utime(tmp_path / name, (100, 100))
    (tmp_path / "OUTCAR").write_text(
        HEADER + "".join(_step(f) for f in (.12, .09, .06, .03, .01)) + suffix
    )
    return str(tmp_path.resolve())


def _snapshot(root, evidence):
    path = Path(root, "OUTCAR")
    job = {"WorkDir": root, "JobId": "123", "JobState": "RUNNING", "StartTime": "1970-01-01T00:02:00Z"}
    info = {"path_status": "observed", "resolved_path": str(path), "size": path.stat().st_size,
            "mtime_epoch_seconds": int(path.stat().st_mtime)}
    return {
        "jobs": {"lookup_by_job": {"123": job}},
        "progress": [{"workdir": root, "resolved_workdir": root, "path_status": "observed",
                      "files": {"OUTCAR": info}, "outcar_tail": path.read_text()}],
        "convergence_evidence": {root: evidence},
    }


def test_neb_snapshot_deltas_survive_partial_advancement_without_borrowing_identity(tmp_path):
    root = _files(tmp_path)
    settings = {"job_ids": ["123"], "workdirs": [root]}

    def observe(second, step):
        rows = [dict(image_id=f"{i:02d}", completed_ionic_steps=0, electronic_step=n, started=True)
                for i, n in enumerate((2, step), 1)]
        band = dict(image_sequence_verified=True, intermediate_count=2, images=rows)
        return dict(_snapshot(root, {}), target="cluster", observed_at=f"2025-01-01T00:01:{second:02d}Z",
                    neb_progress={root: band})

    first = observe(1, 2)
    new = observe(2, 3)
    unbound = _vasp_scientific_progress(new, dict(settings, workdirs=[]))[0]
    assert "neb_progress" not in unbound
    first["scientific_progress"] = _vasp_scientific_progress(first, settings)
    point = _vasp_scientific_progress(new, settings, previous_summary=first)[0]
    assert point["neb_progress"]["scf_step_deltas"] == {"01": 0, "02": 1}
    assert point["neb_progress"]["least_scf_advance_images"] == ["01"]
    assert "scf_step_deltas" not in new["neb_progress"][root]
    first["scientific_progress"][0]["allocation_epoch"] = "other"
    mismatch = _vasp_scientific_progress(new, settings, previous_summary=first)[0]
    assert "scf_step_deltas" not in mismatch["neb_progress"]


def _row(root, snapshot):
    return _vasp_scientific_progress(snapshot, {"job_ids": ["123"], "workdirs": [root]})[0]


def test_unbound_raw_only(tmp_path):
    root = _files(tmp_path)
    row = _row(root, _snapshot(root, {}))
    assert row["max_force_ev_per_ang"] == 3
    assert row["max_force_atom_1based"] == 1
    assert row["active_max_force_ev_per_ang"] is row["force_to_threshold_ratio"] is None
    assert row["force_mask_warning"] and row["raw_force_trend"]["label"] == "flat"


@pytest.mark.parametrize(("boundary", "step"), [("Iteration 3( 1)\n", 4), ("POTIM = 0.25\n", 3)])
def test_monitor_recent_values_follow_the_same_segment_as_the_slope(tmp_path, boundary, step):
    from chem_compute_vasp.diagnostic_trends import bounded_progress_trends

    root = _files(tmp_path)
    text = (HEADER + "POTIM = 0.5\nIteration 2( 1)\n" + _step(.9)
            + boundary + f"Iteration {step}( 1)\n" + _step(.2)
            + f"Iteration {step + 1}( 1)\n" + _step(.1))
    (tmp_path / "OUTCAR").write_text(text)
    evidence = _read_convergence(root, [], background=True)
    row = _row(root, _snapshot(root, evidence))
    assert row["active_force_trend"]["recent_ev_per_ang"] == [.2, .1]
    assert row["raw_force_trend"]["recent_ev_per_ang"] == [3, 3]
    progress = bounded_progress_trends({"outcar_tail": text})
    assert progress["recent_max_forces_ev_per_ang"] == [3, 3]
    assert progress["force_trend"]["window_steps"] == 2


def test_real_background_program_reports_consecutive_failures_only_as_warning(tmp_path):
    from chem_compute_vasp.monitor_convergence import remote_convergence_program
    from project_monitor_events import _progress_events

    suffix = "".join(f" Iteration {i}( 1)\n aborting loop because EDIFF was not reached\n"
                     + _step(.2) for i in range(1, 4)) + " Iteration 4( 1)\n"
    root = _files(tmp_path, suffix=suffix)
    evidence = json.loads(subprocess.check_output(
        [sys.executable, "-c", remote_convergence_program(), root, "background"]))
    row = _row(root, _snapshot(root, evidence))
    assert row["recent_scf"]["trailing_failed_streak"] == 3
    assert row["recent_scf"]["last_ionic_iteration"] == 3
    assert row["recent_scf"]["open_or_unconfirmed_iteration"] == 4
    events = []
    _progress_events({}, {}, {"scientific_progress": [row]}, lambda *event: events.append(event))
    assert any(e[0] == "scf_consecutive_failures" and e[3]["advisory_only"] for e in events)


def test_active_background_observation(tmp_path):
    root = _files(tmp_path)
    assert _read_convergence(root, [])["status"] == "not_ready"
    evidence = _read_convergence(root, [], background=True)
    assert evidence["status"] == "window" and "input_texts" not in evidence
    row = _row(root, _snapshot(root, evidence))
    assert row["max_force_ev_per_ang"] == 3
    assert row["max_force_atom_1based"] == 1
    assert row["active_max_force_ev_per_ang"] == .01
    assert row["active_max_force_atom_1based"] == 2
    assert row["force_threshold_ev_per_ang"] == .03
    assert row["force_to_threshold_ratio"] == pytest.approx(1 / 3)
    assert row["force_criterion_status"] == "below_threshold"
    assert row["active_force_trend"]["recent_ev_per_ang"] == [.12, .09, .06, .03, .01]
    assert row["active_force_trend"]["label"] == "down"
    assert row["raw_force_trend"]["label"] == "flat"


def test_live_force_transport_is_bounded_across_numeric_band_rows(tmp_path):
    root = _files(tmp_path, suffix="    11  -42.345E-7    1.23D+4\n" * 80000 + _step(.002))
    evidence = _read_convergence(root, [], background=True)
    assert evidence["outcar_size"] > 2_097_152
    assert len(json.dumps(evidence)) < 4096
    row = _row(root, _snapshot(root, evidence))
    assert row["active_max_force_ev_per_ang"] == .002
    assert row["active_force_trend"]["recent_ev_per_ang"] == [.002]


def test_raw_summary_without_table_is_not_an_active_force(tmp_path):
    root = _files(tmp_path)
    (tmp_path / "OUTCAR").write_text(HEADER + " FORCES max atom 0.041\n")
    evidence = _read_convergence(root, [], background=True)
    row = _row(root, _snapshot(root, evidence))
    assert row["max_force_ev_per_ang"] == .041
    assert row["max_force_atom_1based"] is row["active_max_force_ev_per_ang"] is None
    assert row["latest_force_block_complete"] is row["force_to_threshold_ratio"] is None


@pytest.mark.parametrize("flags", ["F T F", "T T F"])
def test_remote_background_projects_partial_constraints_like_local(tmp_path, flags):
    from chem_compute_vasp.monitor_convergence import remote_convergence_program

    root = _files(tmp_path, POSCAR.replace("0 5 0", "0 4 3").replace("T T T", flags))
    remote = json.loads(subprocess.check_output(
        [sys.executable, "-I", "-c", remote_convergence_program(), root, "background"]))
    row = _row(root, _snapshot(root, remote))
    assert row["active_max_force_ev_per_ang"] == pytest.approx(.006)
    assert row["max_force_ev_per_ang"] == 3
    local = _row(root, _snapshot(root, _read_convergence(root, [], background=True)))
    assert row["active_force_trend"] == local["active_force_trend"]


def test_live_trajectory_with_new_lattice_and_orphaned_header(tmp_path):
    lattice = " direct lattice vectors   reciprocal lattice vectors\n5 0 0\n0 4 3\n0 0 5\n"
    root = _files(tmp_path, POSCAR.replace("T T T", "F T F"),
                  INCAR.replace("ISIF=2", "ISIF=3"), lattice + _step(.01))
    row = _row(root, _snapshot(root, _read_convergence(root, [], background=True)))
    assert row["active_max_force_ev_per_ang"] == pytest.approx(.006)
    assert row["active_force_trend"] is None
    assert row["raw_force_trend"]["label"] == "flat"


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("change", [
    "valid", "input_replaced", "size_changed", "different_file", "all_fixed", "static", "frequency",
])
def test_project_and_background_agree_on_force_scope(tmp_path, live, change):
    from project_status_overview_evidence import _vasp_evidence

    incar = {"static": "IBRION=-1; NSW=0", "frequency": "IBRION=5; NSW=3"}.get(
        change, "IBRION=2; NSW=30")
    poscar = POSCAR.replace("T T T", "F F F") if change == "all_fixed" else POSCAR
    root = _files(tmp_path, poscar, incar + "; EDIFFG=-.03",
                  "" if live else "General timing and accounting\n")
    evidence = _read_convergence(root, [], background=True)
    assert evidence["status"] == ("window" if live else "observed")
    snap = _snapshot(root, evidence)
    task = snap["progress"][0]
    if change == "input_replaced":
        evidence["file_mtime"]["POSCAR"] = 121
    elif change == "size_changed":
        task["files"]["OUTCAR"]["size"] += 1
    elif change == "different_file":
        task["files"]["OUTCAR"]["resolved_path"] += ".old"
    job = snap["jobs"]["lookup_by_job"]["123"]
    view = _vasp_evidence({"workdir": root}, task, evidence, job)
    observed = _row(root, snap)
    for key in ("active_max_force_ev_per_ang", "force_threshold_ev_per_ang", "force_to_threshold_ratio"):
        assert view[key] == observed[key], key
    if change == "valid":
        assert view["force_to_threshold_ratio"] == pytest.approx(1 / 3)
        if live:
            assert view["electronic_status"] == "unknown" and view["outcar_sha256"] is None
    else:
        assert view["force_to_threshold_ratio"] is None


def test_adaptive_batch_keeps_matching_job_windows_within_budget():
    jobs = [str(n) for n in range(101, 109)]
    paths = ["/test/" + "a" * 110 + str(n) for n in jobs]
    options = dict(adaptive_sampling=True, include_convergence_evidence=True, include_parser_files=False)
    assert monitor._monitor_request_batches(jobs, paths, 100, **options) == [(jobs, paths)]
    script = monitor.build_remote_vasp_monitor_snapshot_script(jobs, paths, 100, **options)
    assert len(monitor.quote_linux(script).encode()) + 128 <= monitor.MONITOR_REMOTE_COMMAND_MAX_CHARS


def test_large_adaptive_batch_samples_each_job_and_directory_once():
    jobs = [str(n) for n in range(101, 133)]
    paths = ["/test/" + "long-path-" * 12 + n for n in reversed(jobs)]
    options = dict(adaptive_sampling=True, include_convergence_evidence=True, include_parser_files=False)
    batches = monitor._monitor_request_batches(jobs, paths, 100, **options)
    assert batches[0][0] == jobs
    assert [job for ids, _ in batches for job in ids] == jobs
    assert [path for _, dirs in batches for path in dirs] == paths
    for i, (ids, dirs) in enumerate(batches):
        script = monitor.build_remote_vasp_monitor_snapshot_script(
            ids, dirs, 100, **options, include_shared_sources=i == 0,
        )
        assert len(monitor.quote_linux(script).encode()) + 128 <= monitor.MONITOR_REMOTE_COMMAND_MAX_CHARS


def test_split_controller_windows_reject_duplicate_or_cross_array_owners():
    from servers import remote_cluster

    def live(task, path, actual=None):
        payload = (f"JobId=321 ArrayJobId=5 ArrayTaskId={actual or task} JobState=RUNNING "
                   f"StartTime=2025-02-01T06:00:00 WorkDir={path}")
        return dict(source_id=f"scontrol:5_{task}", status="observed", payload=payload)

    frames = [live("1", "/a"), live("2", "/b"), live("3", "/a"), live("4", "/c", "40"),
              live("5", "/d"), live("5", "/d")]
    modes = monitor._controller_windows(remote_cluster, frames, [f"5_{n}" for n in range(1, 6)])
    assert {path for path, mode in modes.items() if mode == "background"} == {"/b"}


def test_split_job_queries_complete_before_directory_sampling(monkeypatch):
    monkeypatch.setattr(
        monitor, "build_remote_vasp_monitor_snapshot_script",
        lambda jobs, dirs, *a, **kw: "x" * (monitor.MONITOR_REMOTE_COMMAND_MAX_CHARS if len(jobs) > 1 else 10),
    )
    batches = monitor._monitor_request_batches(
        ["123", "456"], ["/work"], 8, include_parser_files=False, adaptive_sampling=True,
    )
    assert batches == [(["123"], []), (["456"], []), ([], ["/work"])]


@pytest.mark.parametrize("invalid", [
    "started_late", "incar_new", "poscar_new", "wrong_path", "replaced", "size_changed",
    "ambiguous_job", "alias", "no_start", "changed_job", "unrequested", "no_input", "output_missing",
])
def test_cannot_borrow_force_mask(tmp_path, invalid):
    root = _files(tmp_path)
    if invalid == "no_input":
        (tmp_path / "POSCAR").rename(tmp_path / "input")
        (tmp_path / "POSCAR").symlink_to(tmp_path / "input")
    evidence = _read_convergence(root, [], background=True)
    snap = _snapshot(root, evidence)
    jobs = snap["jobs"]["lookup_by_job"]
    info = snap["progress"][0]["files"]["OUTCAR"]
    if invalid == "started_late":
        jobs["123"]["StartTime"] = "2100-01-01T00:00:00Z"
    elif invalid in {"incar_new", "poscar_new"}:
        evidence["file_mtime"][invalid.split("_")[0].upper()] = 121
    elif invalid == "wrong_path":
        evidence["workdir"] += "/other"
    elif invalid == "replaced":
        evidence["outcar_mtime"] -= 2
    elif invalid == "size_changed":
        info["size"] += 30
    elif invalid == "ambiguous_job":
        jobs["456"] = dict(jobs["123"], JobId="456")
    elif invalid == "changed_job":
        jobs["123"]["JobId"] = "456"
    elif invalid == "alias":
        info["resolved_path"] += "-other"
    elif invalid == "no_start":
        del jobs["123"]["StartTime"]
    elif invalid == "output_missing":
        info["path_status"] = "missing"
    rows = _vasp_scientific_progress(snap, {"job_ids": ["123"], "workdirs": [] if invalid == "unrequested" else [root]})
    if invalid in {"ambiguous_job", "changed_job"}:
        assert not rows
    else:
        assert rows[0]["active_max_force_ev_per_ang"] is rows[0]["force_to_threshold_ratio"] is None
        if invalid in {"started_late", "alias", "output_missing"}:
            assert rows[0]["max_force_ev_per_ang"] is None


@pytest.mark.parametrize(("incar", "status"), [
    ("IBRION=-1; NSW=0; EDIFFG=-.03", "not_applicable"),
    ("IBRION=5; NSW=2; EDIFFG=-.03", "not_applicable"),
    ("IBRION=0; NSW=20; EDIFFG=-.03", "not_applicable"),
    ("IBRION=2; NSW=20; EDIFFG=.03", "not_applicable"),
    ("IBRION=2; NSW=20; EDIFFG=-inf", "unknown"),
    ("IBRION=2; NSW=20", "unknown"),
])
def test_non_force_criterion(tmp_path, incar, status):
    root = _files(tmp_path, incar=incar)
    row = _row(root, _snapshot(root, _read_convergence(root, [], background=True)))
    assert row["force_threshold_ev_per_ang"] is row["force_to_threshold_ratio"] is None
    assert row["force_criterion_status"] == status


@pytest.mark.parametrize(("suffix", "active", "status"), [
    (_step(0), 0, "below_threshold"),
    (_step(.03), .03, "at_or_above_threshold"),
    (_step(.3)[:-6], .01, "last_complete_step_only"),
    (HEADER, None, "unknown"),
    ("General timing and accounting\n", .01, "below_threshold"),
])
def test_last_complete_step(tmp_path, suffix, active, status):
    root = _files(tmp_path, suffix=suffix)
    row = _row(root, _snapshot(root, _read_convergence(root, [], background=True)))
    assert row["active_max_force_ev_per_ang"] == active
    assert row["force_criterion_status"] == status
    if suffix == HEADER:
        assert row["max_force_ev_per_ang"] is None
    if active == 0:
        assert row["active_max_force_atom_1based"] == 2 and row["force_to_threshold_ratio"] == 0


@pytest.mark.parametrize(("flags", "isif", "expected"), [
    ("F F F", 2, None), ("F T F", 2, .01 / 2**.5), ("F T F", 3, None),
])
def test_skew_and_frozen(tmp_path, flags, isif, expected):
    root = _files(tmp_path, POSCAR.replace("0 5 0", "0 5 5").replace("T T T", flags),
                  INCAR.replace("ISIF=2", f"ISIF={isif}"))
    row = _row(root, _snapshot(root, _read_convergence(root, [], background=True)))
    if expected is None:
        assert row["active_max_force_ev_per_ang"] is row["active_force_trend"] is None
        assert row["force_mask_warning"]
    else:
        assert row["active_max_force_ev_per_ang"] == pytest.approx(expected)


def _scheduler_fixture():
    fixture = (
        'squeue() { :; }\nsacct() { :; }\nsinfo() { :; }\n'
        'scontrol() { echo "JobId=$CONTROLLER_ID JobState=RUNNING StartTime=1970-01-01T00:02:00 WorkDir=$OBS_DIR"; }\n'
        'export -f squeue scontrol sacct sinfo\n'
    )
    if sys.platform == "darwin":
        # The Linux transport uses GNU stat. Translate its size/mtime request
        # to BSD stat for local protocol replay, retaining the actual values.
        fixture += (
            'stat() { if [[ "$1" == -c && "$2" == "%s %Y" ]]; then '
            'command stat -f "%z %m" "$4"; else command stat "$@"; fi; }\nexport -f stat\n'
        )
    return fixture


def _framed(root, controller_id="123", requested="123", *, observed=None):
    fixture = _scheduler_fixture()
    token = monitor._MONITOR_ROOT.set(str(Path(root).parent))
    try:
        options = dict(adaptive_sampling=True, include_convergence_evidence=True, include_parser_files=False)
        batches = monitor._monitor_request_batches([requested], [root], 100, **options)
        assert batches == [([requested], [root])]
        script = monitor.build_remote_vasp_monitor_snapshot_script([requested], [root], 100, **options)
    finally:
        monitor._MONITOR_ROOT.reset(token)
    return subprocess.run(["bash", "-c", fixture + script], capture_output=True, text=True, check=True, timeout=15,
                          env={**os.environ, "CONTROLLER_ID": controller_id, "OBS_DIR": observed or root, "TZ": "UTC"}).stdout


@pytest.mark.parametrize(("controller_id", "truncated", "matched"), [
    ("123", False, True), ("1234", False, False), ("123", True, False),
])
def test_split_observation_keeps_only_verified_controller_bindings(tmp_path, monkeypatch,
                                                                    controller_id, truncated, matched):
    from servers import remote_cluster

    root = _files(tmp_path)
    seen = []
    monkeypatch.setattr(monitor, "_monitor_request_batches",
                        lambda *a, **kw: [(["123"], []), ([], [root])])

    def transport(**kwargs):
        import shlex
        command = shlex.split(kwargs["remote_command"])[-1]
        stdout = subprocess.run(["bash", "-c", _scheduler_fixture() + command],
                                capture_output=True, text=True, check=True, timeout=15,
                                env={**os.environ, "CONTROLLER_ID": controller_id, "OBS_DIR": root, "TZ": "UTC"}).stdout
        seen.append(monitor.parse_remote_vasp_monitor_frames(stdout))
        return dict(status="completed", stdout=stdout, stdout_truncated=truncated and len(seen) == 1)

    monkeypatch.setattr(remote_cluster, "run_remote_snapshot_process", transport)
    monitor.remote_vasp_monitor_snapshot(dict(
        target="default", remote_root=str(tmp_path.parent), job_ids=["123"], workdirs=[root],
        include_parser_files=False, include_convergence_evidence=True, _adaptive_sampling=True,
    ))
    assert len(seen) == 2
    assert sum(f["source"] == "scontrol" for frames in seen for f in frames) == 1
    frame, = (row for row in seen[1] if row["source"] == "convergence")
    assert json.loads(frame["payload"])["status"] == ("window" if matched else "not_ready")


@pytest.mark.parametrize(("requested", "controller_id", "matched"), [
    ("123", "123", True), ("123", "1234", False),
    ("645", "645 ArrayJobId=123 ArrayTaskId=4", False),
    ("123", "123 ArrayJobId=4294967294 ArrayTaskId=4294967295", True),
    ("123_4", "645 ArrayJobId=123 ArrayTaskId=4", True),
    ("123_4", "645 ArrayJobId=123 ArrayTaskId=40", False),
])
def test_script_only_requests_live_projection_for_exact_job(tmp_path, requested, controller_id, matched):
    root = _files(tmp_path)
    stdout = _framed(root, controller_id, requested)
    frame, = [f for f in monitor.parse_remote_vasp_monitor_frames(stdout) if f["source"] == "convergence"]
    assert frame["status"] == "observed", frame["payload"][:200]
    evidence = json.loads(frame["payload"])
    if not matched:
        assert evidence["status"] == "not_ready" and "forces" not in evidence
    else:
        assert evidence["status"] == "window" and "input_texts" not in evidence
        assert _row(root, _snapshot(root, evidence))["active_max_force_ev_per_ang"] == .01


@pytest.mark.parametrize("exact", [False, True])
def test_controller_directory_with_spaces_never_uses_prefix(tmp_path, exact):
    run = tmp_path / ("run two" if exact else "run")
    run.mkdir()
    root = _files(run)
    stdout = _framed(root, observed=str(tmp_path / "run two") + " StdOut=/test/log")
    frame, = [f for f in monitor.parse_remote_vasp_monitor_frames(stdout) if f["source"] == "convergence"]
    assert json.loads(frame["payload"])["status"] == ("window" if exact else "not_ready")


@pytest.mark.parametrize("other_state", ["PENDING", "COMPLETED", "RUNNING"])
def test_single_batch_shared_directory_keeps_progress_without_borrowing_live_mask(tmp_path, other_state):
    root = _files(tmp_path)
    fixture = _scheduler_fixture() + (
        'scontrol() { local state=RUNNING; if [[ "$3" == 456 ]]; then state="$SECOND"; fi; '
        'echo "JobId=$3 JobState=$state StartTime=1970-01-01T00:02:00 WorkDir=$OBS_DIR"; }\n'
        'export -f scontrol\n'
    )
    token = monitor._MONITOR_ROOT.set(str(tmp_path.parent))
    try:
        script = monitor.build_remote_vasp_monitor_snapshot_script(
            ["123", "456"], [root], 32, adaptive_sampling=True,
            include_convergence_evidence=True, include_parser_files=False,
        )
    finally:
        monitor._MONITOR_ROOT.reset(token)
    stdout = subprocess.run(["bash", "-c", fixture + script], capture_output=True, text=True, check=True,
                            timeout=15, env={**os.environ, "SECOND": other_state, "OBS_DIR": root, "TZ": "UTC"}).stdout
    frames = {f["source_id"]: f for f in monitor.parse_remote_vasp_monitor_frames(stdout)}
    assert frames["progress:" + root]["status"] == "observed"
    assert json.loads(frames["convergence:" + root]["payload"])["status"] == "not_ready"
