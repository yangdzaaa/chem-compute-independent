"""Exercise both generated probes with a local scheduler and real VASP parsers."""

import os
import shlex
import subprocess

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module

POSCAR = """H2
1
10 0 0
0 10 0
0 0 10
H
2
Selective dynamics
Cartesian
0 0 0 F F F
0 0 1 T T T
"""


def make_run(path, forces, *, step=4, footer=False):
    path.mkdir()
    settings = "NELM = 60\nNSW = 5\nIBRION = 2\nEDIFFG = -0.03\nEDIFF = 1E-5\n"
    (path / "INCAR").write_text(settings)
    for name in ["POSCAR", "CONTCAR"]:
        (path / name).write_text(POSCAR)
    text = settings
    energies = ""
    for i, force in enumerate(forces, 1):
        text += f""" Iteration {i}( 1)
 Iteration {i}( {step})
 aborting loop because EDIFF is reached
 POSITION                                       TOTAL-FORCE (eV/Angst)
 --------------------------------------------------------------
 0 0 0 3 0 0
 0 0 1 {force} 0 0
 --------------------------------------------------------------
 FORCES: max atom, RMS = {force} 0.001
"""
        energies += f" {i} F= -{i}.0 E0= -{i}.0\n"
    if footer:
        if force < 0.03:
            text += "reached required accuracy - stopping structural energy minimisation\n"
        text += "General timing and accounting informations for this job:\n"
    (path / "OUTCAR").write_text(text)
    (path / "OSZICAR").write_text(energies)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    server = load_chem_mcp_server()
    cluster = load_mcp_module("servers.remote_cluster")
    calls = []
    root = tmp_path.resolve()
    shell = r"""
squeue() {
  for n in $IDS; do
    case "$n" in
      4|5|8) continue ;;
      7) state=PENDING ;;
      *) state=RUNNING ;;
    esac
    echo "$n|compute|vasp|user|$state|00:05|1|cn1|$ROOT/$n|(null)"
  done
}
scontrol() {
  case "$3" in
    4|5|8) state=COMPLETED ;;
    7) state=PENDING ;;
    *) state=RUNNING ;;
  esac
  echo "JobId=$3 JobState=$state ExitCode=0:0 NodeList=cn1 WorkDir=$ROOT/$3 TimeLimit=01:00:00 StartTime=2023-11-14T22:13:19"
}
sacct() { return 0; }
stat() {
  if [[ "$(uname)" == Darwin ]]; then command stat -f '%z %m' "$4"
  else command stat "$@"; fi
}
export -f squeue scontrol sacct stat
"""
    for i in range(1, 33):
        forces = [0.2] * 5 if i in {3, 5} else [0.4, 0.3, 0.2, 0.1, 0.01]
        make_run(root / str(i), forces, step=60 if i == 2 else 4, footer=i in {4, 5, 8})
    (root / "6" / "OUTCAR").unlink()
    (root / "8" / "CONTCAR").write_text(POSCAR.replace("\nH\n", "\nO\n"))
    jobs = []

    def execute(**kwargs):
        command = kwargs["remote_command"]
        calls.append(command)
        run = subprocess.run(
            ["bash", "-c", shell + shlex.split(command)[2]],
            env={**os.environ, "ROOT": str(root), "IDS": " ".join(jobs)},
            capture_output=True,
            check=True,
            timeout=25,
        )
        assert not run.stderr, run.stderr
        return {"status": "completed", "_stdout_bytes": run.stdout}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", execute)

    def inspect(ids, *, project=False, **options):
        calls.clear()
        jobs[:] = list(map(str, ids))
        if project:
            monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(root / "cache"))
            return server.chem_compute_project_status(
                dict(
                    target="default",
                    remote_root=str(root),
                    engine="vasp",
                    project_root=str(root),
                    expected_jobs={i: str(root / i) for i in jobs},
                    **options,
                )
            )
        return server.chem_compute_real_run_status(
            dict(
                target="default",
                remote_root=str(root),
                engine="vasp",
                job_ids=jobs,
                workdirs=[str(root / i) for i in jobs],
                **options,
            )
        )

    return inspect, calls


def test_enriched_progress_stays_bounded_and_preserves_truncation():
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    fields = monitor.MONITOR_PROGRESS_TAIL_FIELDS
    row = monitor._bounded_progress_task(
        {key: '"' * 65536 for key in fields}, transport_capped=True
    )
    row["trends"] = {"recent": list(range(32))}
    row[fields[0]] = "short"
    result = monitor._bounded_progress_task(row, transport_capped=False)
    assert result[fields[0] + "_truncated"]
    assert monitor._json_size_bytes(result) <= monitor.MONITOR_PROGRESS_MAX_ITEM_BYTES
    assert result["trends"] == row["trends"]


@pytest.mark.parametrize("stamp", [None, "Unknown", "(null)", "not-a-time", "2027-12-20T12:05:37"])
def test_pending_projection_excludes_placeholder_allocation(stamp):
    from chem_compute_vasp.run_inspection import inspect_job

    lifecycle = load_mcp_module("mcp_lifecycle_status")
    overview = load_mcp_module("project_status_overview_evidence")
    job = dict(JobId="7", JobState="PENDING", WorkDir="/calc/7", NodeList="(null)",
               ExitCode="0:0", Reason="Resources", StartTime=stamp, allocation_epoch=stamp)
    queue = dict(jobs=[dict(job_id="7", state="PENDING", workdir="/calc/7", dependency="(null)")])
    observation = dict(jobs=[dict(job_id="7", status="pending", raw_state="PENDING", workdir="/calc/7")])
    expected = stamp if stamp and stamp.startswith("2027-") else None

    def reduce(_snapshot, job_id, path):
        return lifecycle._job_scheduler(observation, job, job_id, path, queue)

    summary = reduce({}, "7", "/calc/7")
    assert "node_list" not in summary["resources"] and summary["dependency"] is None
    assert summary["reason"] == "Resources"
    scheduler = inspect_job(summary, {}, job)["scheduler"]
    assert scheduler.get("estimated_start_time") == expected
    assert all(scheduler[k] is None for k in ("start_time", "allocation_epoch", "node", "exit_code"))
    row = overview.SnapshotRows(dict(jobs=dict(lookup_by_job={"7": job}))).summary(
        reduce, "7", "/calc/7"
    )
    assert row.get("estimated_start_time") == expected
    assert row.get("allocation_epoch") is None and row.get("exit_code") is None


@pytest.mark.parametrize("override,unallocated", [
    ({}, True),
    ({"NodeList": "cn1"}, False),
    ({"BatchHost": "cn1"}, False),
    ({"ElapsedRaw": "1"}, False),
    ({"BatchExitCode": "0:15"}, False),
    ({"AllocCPUS": "4", "AllocTRES": "", "TotalCPU": "00:00:00"}, True),
    ({"AllocCPUS": "4"}, False),
    ({"AllocTRES": "cpu=4", "TotalCPU": "00:00:00"}, False),
    ({"TotalCPU": "00:00:00.008"}, False),
    ({"steps": [{"JobId": "7.batch"}]}, False),
    ({"NodeList": "(null)"}, False),
])
def test_cancelled_accounting_preserves_real_runs_and_prestart_receipt(override, unallocated):
    from chem_compute_vasp.run_inspection import inspect_job

    lifecycle = load_mcp_module("mcp_lifecycle_status")
    overview = load_mcp_module("project_status_overview_evidence")
    job = dict(JobId="7", JobState="CANCELLED", WorkDir="/calc/7", NodeList="None assigned",
               ElapsedRaw="0", AllocCPUS="0", StartTime="2026-12-20T12:00:00", ExitCode="0:0")
    job.update(override)
    data = dict(status="completed", scheduler_timezone="UTC", queue=dict(completeness="complete", jobs=[]),
                transport_receipt=dict(status="fixture"), jobs=dict(lookup_by_job={"7": job}))
    row = overview.SnapshotRows(data).summary(lifecycle.job_progress_summary, "7", job["WorkDir"])
    assert row["status"] == "cancelled" and row["scheduler_terminal_confirmed"], row
    inspected = inspect_job(row, dict(path_status="observed", resolved_workdir=job["WorkDir"]), job)
    scheduler = inspected["scheduler"]
    assert scheduler["state"] == "CANCELLED"
    if unallocated:
        assert "cpus" not in row["resources"]
        assert row["allocation_status"] == "cancelled_before_start"
        assert row.get("allocation_epoch") is None and row.get("exit_code") is None
        assert scheduler["allocation_status"] == "cancelled_before_start"
        assert inspected["classification"]["state"] == "cancelled_before_start"
        assert inspected["classification"]["recommended_action"] == "review_cancellation"
        assert scheduler["unallocated_receipt"]["StartTime"] == job["StartTime"]
        assert scheduler["unallocated_receipt"]["ExitCode"] == "0:0"
        assert all(scheduler[k] is None for k in ("node", "start_time", "elapsed_seconds", "allocation_epoch", "exit_code"))
        assert not row.get("numerical_evidence")
    else:
        assert scheduler["start_time"] == row["allocation_epoch"] == job["StartTime"]
        assert inspected["classification"]["state"] == "runtime_failed"
        assert scheduler["exit_code"] == "0:0"


def test_neb_status_preserves_aligned_forces_beyond_log_limit(probe, tmp_path):
    root = tmp_path.resolve() / "1"
    (root / "INCAR").write_text("ISIF=2; IMAGES=2; EDIFFG = -0.02 ! active\n")
    for i in range(4):
        path = root / f"{i:02d}"
        path.mkdir()
        (path / "OSZICAR").write_text(" 3 F= -3 E0= -3\n" + "DAV: 4 -10.0\n"*800)
        (path / "OUTCAR").write_text(
            " Iteration 3( 8)\n POSITION TOTAL-FORCE\n ---\n 0 0 0 1 0 0\n ---\n"
            " free energy TOTEN = -3 eV\n NEB: Tangent\n"
            f" FORCES: max atom, RMS 0.0{i} 0.002\n Iteration 4( 1)\n" + " DAV\n"*65000)
    band = probe[0]([1], inspection_level="summary")["neb_progress"][str(root)]
    assert band["max_optimizer_force_ev_per_ang"] == 0.02 and len(probe[1]) == 1
    assert band["force_ratio"] == 1 and band["peak_images"] == ["02"]
    assert band["common_step"] == 3
    assert band["images"][0]["neb_optimizer_max_force_ev_per_ang"] == 0.01
    preview = load_mcp_module("mcp_delivery")._preview
    job = {"job_id": "1", "identity": "matched", "neb_progress": band}
    short = preview({"jobs": [job]})["row_previews"]["jobs"]["rows"][0]["neb_progress"]
    assert short["image_forces_ev_per_ang"] == {"01": 0.01, "02": 0.02}
    assert short["common_step"] == 3 and short["force_ratio"] == 1
    assert "neb_progress" not in preview({"jobs": [dict(job, identity="unknown")]})["row_previews"]["jobs"]["rows"][0]
    (root / "02/OSZICAR").write_text(" 4 F= -4 E0= -4\n")
    mixed = probe[0]([1], inspection_level="summary")["neb_progress"][str(root)]
    assert "max_optimizer_force_ev_per_ang" not in mixed
    assert mixed["images"][1]["neb_optimizer_max_force_ev_per_ang"] is None


def test_combined_monitor_keeps_progress_and_band_in_one_directory(tmp_path):
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    root = tmp_path.resolve()
    path = root / "band test"
    path.mkdir()
    (path / "INCAR").write_text("IMAGES=1\nEDIFFG=-0.02\n")
    for i in range(3):
        (path / f"{i:02}").mkdir()
    (path / "01/OSZICAR").write_text(" 1 F= -1 E0= -1\n")
    (path / "01/OUTCAR").write_text(
        " Iteration 1(1)\n POSITION TOTAL-FORCE\n ---\n 0 0 0 1 0 0\n ---\n"
        " free energy TOTEN = -1 eV\n NEB: Tangent\n FORCES: max atom, RMS 0.01 0.001\n")
    token = monitor._MONITOR_ROOT.set(str(root))
    try:
        script = monitor.build_remote_vasp_monitor_snapshot_script(
            [], [str(path)], 32, include_shared_sources=False, include_convergence_evidence=True,
        )
    finally:
        monitor._MONITOR_ROOT.reset(token)
    run = subprocess.run(["bash", "-c", script], capture_output=True, check=True, timeout=20)
    frames = monitor.parse_remote_vasp_monitor_frames(run.stdout.decode())
    assert {f["source"] for f in frames if f["status"] == "observed"} >= {"progress", "images", "convergence"}
    assert monitor._band_progress(frames)[str(path)]["force_ratio"] == 0.5


def test_neb_status_reads_each_image_in_one_snapshot(probe, tmp_path):
    root = tmp_path.resolve() / "1"
    (root / "INCAR").write_text("ISIF=2; IMAGES = 8 ! internal\n")
    for i in range(10):
        path = root / f"{i:02d}"
        path.mkdir()
        (path / "OSZICAR").write_text(f"DAV: {3 + i % 2} -10.0\n")
    result = probe[0]([1], execute=True, inspection_level="summary")
    band = result["neb_progress"][str(root)]
    assert band["image_sequence_verified"] and len(probe[1]) == 1
    assert band["started_count"] == band["intermediate_count"] == 8
    assert band["output_activity"]["status"] == "recent_output"
    os.utime(root / "02/OSZICAR", (1, 1))
    quiet = probe[0]([1], inspection_level="summary")["neb_progress"][str(root)]
    assert quiet["output_activity"]["quiet_images"] == ["02"]
    assert not quiet["output_activity"]["stall_confirmed"]
    assert band["electronic_step_range"] == [3, 4]
    assert band["completed_ionic_steps_range"] == [0, 0]
    assert band["ionic_step_range"] == [1, 1]
    preview = load_mcp_module("mcp_delivery")._preview
    job = {"job_id": "1", "identity": "matched", "neb_progress": band}
    short = preview({"jobs": [job]})["row_previews"]["jobs"]["rows"][0]["neb_progress"]
    assert short["started_count"] == short["intermediate_count"] == 8
    assert short["electronic_step_range"] == [3, 4]
    assert short["image_electronic_steps"] == {f"{i:02d}": 3 + i % 2 for i in range(1, 9)}
    bad = preview({"jobs": [dict(job, identity="mismatch")]})["row_previews"]["jobs"]["rows"][0]
    assert "neb_progress" not in bad
    for i in range(1, 9):
        (root / f"{i:02d}/OUTCAR").write_text(
            f"LOOP: cpu time 1: real time {i}.0\nTOTAL-FORCE (eV/Angst)\nNEB: projection\n"
            "FORCES: max atom, RMS 0.045 0.02\n"
        )
        (root / f"{i:02d}/OSZICAR").write_text(f"1 F= -{i} E0= -{i}\n")
    band = probe[0]([1], inspection_level="summary")["neb_progress"][str(root)]
    assert band["slowest_last_loop_images"] == ["08"]
    assert band["highest_internal_images"] == ["01"]
    assert band["images"][0]["neb_optimizer_max_force_ev_per_ang"] == 0.045
    (root / "02/OSZICAR").unlink()
    (root / "03/OUTCAR").write_text("Segmentation fault\n")
    (root / "01/OSZICAR").write_text("1 F= -1 E0= -1\nDAV: 2 -1\n")
    band = probe[0]([1], execute=True)["neb_progress"][str(root)]
    assert band["abnormal_images"] == ["03"]
    assert band["unknown_images"] == ["02"]
    assert band["images"][0]["energy_ev"] == -1


def test_live_and_final(probe):
    inspect, calls = probe
    result = inspect(range(1, 9))
    rows = result["tasks"]
    assert len(calls) == 2
    assert rows[0]["scheduler"]["scheduler_timezone"] == "UTC"
    assert rows[6]["scheduler"]["scheduler_timezone"] == "UTC"
    assert rows[0]["ionic"]["active_fmax_ev_per_angstrom"] == 0.01, str(rows[0])
    assert rows[0]["ionic"]["raw_fmax_ev_per_angstrom"] == 3
    assert rows[0]["ionic"]["max_force_atom"] == 2
    assert rows[0]["ionic"]["recent_energies_ev"] == [-1, -2, -3, -4, -5]
    assert rows[0]["ionic"]["status"] == "improving"
    assert rows[1]["scf"]["nelm_contact"] is True
    assert [r["classification"]["state"] for r in rows] == [
        "running",
        "scf_unhealthy",
        "ionic_stalled",
        "converged",
        "completed_unverified",
        "running",
        "pending",
        "structure_review",
    ]
    assert "outcar_unavailable" in rows[5]["classification"]["blockers"]
    assert result["transport_status"] == "completed"


@pytest.mark.parametrize("step,reached", [(53, True), (54, True), (60, True), (60, False)])
def test_terminal_ediff_and_independent_force_trends(probe, tmp_path, step, reached):
    inspect, _ = probe
    path = tmp_path / "4" / "OUTCAR"
    text = path.read_text().replace("Iteration 5( 4)", f"Iteration 5( {step})")
    if not reached:
        text = text.rsplit("aborting loop because EDIFF is reached", 1)
        text = "aborting loop because NELM reached".join(text)
    path.write_text(text)
    row = inspect([4])["tasks"][0]
    assert row["classification"]["state"] == ("converged" if reached else "completed_unverified"), row["classification"]
    assert row["scf"]["status"] == ("healthy" if step < 54 else "warning")
    assert row["scf"]["nelm_contact"] == (step == 60)
    assert row["scf"]["last_electronic_step"] == step
    if reached:
        assert not row["classification"]["blockers"]
        assert row["classification"]["recommended_action"] == "collect_results"
    ionic = row["ionic"]
    assert ionic["raw_force_trend"]["label"] == "flat"
    assert ionic["active_force_trend"]["label"] == "down"
    assert ionic["raw_max_force_atom"] == 1
    assert ionic["active_max_force_atom"] == 2
    assert ionic["active_fmax_ev_per_angstrom"] == 0.01
    assert ionic["raw_fmax_ev_per_angstrom"] == 3


def test_selective_upgrade(probe):
    inspect, calls = probe
    result = inspect(range(1, 33), max_detail_tasks=3, detail_job_ids=["32"])
    assert len(calls) == 2
    assert result["escalated_task_ids"] == ["32", "2", "3"], str(result["tasks"][2])
    assert result["tasks"][0]["classification_state"] == "running"
    assert result["tasks"][31]["evidence_level"] == "detailed"
    assert sum(result["counts"].values()) == 32
    result = inspect([4], inspection_level="summary")
    assert len(calls) == 1
    assert result["tasks"][0]["classification_state"] == "completed_unverified"


def test_project_uses_same_observation_and_cache_identity(probe):
    inspect, calls = probe
    result = inspect([1, 4], project=True, inspection_level="detailed", max_age_seconds=60)
    assert len(calls) == 2
    assert result["classification_counts"] == {"running": 1, "converged": 1}
    assert result["counts"] == {"running": 1, "completed": 1}
    assert result["jobs"][0]["numerical_evidence"]["active_max_force_ev_per_ang"] == 0.01
    assert result["jobs"][0]["inspection"]["ionic"]["raw_fmax_ev_per_angstrom"] == 3
    summary = inspect([1, 4], project=True, inspection_level="summary", max_age_seconds=60)
    assert len(calls) == 1
    assert summary["classification_counts"] == {"running": 1, "completed_unverified": 1}


def test_integrity_and_explicit_structure_checks(probe, tmp_path):
    inspect, _ = probe
    check = {"bonds": [{"i_1based": 1, "j_1based": 2, "min_ang": 0.5, "max_ang": 0.8}]}
    row = inspect([4], structure_checks={"4": check})["tasks"][0]
    assert row["classification"]["state"] == "structure_review"
    assert row["structure"]["adsorbate_issues"] == ["chemical_bond_changed:1:2"]
    output = tmp_path / "4" / "OUTCAR"
    output.write_text(output.read_text().split("General timing")[0])
    row = inspect([4])["tasks"][0]
    assert "normal_termination_missing" in row["classification"]["blockers"]
    assert row["classification"]["state"] == "completed_unverified"
    (tmp_path / "1" / "vasp.err").write_text("BRMIX: very serious problems\n")
    (tmp_path / "3" / "CONTCAR").unlink()
    for name in ("OSZICAR", "OUTCAR"):
        os.utime(tmp_path / "9" / name, (1700000000, 1700000000))
    rows = inspect([1, 3, 9])["tasks"]
    assert rows[0]["scf"]["error_markers"] == ["BRMIX"]
    assert rows[0]["classification"]["state"] == "scf_unhealthy"
    assert rows[1]["structure"]["status"] == "unavailable"
    assert rows[1]["ionic"]["active_fmax_ev_per_angstrom"] == 0.2
    assert "output_stale" in rows[2]["classification"]["blockers"]


def test_partial_transport_preserves_individual_observations(probe):
    inspect, _ = probe
    batch = load_mcp_module("vasp_run_inspection")
    source = inspect([1, 2], inspection_level="summary")["monitor_snapshot"]
    snapshot = source["result"]
    snapshot["status"] = "partial"
    snapshot["jobs"]["lookup_by_job"].pop("2")
    seen = []

    def timeout(**kwargs):
        seen.append(kwargs["arguments"]["workdirs"])
        raise TimeoutError

    result = batch.inspect_snapshot(
        source,
        ["1", "2"],
        [r["workdir"] for r in snapshot["progress"]],
        {},
        {},
        float(10**10),
        timeout,
    )
    first, second = result["tasks"]
    assert seen == [[first["workdir"]]]
    assert result["transport_status"] == "partial"
    assert first["inspection_status"] == "partial"
    assert first["ionic"]["energy_ev"] == -5.0
    assert second["inspection_status"] == second["classification"]["state"] == "unknown"
    assert second["ionic"]["energy_ev"] is None


def test_final_checks_do_not_promote_scheduler_or_old_cycles(probe, tmp_path):
    inspect, _ = probe
    output = tmp_path / "4" / "OUTCAR"
    output.write_text(output.read_text().replace("EDIFF is reached", "EDIFF was not reached", 1))
    terminal = inspect([4])["tasks"][0]
    assert terminal["classification"]["state"] == "completed_unverified"
    assert terminal["scf"]["unconfirmed_cycles"] == 1
    assert not terminal["final_evidence"]["all_electronic_cycles_converged"]
    # A marker in a still-live allocation cannot be a terminal observation.
    live = tmp_path / "1" / "OUTCAR"
    live.write_text(output.read_text().replace("EDIFF was not reached", "EDIFF is reached"))
    running = inspect([1])["tasks"][0]
    assert running["classification"]["state"] == "running"
    assert "final_evidence" not in running
    live.write_text(
        live.read_text() + " Iteration 6( 1)\n POSITION TOTAL-FORCE\n ---\n 0 0 0 9 9 9\n"
    )
    ionic = inspect([1])["tasks"][0]["ionic"]
    assert ionic["active_fmax_ev_per_angstrom"] == 0.01 and ionic["newer_force_block_incomplete"]


def test_detail_cap_spans_sites_and_pages():
    mod = load_mcp_module("vasp_run_inspection")
    budget = mod.DetailBudget({"max_detail_tasks": 3}, 64)
    assert [budget.reserve(count) for count in [2, 8, 5]] == [2, 1, 0]


def test_project_anomaly_filter_includes_force_and_scf(probe):
    inspect, _ = probe
    result = inspect([1, 2, 3], project=True, anomalies_only=True)
    assert set(row["job_id"] for row in result["jobs"]) == {"2", "3"}
    assert result["anomaly_reason_counts"]["ionic_stalled"] == 1
    assert result["anomaly_reason_counts"]["scf_unhealthy"] == 1


def test_project_progress_question_keeps_unavailable_terminal_output_across_pages(probe, tmp_path):
    inspect, calls = probe
    question = "看下这批计算进度\uff0c哪些真的需要我管\uff1f"
    catalog = load_chem_mcp_server().chem_compute_list_tools(
        dict(server="compute", query=question, detail="index")
    )
    assert {"chem_compute_project_tasks", "chem_compute_project_status"} <= {
        row["name"] for row in catalog["tools"]
    }
    outcar = tmp_path / "4" / "OUTCAR"
    original = outcar.read_bytes()
    outcar.unlink()
    ids = list(range(1, 9))
    args = dict(project=True, anomalies_only=True, limit=2)
    first = inspect(ids, **args)
    assert first["counts"] == {"running": 4, "completed": 3, "pending": 1}
    assert first["anomaly_jobs"] == 5
    rows = list(first["jobs"])
    page = first
    while page["next_offset"] is not None:
        page = inspect(ids, **args, page_token=first["page_token"], offset=page["next_offset"])
        assert page["reads"] == 0 and not calls
        rows.extend(page["jobs"])
    assert [row["job_id"] for row in rows] == ["2", "3", "4", "5", "8"]
    missing = rows[2]
    assert missing["anomaly_reasons"] == ["terminal_output_unavailable"]
    assert "OUTCAR" in missing["next_step"] and "chem_compute_project_tasks" in missing["next_step"]
    assert missing["progress_status"] == "observed" and not outcar.exists()

    outcar.write_bytes(original)
    updated = inspect(ids, project=True, anomaly_reasons=["terminal_output_unavailable"])
    assert not updated["jobs"] and updated["anomaly_jobs"] == 4


def test_bounded_delivery_keeps_anomalies_and_detail_reference(probe, monkeypatch):
    inspect, _ = probe
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    plan = monitor._monitor_request_batches
    batches = []

    def record_batches(*args, **kwargs):
        parts = plan(*args, **kwargs)
        batches.append(len(parts))
        return parts

    monkeypatch.setattr(monitor, "_monitor_request_batches", record_batches)
    results = load_mcp_module("mcp_results")
    delivery = load_mcp_module("mcp_delivery")
    raw = inspect(range(1, 33), inspection_level="detailed")
    reply = delivery.bounded_reply(results.mcp_success_call_result(raw))
    assert (
        len(reply.model_dump_json(by_alias=True, exclude_none=True).encode()) <= delivery.WIRE_LIMIT
    )
    data = reply.structuredContent
    assert "monitor_snapshot" not in data and "TOTAL-FORCE" not in str(data)
    assert data["task_count"] == 32 and data["counts"]["scf_unhealthy"] == 1
    assert len(data["escalated_task_ids"]) == 8
    if "delivery" in data:
        assert data["delivery"]["retrievable"]
        assert not data["row_previews"]["tasks"]["omitted"]
        assert data["row_previews"]["tasks"]["rows"][1]["classification_state"] == "scf_unhealthy"
        request = data["delivery"]["next_call"]["arguments"]
        detail = delivery.read_result(dict(request, result_path=["tasks", 1]))
        assert detail["value"]["scf"]["nelm_contact"]
    # Two logical observations. Long paths may require multiple transports
    # per observation, but each planned batch must be sent exactly once.
    assert len(batches) == 2
    assert len(probe[1]) == sum(batches)
    assert all(len(command.encode()) <= monitor.MONITOR_REMOTE_COMMAND_MAX_CHARS for command in probe[1])


@pytest.mark.parametrize("state", ["RUNNING", "PENDING"])
def test_inspection_skill_stdio(tmp_path, state):
    from _mcp_router_helpers import router_vasp_snapshot_fixture
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_real_run_status"
    args = skill_example("chem-vasp-real-compute-runbook", tool, case="vasp_inspection")
    args["target"] = "test-cluster"
    args["snapshot_arguments"] = dict(
        fixture_stdout=router_vasp_snapshot_fixture(
            job_id=args["job_ids"][0],
            workdir=args["workdirs"][0],
            state=state,
        )
    )
    if state == "RUNNING":
        from _mcp_router_helpers import router_monitor_frame
        from test_project_mcp_vasp_family import vasp_parser_file_frame

        root = args["workdirs"][0]
        fixture = args["snapshot_arguments"]["fixture_stdout"]
        fixture = fixture.replace(router_monitor_frame(source="images", key=root, payload=""),
                                  router_monitor_frame(source="images", key=root, payload="IMAGES=1\n00\n01\n02"))
        args["snapshot_arguments"]["fixture_stdout"] = fixture + vasp_parser_file_frame(
            source="image_file", requested_path=root + "/01/OSZICAR", payload="DAV: 2 -10.0\n"
        )
    process = start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    )
    try:
        initialize_mcp(process)
        result = call_mcp_tool(process, tool, args, 2)
        assert result["monitoring_evidence_status"] == "PASS"
        assert not result["can_promote_to_success"]
        assert result["tasks"][0]["classification"]["state"] == state.lower()
        if state == "RUNNING":
            assert result["neb_progress"][root]["electronic_step_range"] == [2, 2]
        if state == "PENDING":
            row = result["tasks"][0]["scheduler"]
            assert row["node"] is None and row["exit_code"] is None
            assert row.get("estimated_start_time") is None and row["start_time"] is None
        assert not (result.keys() & {"scheduler", "progress", "monitor_snapshot"})
    finally:
        process.terminate()
        process.wait(timeout=10)
