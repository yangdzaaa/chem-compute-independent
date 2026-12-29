from __future__ import annotations

import base64
import gzip
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "mcp"))

from test_project_mcp_remote import monitor_snapshot_frame  # noqa: E402


@pytest.mark.parametrize("tool", ["squeue", "remote-vasp-monitor-snapshot", "other"])
def test_only_queue_and_monitor_enable_transport_compression(tool, monkeypatch):
    from chem_compute_core import runtime_support

    def inspect(argv, **kwargs):
        assert ("-C" in argv) == (tool != "other")
        assert "-T" in argv and "-x" in argv
        raise OSError("test stops before transport")

    monkeypatch.setattr(runtime_support.subprocess, "Popen", inspect)
    result = runtime_support.run_remote_snapshot_process(
        target="default", remote_command="ignored", timeout_seconds=1,
        tool_id=tool, side_effect_level="P3_remote_probe",
    )
    assert result["failure_class"] == "launch_error"


@pytest.mark.skipif(os.name != "posix", reason="OpenSSH Unix control socket")
def test_overview_shares_ssh_only_between_own_probes(monkeypatch):
    from chem_compute_core import runtime_support as runtime

    commands = []

    def observe(argv, **kw):
        commands.append(argv)
        raise OSError("local test")

    def probe(tool):
        runtime.run_remote_snapshot_process(
            target="default", remote_command="ignored", timeout_seconds=1,
            tool_id=tool, side_effect_level="P3_remote_probe",
        )

    monkeypatch.setattr(runtime.subprocess, "Popen", observe)
    with runtime.snapshot_connection_scope(runtime.normalize_remote_target("default")):
        probe("squeue")
        probe("remote-vasp-monitor-snapshot")
        probe("unrelated")
    probe("squeue")
    slots = [cmd[cmd.index("-S")+1] for cmd in commands[:2]]
    assert slots[0] == slots[1]
    assert not Path(slots[0]).parent.exists()
    assert all("-S" not in cmd for cmd in commands[2:])


def test_queue_disconnect_cannot_restart_timeout(monkeypatch):
    cluster = importlib.import_module("servers.remote_cluster")
    clock = [0]
    budgets = []

    def read(**kwargs):
        budgets.append(kwargs["timeout_seconds"])
        clock[0] += 4
        return dict(status="failed", exit_code=255, stderr="Connection closed by peer port 22")

    monkeypatch.setattr(cluster, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", read)
    for budget in (3, 9):
        cluster.remote_text_or_fixture({"target":"default","timeout_seconds":budget}, "squeue",
            tool_id="squeue", side_effect_level="P3_remote_probe", preserve_stdout=True)
    assert budgets == [3, 9, 5]


@pytest.mark.parametrize("evicted", [False, True])
def test_status_only_batches_exact_jobs_and_keeps_progress(tmp_path, monkeypatch, evicted):
    import shlex

    cluster = importlib.import_module("servers.remote_cluster")
    requests = []
    ids = [str(n) for n in range(101, 109)]
    paths = []
    for job in ids:
        path = tmp_path / ("long-工作目录-" + job)
        path.mkdir()
        (path / "OUTCAR").write_text(" NELM = 120\n" +
            "".join(f" FORCES: max atom, RMS = {i}.00 0.11\n" for i in range(30)) +
            " Iteration    3(  7)\n LOOP:  cpu time  3.2: real time  4.7\n")
        (path / "OSZICAR").write_text(" 1 F= -245.1 E0= -245.0\nDAV:   7  -123.45\n")
        (path / "vasp.err").write_text("tail\n")
        paths.append(str(path))
    counts = tmp_path / "calls"
    shell = r"""
squeue() {
    echo "queue $*" >> "$COUNTS"
    if [[ "$EVICTED" == yes && "$*" == *"--jobs="* ]]; then
        echo 'slurm_load_jobs error: Invalid job id specified' >&2
        return 1
    fi
    for n in {101..106}; do
        echo "$n|compute|vasp|user|RUNNING|00:05|1|cn1|$ROOT/long-工作目录-$n|(null)"
    done
    echo "107|compute|vasp|user|PENDING|00:00|1|Priority|$ROOT/long-工作目录-107|afterok:101"
    if [[ "$*" != *"--jobs="* ]]; then echo '999|compute|x|user|PENDING|0|1|x|/unrelated|'; fi
}
scontrol() {
    echo "control $*" >> "$COUNTS"
    if [[ "$3" == 108 ]]; then echo 'slurm_load_jobs error: Invalid job id specified' >&2; return 1; fi
    state=RUNNING; if [[ "$3" == 107 ]]; then state=PENDING; fi
    echo "JobId=$3 JobState=$state WorkDir=$ROOT/long-工作目录-$3 TimeLimit=01:00:00 StartTime=2023-11-14T22:13:19"
}
sacct() {
    echo "acct $*" >> "$COUNTS"
    echo 'JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit'
    echo "108|vasp|COMPLETED|0:0|cn1|$ROOT/long-工作目录-108|2023-11-14T22:13:19|2023-11-14T22:03:19"
    echo '108.batch|vasp|FAILED|1:0|cn1|/wrong-step||'
}
stat() { echo "25 1700000000"; }
export -f squeue scontrol sacct stat
"""

    def execute(**kwargs):
        requests.append(kwargs)
        command = kwargs["remote_command"]
        assert len(command.encode()) <= 24000
        assert "sinfo " not in command and "show partition" not in command
        completed = subprocess.run(["bash", "-c", shell + shlex.split(command)[2]],
            env={**os.environ, "COUNTS": str(counts), "ROOT": str(tmp_path),
                 "EVICTED": "yes" if evicted else "no"}, capture_output=True, check=True, timeout=15)
        assert not completed.stderr, completed.stderr
        return {"status": "completed", "_stdout_bytes": completed.stdout}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", execute)
    snapshot = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": str(tmp_path), "job_ids": ids,
        "status_only": True, "workdirs": paths[::-1], "timeout_seconds": 15, "lines": 1,
    })
    assert len(requests) == 1
    assert snapshot["status"] == "completed", snapshot["sources"]
    assert snapshot["jobs"]["lookup_by_job"]["108"]["detail_source"] == "sacct"
    assert snapshot["jobs"]["lookup_by_job"]["101"]["JobState"] == "RUNNING"
    assert not snapshot["logs"] and not snapshot["nodes"] and not snapshot["images"]
    assert [j["job_id"] for j in snapshot["queue"]["jobs"]] == ids[:-1]
    assert snapshot["queue"]["jobs"][-1]["dependency"] == "afterok:101"
    progress = {task["workdir"]: task for task in snapshot["progress"]}
    assert set(progress) == set(paths) - {paths[6]}
    for task in progress.values():
        assert "NELM = 120" in task["outcar_nelm"]
        assert "Iteration" in task["latest_outcar_iteration"]
        assert "LOOP:" in task["latest_outcar_loop"]
        assert len(task["recent_outcar_forces"].splitlines()) == 20
        assert "29.00" in task["recent_outcar_forces"].splitlines()[-1]
        assert "1 F= -245.1" in task["recent_oszicar_ionic"]
        assert "-123.45" in task["oszicar_tail"]
        assert "tail" in task["vasp_err_tail"]
    calls = counts.read_text().splitlines()
    assert len([line for line in calls if line.startswith("acct ")]) == 1
    assert any("--jobs=" + ",".join(ids) in line for line in calls)
    assert len([line for line in calls if line.startswith("control ")]) == 7
    assert not any("show job 108 " in line for line in calls)


@pytest.mark.parametrize("partial", [False, True])
def test_status_only_skips_controller_only_for_unambiguous_finished_allocations(tmp_path, monkeypatch, partial):
    import shlex

    cluster = importlib.import_module("servers.remote_cluster")
    calls = tmp_path / "calls"
    shell = r"""
squeue() { if [[ "$BAD" == yes ]]; then echo '8|incomplete'; fi; }
scontrol() { echo "$3" >> "$CALLS"; echo 'slurm_load_jobs error: Invalid job id specified' >&2; return 1; }
sacct() {
    echo 'JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit'
    for id in 1 2 2 3 4 5 6 7.batch 8_2; do
        state=COMPLETED; path="$ROOT/$id"; rc=0:0
        case "$id" in
            3) state=RUNNING ;;
            4) path=/other ;;
            5) rc=1:0 ;;
            6) path="$ROOT/../other" ;;
            8_2) state=TIMEOUT; rc=0:15 ;;
        esac
        echo "$id|vasp|$state|$rc|cn1|$path|2023-11-14T22:13:19|2023-11-14T22:03:19"
    done
}
export -f squeue scontrol sacct
"""

    def execute(**kwargs):
        completed = subprocess.run(["bash", "-c", shell + shlex.split(kwargs["remote_command"])[2]],
            env={**os.environ, "CALLS": str(calls), "ROOT": str(tmp_path), "BAD": "yes" if partial else "no"},
            capture_output=True, check=True, timeout=15)
        assert not completed.stderr, completed.stderr
        return {"status": "completed", "_stdout_bytes": completed.stdout}

    ids = ["1", "2", "3", "4", "5", "6", "7", "8_2"]
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", execute)
    result = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": str(tmp_path), "job_ids": ids, "status_only": True,
    })
    assert sorted(calls.read_text().splitlines()) == (ids if partial else ids[1:7])
    assert result["jobs"]["lookup_by_job"]["8_2"]["JobState"] == "TIMEOUT"
    assert result["jobs"]["errors_by_job"]["2"]["failure_class"] == "scheduler_job_duplicate"
    if not partial:
        previous = calls.read_text()
        complete = cluster.remote_vasp_monitor_snapshot({
            "target": "default", "remote_root": str(tmp_path), "job_ids": ["1", "8_2"], "status_only": True,
        })
        assert complete["status"] == "completed"
        assert calls.read_text() == previous


@pytest.mark.parametrize("start", ["2023-11-14T22:13:20", "Unknown"])
def test_status_only_running_job_excludes_stale_signals_before_classification(start):
    cluster = importlib.import_module("servers.remote_cluster")
    directory = "/test/1"
    progress = "__CHEM_TASK__|/test/1\n"
    for name, mtime, tail in [("OUTCAR", 1699999999, "ZBRENT: fatal error in bracketing"),
                               ("OSZICAR", 1700000001, "DAV: 2 -80.5")]:
        path = f"{directory}/{name}".encode().hex()
        progress += f"__CHEM_FILE_META__|{name}|observed|128|{path}||{mtime}\n"
        progress += f"__CHEM_TAIL__|{name}\n{tail}\n__CHEM_ENDTAIL__\n"
    progress += "__CHEM_LATEST_ITERATION__|Iteration 33(7)\n__CHEM_FORCE_SUMMARY__|FORCES: max atom 1.5"
    frames = (
        monitor_snapshot_frame(source="queue", payload="1|c|v|u|RUNNING|0|1|cn1|/test/1|")
        + monitor_snapshot_frame(source="scontrol", key="1",
                                 payload=f"JobId=1 JobState=RUNNING StartTime={start} WorkDir=/test/1")
        + monitor_snapshot_frame(source="progress", key=directory, payload=progress)
    )
    result = cluster.remote_vasp_monitor_snapshot({
        "status_only": True, "job_ids": ["1"], "workdirs": [directory], "fixture_stdout": frames,
    })
    assert result["jobs"]["lookup_by_job"]["1"]["JobState"] == "RUNNING"
    item = result["progress"][0]
    assert not item.get("outcar_tail") and not item.get("latest_outcar_iteration")
    assert not item.get("recent_outcar_forces") and not result["fatal_markers"]
    assert bool(item.get("oszicar_tail")) is (start != "Unknown")
    assert item["excluded_outputs"]["OUTCAR"]["failure_class"] == (
        "output_predates_allocation" if start != "Unknown" else "output_allocation_time_unverified"
    )
    assert result["tasks"][0]["status"] == "partial"


@pytest.mark.parametrize("dated", [True, False])
def test_status_only_accounting_exact_allocation_and_missing_identity(dated):
    cluster = importlib.import_module("servers.remote_cluster")
    frames = (
        monitor_snapshot_frame(source="queue", payload="999_1|compute|x|user|RUNNING|0|1|cn1|/else|\n12")
        + monitor_snapshot_frame(source="nodes", payload="", status="not_applicable")
        + monitor_snapshot_frame(source="partitions", payload="", status="not_applicable")
        + "".join(monitor_snapshot_frame(source="scontrol", key=job, payload="", status="missing")
                  for job in ("1", "2", "3_1"))
        + monitor_snapshot_frame(source="sacct", key="1,2,3_1", payload=(
            "JobID|State|ExitCode|WorkDir|Submit|Start\n"
            f"1|COMPLETED|0:0|/test/1|2026-11-25T12:00:00|{'2026-11-25T12:01:00' if dated else ''}\n"
            "2.batch|FAILED|1:0|/test/2||\n"
            "3_1|CANCELLED|0:15|/test/3||\n3_1|FAILED|1:0|/test/3||\n"))
    )
    result = cluster.remote_vasp_monitor_snapshot({
        "status_only": True, "job_ids": ["1", "2", "3_1"], "fixture_stdout": frames,
    })
    assert result["status"] == "partial"
    assert not result["queue"]["jobs"]
    assert result["queue"]["completeness"] == "partial"
    assert result["queue"]["parse_failures"] == ["12"]
    if dated:
        assert result["jobs"]["lookup_by_job"]["1"]["JobState"] == "COMPLETED"
    else:
        assert result["jobs"]["lookup_by_job"]["1"] is None
        assert result["jobs"]["accounting_by_job"]["1"]["reconciliation_required"]
        assert result["jobs"]["errors_by_job"]["1"]["failure_class"] == "scheduler_terminal_state_unconfirmed"
    assert result["jobs"]["lookup_by_job"]["2"] is None
    assert result["jobs"]["errors_by_job"]["2"]["failure_class"] == "scheduler_job_not_found"
    assert result["jobs"]["errors_by_job"]["3_1"]["failure_class"] == "scheduler_job_duplicate"


def test_status_only_unavailable_accounting_and_out_of_root_file(tmp_path, monkeypatch):
    import shlex

    cluster = importlib.import_module("servers.remote_cluster")
    root = tmp_path / "allowed"
    path = root / "task"
    path.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.write_text("sensitive text")
    (path / "OSZICAR").symlink_to(outside)

    def execute(**kwargs):
        shell = (
            "squeue() { return 0; }\n"
            "scontrol() { echo 'slurm_load_jobs error: Invalid job id specified' >&2; return 1; }\n"
            "sacct() { echo 'sacct: error: slurmdbd: Connection refused' >&2; return 1; }\n"
            "export -f squeue scontrol sacct\n"
        )
        completed = subprocess.run(["bash", "-c", shell + shlex.split(kwargs["remote_command"])[2]],
                                   capture_output=True, check=True, timeout=15)
        return {"status": "completed", "_stdout_bytes": completed.stdout}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", execute)
    result = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": str(root), "job_ids": ["1", "2"],
        "status_only": True, "workdirs": [str(path)],
    })
    assert result["status"] == "partial"
    assert result["jobs"]["lookup_by_job"] == {"1": None, "2": None}
    for job in ("1", "2"):
        assert result["jobs"]["errors_by_job"][job]["failure_class"] == "scheduler_accounting_unavailable"
    assert result["tasks"][0]["status"] == "partial"
    assert result["progress"][0]["files"]["OSZICAR"]["path_status"] == "failed"
    assert "sensitive text" not in json.dumps(result)


@pytest.mark.parametrize("args", [{"job_ids": []}, {"job_ids": ["*"]},
                                  {"job_ids": ["1"], "include_convergence_evidence": True}])
def test_status_only_scope_rejected_before_invoking_remote(args):
    cluster = importlib.import_module("servers.remote_cluster")
    with pytest.raises(ValueError, match="monitor_status_only"):
        cluster.remote_vasp_monitor_snapshot({"status_only": True, "fixture_stdout": "", **args})


def test_monitor_batches_share_deadline_and_keep_completed_evidence(monkeypatch):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    cluster = importlib.import_module("servers.remote_cluster")
    now = [0.0]
    calls = []
    workdirs = [f"/test/run-{index}" for index in range(3)]
    monkeypatch.setattr(monitor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(monitor, "_monitor_request_batches", lambda *a, **kw: [([], [p]) for p in workdirs])

    def run(**kwargs):
        calls.append(kwargs)
        now[0] += 6
        return {"status": "completed", "stdout": monitor_snapshot_frame(
            source="queue", payload="1|cpu|vasp|user|RUNNING|00:01|1|node|/test/run-0"
        )}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", run)
    result = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": "/test", "workdirs": workdirs, "timeout_seconds": 10,
    })
    assert [call["timeout_seconds"] for call in calls] == [10, 4]
    assert result["deadline_exceeded"] is True
    assert result["status"] == "partial"
    assert result["queue"]["jobs"][0]["job_id"] == "1"
    assert result["tasks"][-1]["status"] == "timeout"
    assert 'squeue -u "$(id -un)" -h' in calls[0]["remote_command"]
    assert "squeue -u" not in calls[1]["remote_command"]


def test_terminal_outcar_scan_can_use_its_own_budget_within_deadline(monkeypatch):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    cluster = importlib.import_module("servers.remote_cluster")
    calls = []
    monkeypatch.setattr(monitor.time, "monotonic", lambda: 0.)

    def run(**kwargs):
        calls.append(kwargs)
        return {"status": "completed", "stdout": monitor_snapshot_frame(source="queue", payload="")}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", run)
    for total in (100, 9):
        cluster.remote_vasp_monitor_snapshot({
            "target": "default", "remote_root": "/test", "workdirs": ["/test/run"],
            "include_convergence_evidence": True, "timeout_seconds": total,
        })
    for call, seconds in zip(calls, [25, 9], strict=True):
        command = call["remote_command"]
        # A larger embedded reader can trigger compression even for one directory.
        if command.startswith("bash -lc "):
            command = shlex.split(command)[2]
        if command.startswith("set -o pipefail; printf %s "):
            payload, pipe = command.removeprefix("set -o pipefail; printf %s ").split(" ", 1)
            assert pipe == "| base64 -d | gzip -dc | bash"
            command = gzip.decompress(base64.b64decode(payload, validate=True)).decode()
        assert 'if [ "$source" = convergence ]' in command
        assert f"timeout --kill-after=1s {seconds}.000s" in command
        assert "timeout --kill-after=1s 5.000s" in command


def test_long_convergence_path_preserves_tail_frames_and_budget(tmp_path):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    root = tmp_path / ("硅晶胞" * 14)
    workdir = root / "relax 'trial' 01"
    workdir.mkdir(parents=True)
    names = ("OUTCAR", "OSZICAR", "vasp.err")
    for name in names:
        (workdir / name).write_text(f"older\n{name} last line\n")
    token = monitor._MONITOR_ROOT.set(str(root))
    try:
        script = monitor.build_remote_vasp_monitor_snapshot_script(
            [], [str(workdir)], 1, include_shared_sources=False, include_convergence_evidence=True
        )
    finally:
        monitor._MONITOR_ROOT.reset(token)
    assert len(monitor.quote_linux(script).encode()) + 128 <= monitor.MONITOR_REMOTE_COMMAND_MAX_CHARS
    result = subprocess.run(["bash", "-c", script], capture_output=True, check=True, timeout=30)
    frames = monitor.parse_remote_vasp_monitor_frames(result.stdout)
    assert {f["key"]: f["payload"].strip() for f in frames if f["source"] == "log"} == {
        str(workdir / name): f"{name} last line" for name in names
    }
    assert any(f["source"] == "convergence" and f["key"] == str(workdir) for f in frames)


def test_unsplittable_monitor_request_stops_before_transport(monkeypatch):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    cluster = importlib.import_module("servers.remote_cluster")
    monkeypatch.setattr(monitor, "MONITOR_REMOTE_COMMAND_MAX_CHARS", 128)
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", lambda **kw: pytest.fail("oversized call"))
    result = cluster.remote_vasp_monitor_snapshot({
        "target": "fixture.invalid", "remote_root": "/test", "workdirs": ["/test/run"],
    })
    assert result["status"] == "blocked"
    assert any((source.get("error") or {}).get("failure_class") == "monitor_command_too_large"
               for source in result["sources"])


def test_monitor_script_bounds_sources_and_reads_structures_before_accounting():
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123"], ["/test/run"], 8, include_structure_files=True,
    )
    assert "timeout --kill-after=1s 5.000s" in script
    assert "monitor_source_timeout" in script
    assert script.index("POSCAR") < script.index("sacct -j")


def test_adaptive_pending_sample_skips_accounting_nodes_and_scientific_files(tmp_path):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    counts = tmp_path / "calls"
    fixture = (
        'squeue() { echo squeue >> "$CHEM_SAMPLE_CALLS"; }\n'
        'scontrol() { echo scontrol >> "$CHEM_SAMPLE_CALLS"; echo "JobId=123 JobState=PENDING WorkDir=/test/run"; }\n'
        'sacct() { echo sacct >> "$CHEM_SAMPLE_CALLS"; }\n'
        'sinfo() { echo sinfo >> "$CHEM_SAMPLE_CALLS"; }\n'
        'export -f squeue scontrol sacct sinfo\n'
    )
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123"], ["/test/run"], 8, adaptive_sampling=True, include_convergence_evidence=True)
    completed = subprocess.run(["bash", "-c", fixture + script], capture_output=True,
        text=True, check=True, timeout=10, env={**os.environ, "CHEM_SAMPLE_CALLS": str(counts)})
    frames = {frame["source_id"]: frame for frame in monitor.parse_remote_vasp_monitor_frames(completed.stdout)}
    assert counts.read_text().splitlines() == ["squeue", "scontrol"]
    for name in ("sacct:123", "nodes", "partitions", "progress:/test/run", "images:/test/run", "convergence:/test/run"):
        assert frames[name]["status"] == "not_applicable"
        assert not monitor._source_observation(frames[name]).required
    report = os.environ.get("CHEM_COMPUTE_SAMPLING_REPORT")
    if report:
        Path(report).write_text(json.dumps({"commands": counts.read_text().splitlines(),
                                           "reply_bytes": len(completed.stdout.encode())}))


@pytest.mark.parametrize("error", ["Invalid job id specified", "Permission denied"])
def test_adaptive_queue_rechecks_only_expired_ids(error):
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    fixture = r"""
squeue() {
    if [[ "$*" == *"--jobs="* ]]; then
        echo "slurm_load_jobs error: $QUEUE_ERROR" >&2
        return 1
    fi
    [[ "$1" == -u && "$2" == "$(id -un)" ]] || return 2
    echo "123|cpu|run|user|PENDING|0|1|Priority|/test/run|(null)"
    echo "9123|cpu|run|user|PENDING|0|1|Priority|/unrelated|(null)"
}
scontrol() { echo "JobId=$3 JobState=PENDING WorkDir=/test/run"; }
sacct() { return 1; }
export -f squeue scontrol sacct
"""
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123", "124"], [], 8, adaptive_sampling=True)
    result = subprocess.run(["bash", "-c", fixture + script], capture_output=True,
        check=True, text=True, timeout=10, env={**os.environ, "QUEUE_ERROR": error})
    frames = {f["source_id"]: f for f in monitor.parse_remote_vasp_monitor_frames(result.stdout)}
    assert "/unrelated" not in result.stdout
    if error.startswith("Invalid"):
        assert frames["queue"]["status"] == "observed"
        assert frames["queue"]["payload"].startswith("123|")
    else:
        assert frames["queue"]["failure_class"] == "monitor_queue_command_failed"
        assert error in frames["queue"]["payload"]


def test_monitor_script_skips_remaining_accounting_after_connection_refused():
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    script = monitor.build_remote_vasp_monitor_snapshot_script(
        ["123", "124"], [], 8, include_shared_sources=False,
    )
    shell_fixture = (
        'scontrol() { echo "JobId=$3 JobState=RUNNING"; }\n'
        "sacct() { echo 'sacct: error: slurmdbd: Connection refused' >&2; return 1; }\n"
        "export -f scontrol sacct\n"
    )
    result = subprocess.run(
        ["bash", "-c", shell_fixture + script], capture_output=True, check=True, text=True, timeout=10,
    )
    frames = {frame["source_id"]: frame for frame in monitor.parse_remote_vasp_monitor_frames(result.stdout)}
    assert frames["scontrol:124"]["status"] == "observed"
    assert "Connection refused" in frames["sacct:123"]["payload"]
    assert frames["sacct:124"]["payload"] == ""
    assert frames["sacct:124"]["failure_class"] == "scheduler_accounting_unavailable"


def test_queue_truncated_at_valid_row_reports_partial(monkeypatch):
    cluster = importlib.import_module("servers.remote_cluster")
    monkeypatch.setattr(cluster, "remote_text_or_fixture", lambda *a, **kw: (
        "1|cpu|vasp|user|PENDING|00:00|1|Priority|/test/run\n",
        {"status": "completed", "stdout_truncated": True},
    ))
    result = cluster.remote_slurm_queue({})
    assert result["status"] == "partial"
    assert result["completeness"] == "partial"
    assert result["jobs"][0]["job_id"] == "1"


def test_snapshot_malformed_queue_rows_cannot_claim_completed():
    cluster = importlib.import_module("servers.remote_cluster")
    result = cluster.remote_vasp_monitor_snapshot({"fixture_stdout": monitor_snapshot_frame(
        source="queue", payload="1|cpu|vasp|user|RUNNING|00:01|1|node|/test/run\ntruncated"
    )})
    assert result["status"] == "partial"
    assert result["queue"]["completeness"] == "partial"
    assert result["queue"]["jobs"][0]["job_id"] == "1"


def test_scheduler_sources_share_one_deadline(monkeypatch):
    from chem_compute_ops import remote_slurm_monitor as monitor

    now = [0.0]
    calls = []
    monkeypatch.setattr(monitor.time, "monotonic", lambda: now[0])

    def run(arguments, command, **kwargs):
        calls.append(arguments["timeout_seconds"])
        now[0] += 6
        return "", {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(monitor.remote_cluster, "remote_text_or_fixture", run)
    result = monitor.remote_slurm_monitor_snapshot({
        "target": "default", "job_ids": ["1", "2"], "timeout_seconds": 10,
    })
    assert calls == [10, 4]
    assert result["status"] == "partial"
    assert result["jobs"]["errors_by_job"]["2"]["failure_class"] == "monitor_deadline_exceeded"


def test_compact_queue_receipt_retains_truncation():
    from chem_compute_ops.remote_observation import compact_process_result

    receipt = compact_process_result({"status": "completed", "stdout_truncated": True})
    assert receipt["stdout_truncated"] is True


def test_truncated_scheduler_output_is_unknown(monkeypatch):
    from chem_compute_ops import remote_slurm_monitor as monitor

    monkeypatch.setattr(monitor.remote_cluster, "remote_text_or_fixture", lambda *a, **kw: (
        "JobId=1 JobState=COMPLETED", {"status": "completed", "exit_code": 0, "stdout_truncated": True},
    ))
    result = monitor.remote_slurm_monitor_snapshot({"target": "default", "job_ids": ["1"]})
    assert result["jobs"]["lookup_by_job"]["1"] is None
    assert result["jobs"]["errors_by_job"]["1"]["failure_class"] == "scheduler_output_truncated"
