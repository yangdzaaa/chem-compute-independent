"""Malformed snapshot payloads must leave earlier observations usable."""

import json
import os
import shlex
import subprocess
import sys

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_project_mcp_remote import monitor_snapshot_fixture
from test_project_mcp_remote import monitor_snapshot_frame as frame
from test_remote_slurm_monitor import SACCT_HEADER, job_result, sacct_row, source

_QUEUE = frame(source="queue", payload="1|cpu|vasp|user|RUNNING|00:01|1|node|/test/run-0")
_COMPLETE = _QUEUE + frame(source="nodes") + frame(source="partitions")


def _image(data):
    path = b"/test/run/01/OUTCAR".hex()
    return frame(source="image_file", key=f"band3|{path}|{path}|0|0|1||{data.encode().hex()}",
                 payload="__CHEM_MONITOR_FILE_END__")


@pytest.mark.parametrize("data", [
    "null", "true", "[1,true,0.02]", '[1,-1.0,"0.2"]', "[1,-1.0,false]", "[1,-1.0,-0.02]",
    "[1,1e500,null]", "[1," + "9" * 330 + ",null]", '{"x":1}', "[1,[]]", "[1,2,3,4]",
])
def test_malformed_image_measurements_keep_prior_queue(data):
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    with pytest.raises(monitor.MonitorFrameDecodeError) as caught:
        monitor.parse_remote_vasp_monitor_frames(_QUEUE + _image(data))
    assert len(caught.value.frames) == 1 and caught.value.frames[0]["source"] == "queue"
    result = monitor.remote_vasp_monitor_snapshot({"fixture_stdout": _COMPLETE + _image(data)})
    assert result["status"] == "partial"
    assert result["queue"]["jobs"][0]["job_id"] == "1"
    assert "monitor_frame_protocol_error" in json.dumps(result)


@pytest.mark.parametrize("force", [0.0, 0.002, None])
def test_monitor_keeps_numeric_zero_distinct_from_unknown(force):
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    response = _image(json.dumps([2, -10.72, force])).replace("\n", "\r\n")
    observed, = monitor.parse_remote_vasp_monitor_frames(response)
    assert observed["neb_force"] == (2, -10.72, force)


@pytest.mark.parametrize("fault", [
    {"timed_out": True}, {"stderr_truncated": True}, {"exit_code": 1}, {"exit_code": False},
    {"exit_code": None}, {"failure_class": "lost"}, {"blockers": ["denied"]},
])
def test_valid_snapshot_with_contradictory_receipt_is_partial(monkeypatch, fault):
    cluster = load_mcp_module("servers.remote_cluster")
    receipt = {"status": "completed", "exit_code": 0, "stdout": _COMPLETE, **fault}
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", lambda **kwargs: receipt.copy())
    result = cluster.remote_vasp_monitor_snapshot({"target": "default", "remote_root": "/test"})
    assert result["status"] == "partial"
    assert result["transport_receipt"]["status"] == "partial"
    assert result["queue"]["jobs"][0]["job_id"] == "1"
    assert result["queue"]["completeness"] == "partial"


@pytest.mark.parametrize("loss", [None, ConnectionError("disconnected"), TimeoutError("deadline")])
def test_later_batch_lost_does_not_discard_prior_snapshot(monkeypatch, loss):
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    cluster = load_mcp_module("servers.remote_cluster")
    workdirs = ["/test/run-0", "/test/run-1"]
    monkeypatch.setattr(monitor, "_monitor_request_batches", lambda *a, **kw: [([], [p]) for p in workdirs])
    calls = []

    def read(**request):
        calls.append(request)
        if len(calls) == 1:
            return {"status": "completed", "exit_code": 0, "stdout": _COMPLETE}
        if loss is not None:
            raise loss
        return None

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", read)
    result = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": "/test", "workdirs": workdirs,
    })
    assert result["status"] == "partial" and len(calls) == 2
    assert result["queue"]["jobs"][0]["job_id"] == "1"
    assert result["queue"]["completeness"] == "complete"
    expected = "timeout" if isinstance(loss, TimeoutError) else "failed"
    assert result["tasks"][-1]["status"] == expected


def test_snapshot_skill_recovers_from_bad_image_frame_on_next_read():
    request = skill_example(
        "chem-vasp-real-compute-runbook", "remote_vasp_monitor_snapshot", case="terminal-evidence")
    args = request["arguments"]
    workdir, = args["workdirs"]
    batch = monitor_snapshot_fixture(workdir=workdir)
    args.update(target="fixture.invalid", job_ids=["41544"], fixture_stdout=batch + _image("null"))
    with start_mcp_server("compute") as server:
        initialize_mcp(server)
        spec = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": request["server"], "tool": request["tool"], "detail": "full",
        }, 1)
        assert "fixture_stdout" in spec["tools"][0]["inputSchema"]["properties"]
        partial = call_mcp_tool(server, "chem_compute_call_tool", request, 2)["result"]
        assert partial["status"] == "partial" and "monitor_frame_protocol_error" in json.dumps(partial)
        assert partial["progress"][0]["workdir"] == workdir
        args["fixture_stdout"] = batch
        recovered = call_mcp_tool(server, "chem_compute_call_tool", request, 3)["result"]
        assert "monitor_frame_protocol_error" not in json.dumps(recovered)
        assert recovered["progress"][0]["workdir"] == workdir
        assert recovered["status"] == "completed"
        assert not recovered["can_promote_to_success"]


@pytest.mark.parametrize("fault", [{"stderr_truncated": True}, {"failure_class": "lost"}, {"exit_code": None}])
def test_incomplete_scheduler_read_is_not_an_authoritative_empty_queue_or_job(monkeypatch, fault):
    cluster = load_mcp_module("servers.remote_cluster")

    def read(**request):
        output = {"squeue": "", "scontrol": "JobId=11 JobState=COMPLETED ExitCode=0:0",
                  "sinfo": "node|idle|24|0/24/0/24|q|none\n__CHEM_NODE_CPU__\n"
                           "NodeName=node CPUAlloc=0 CPUTot=24 CPUEfctv=20\n"}
        return {"status": "completed", "exit_code": 0, "stdout": output[request["tool_id"]], **fault}

    monkeypatch.setattr(cluster, "run_remote_process", read)
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", read)
    args = {"target": "default"}
    queue = cluster.remote_slurm_queue(args)
    assert queue["completeness"] != "complete" and queue["status"] != "no_jobs"
    details = cluster.remote_job_detail({**args, "job_ids": ["11"]})
    assert not details["found_job_ids"] and details["missing_job_ids"] == ["11"]
    nodes = cluster.remote_node_status(args)
    assert nodes["status"] != "ok" and nodes["nodes"][0]["schedulable_idle_cpus"] is None


@pytest.mark.parametrize("owner,raw", [("other", "11"), ("me", "22"), ("me", "11")])
def test_accounting_command_preserves_owner_and_allocation_identity(monkeypatch, owner, raw):
    cluster = load_mcp_module("servers.remote_cluster")
    commands = []

    def read(**request):
        commands.append(request["remote_command"])
        payload = ("JobId=11 UserId=me(10) JobState=RUNNING WorkDir=/test/run" if len(commands) == 1 else
                   f"JobID|JobName|State|ExitCode|NodeList|WorkDir|User|JobIDRaw\n"
                   f"11|job|COMPLETED|0:0|n|/test/run|{owner}|{raw}\n")
        return {"status": "completed", "exit_code": 0, "stdout": payload}

    monkeypatch.setattr(cluster, "run_remote_process", read)
    result = cluster.remote_job_detail({"target": "default", "job_ids": ["11"], "include_sacct": True})
    assert "User" in commands[1] and "JobIDRaw" in commands[1]
    assert result["jobs"][0]["JobState"] == "RUNNING"
    if owner == "me" and raw == "11":
        assert result["jobs"][0]["accounting"]["JobIdRaw"] == raw
    else:
        assert result["status"] == "partial_ok" and not result["jobs"][0].get("accounting")
        assert result["failed_by_job"]["11"]["fallback"]["failure_class"] == "scheduler_allocation_identity_mismatch"


@pytest.mark.parametrize("suffix", [
    " 7", "7|ignored", "7\n7|x|COMPLETED|0:0|n|/test|2026-12-01T01:02:03|2026-12-01T01:02:02|7", "8",
])
def test_queue_accounting_does_not_certify_ambiguous_allocation(suffix):
    cluster = load_mcp_module("servers.remote_cluster")
    payload = ("JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|JobIDRaw\n"
               "7|x|COMPLETED|0:0|n|/test|2026-12-01T01:02:03|2026-12-01T01:02:02|")
    assert cluster._terminal_allocations(payload + "7", {"7"})["7"]["WorkDir"] == "/test"
    assert not cluster._terminal_allocations(payload + suffix, {"7"})


@pytest.mark.skipif(os.name != "posix", reason="local Bash scheduler fixtures")
def test_accounting_shortcut_requires_exact_non_requeueable_identity(tmp_path, monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    calls = tmp_path / "calls"
    shell = r"""
squeue() { return 0; }
scontrol() {
    echo "$3" >> "$CALLS"
    echo "JobId=$3 JobState=RUNNING UserId=me(1) WorkDir=$ROOT/$3"
}
sacct() {
    echo 'JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|User|JobIDRaw'
    for id in 7 8 9; do
        raw=$id; state=COMPLETED
        if [[ $id == 7 ]]; then raw=12; fi
        if [[ $id == 8 ]]; then state=PREEMPTED; fi
        echo "$id|vasp|$state|0:0|n|$ROOT/$id|2026-12-01T01:02:03|2026-12-01T01:02:02|me|$raw"
    done
}
export -f squeue scontrol sacct
"""

    def read(**request):
        script = shlex.split(request["remote_command"])[2]
        proc = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", shell + script], cwd=tmp_path,
            env={**os.environ, "ROOT": str(tmp_path), "CALLS": str(calls)},
            capture_output=True, timeout=10, check=True,
        )
        return {"status": "completed", "exit_code": 0, "_stdout_bytes": proc.stdout}

    monkeypatch.setattr(cluster, "run_remote_snapshot_process", read)
    response = cluster.remote_vasp_monitor_snapshot({
        "target": "default", "remote_root": str(tmp_path),
        "job_ids": ["7", "8", "9"], "status_only": True,
    })
    assert sorted(calls.read_text().splitlines()) == ["7", "8"]
    jobs = response["jobs"]["lookup_by_job"]
    assert jobs["7"]["JobState"] == jobs["8"]["JobState"] == "RUNNING"
    assert jobs["9"]["JobState"] == "COMPLETED"
    assert jobs["9"]["User"] == "me" and jobs["9"]["JobIdRaw"] == "9"
    assert not response["jobs"]["accounting_by_job"]["7"]


def test_evicted_controller_cannot_bind_conflicting_raw_id(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    accounting = "JobID|JobName|State|ExitCode|NodeList|WorkDir|User|JobIDRaw\n7|x|COMPLETED|0:0|n|/test|me|8\n"
    transcript = _COMPLETE + frame(source="scontrol", key="7", status="missing") + frame(
        source="sacct", key="7", payload=accounting)
    response = cluster.remote_vasp_monitor_snapshot({"job_ids": ["7"], "fixture_stdout": transcript})
    assert not response["jobs"]["lookup_by_job"]["7"]
    assert response["jobs"]["errors_by_job"]["7"]["failure_class"] == "scheduler_allocation_identity_mismatch"

    def read(**request):
        if request["tool_id"] == "scontrol":
            return {"status": "failed", "exit_code": 1, "stderr": "Invalid job id specified"}
        return {"status": "completed", "exit_code": 0, "stdout": accounting}

    monkeypatch.setattr(cluster, "run_remote_process", read)
    details = cluster.remote_job_detail({"target": "default", "job_ids": ["7"], "include_sacct": True})
    assert not details["jobs"] and details["missing_job_ids"] == ["7"]


@pytest.mark.skipif(os.name != "posix", reason="local Bash progress fixture")
def test_progress_mixed_batch_keeps_one_isolated_result_per_directory(tmp_path):
    cluster = load_mcp_module("servers.remote_cluster")
    root = tmp_path.resolve() / "root"
    outside = tmp_path.resolve() / "outside"
    outside.mkdir()
    root.mkdir()
    alias = root / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    missing = root / "missing"
    ambiguous = root / "multiple"
    for label in ["one\npart", "two"]:
        (ambiguous / label).mkdir(parents=True)
        (ambiguous / label / "OUTCAR").write_text("unrelated")
    direct = root / "run space"
    direct.mkdir()
    (direct / "OUTCAR").write_text("expected\n")
    dirs = [str(p) for p in (missing, alias, ambiguous, direct)]
    script = cluster.build_remote_vasp_progress_script(dirs, 10, remote_root=str(root))
    if sys.platform == "darwin":
        script = 'stat() { command stat -f "%z %m" "$4"; }\n' + script
    proc = subprocess.run(["bash", "--noprofile", "--norc", "-c", script],
                          capture_output=True, timeout=10, cwd=root, text=True, check=True)
    assert not proc.stderr
    rows = cluster.parse_remote_vasp_progress(proc.stdout)
    assert [row["workdir"] for row in rows] == dirs
    assert rows[0]["status"] == "missing"
    assert rows[1]["error"]["failure_class"] == "remote_path_root_escape"
    assert rows[2]["error"]["failure_class"] == "progress_scope_ambiguous"
    assert set(rows[2]["candidate_workdirs"]) == {str(ambiguous / name) for name in ("one\npart", "two")}
    assert rows[3]["outcar_tail"] == "expected"
    assert "unrelated" not in proc.stdout
    assert script.count("readlink -f -- \"$requested\"") == 1


@pytest.mark.parametrize("broken", [
    "__CHEM_TAIL__|OUTCAR\nunclosed",
    "__CHEM_FILE__|missing size",
    "__CHEM_FILE__|/other/OUTCAR|12",
    "__CHEM_TASK__|/run/b",
    "__CHEM_FILE_META__|OUTCAR|observed|2||",
    "__CHEM_FILE_META__|OUTCAR|observed|" + "8" * 20 + "|2f72756e2f622f4f5554434152|",
])
def test_untrusted_progress_record_does_not_mask_earlier_workdir(broken):
    cluster = load_mcp_module("servers.remote_cluster")
    response = cluster.remote_vasp_progress({
        "backend": "remote", "workdirs": ["/run/a", "/run/b"],
        "fixture_stdout": "__CHEM_TASK__|/run/a\n__CHEM_TAIL__|OUTCAR\nverified\n__CHEM_ENDTAIL__\n"
                          "__CHEM_TASK__|/run/b\n" + broken,
    })
    assert response["status"] != "ok"
    first, second = response["tasks"]
    assert first["status"] == "ok" and first["outcar_tail"] == "verified"
    assert second["status"] == "failed" and not second["outcar_tail"]
    assert second["error"]["failure_class"] in {"remote_progress_invalid_row", "remote_progress_duplicate_row"}


def test_incomplete_progress_tail_is_not_a_successful_directory_snapshot():
    cluster = load_mcp_module("servers.remote_cluster")
    batch = _COMPLETE
    for path in ["/run/a", "/run/b"]:
        output = "__CHEM_TASK__|" + path + "\n__CHEM_TAIL__|OUTCAR\nprogress\n"
        if path == "/run/a":
            output += "__CHEM_ENDTAIL__\n"
        batch += frame(source="progress", key=path, payload=output)
        batch += frame(source="images", key=path, status="missing")
    response = cluster.remote_vasp_monitor_snapshot({"workdirs": ["/run/a", "/run/b"], "fixture_stdout": batch})
    assert response["status"] == "partial"
    good, incomplete = response["tasks"]
    assert good["status"] == "succeeded"
    assert incomplete["status"] == "failed"
    assert incomplete["errors"][0]["failure_class"] == "remote_progress_invalid_row"


@pytest.mark.parametrize("job_id,raw_id", [("7", "8"), ("8", "7")])
def test_background_eviction_does_not_rebind_mismatched_numeric_allocation(monkeypatch, job_id, raw_id):
    row = sacct_row(job_id, "COMPLETED", raw_job_id=raw_id)
    result = job_result(monkeypatch, "7", controller=source("", status="failed", exit_code=1),
                        accounting=source(SACCT_HEADER + "\n" + row))
    assert result["jobs"]["lookup_by_job"]["7"] is None
    assert result["jobs"]["accounting_by_job"]["7"] is None
    assert result["jobs"]["errors_by_job"]["7"]["failure_class"] == "scheduler_allocation_identity_mismatch"


@pytest.mark.parametrize("state,observed", [
    ("RUNNING", "RUNNING"), ("COMPLETED", "COMPLETED"), ("UNKNOWNFLAG", "UNKNOWN"),
])
def test_legacy_accounting_fallback_preserves_state_without_inventing_resources(state, observed):
    monitor = load_mcp_module("servers.remote_slurm_monitor")
    calls = []

    def execute(**request):
        calls.append(request["remote_command"])
        if "scontrol" in calls[-1]:
            return dict(status="failed", exit_code=1, stderr="Invalid job id specified")
        if "ReqCPUS" in calls[-1]:
            return dict(status="failed", exit_code=1, stderr="Invalid field requested: ReqTRES")
        return dict(status="completed", exit_code=0, stdout=SACCT_HEADER + "\n" + sacct_row("7", state))

    result = monitor.remote_slurm_monitor_snapshot({"target": "fixture", "job_ids": ["7"], "_executor": execute})
    assert len(calls) == 3 and "ReqCPUS" not in calls[-1] and "JobIDRaw" in calls[-1]
    record = result["jobs"]["lookup_by_job"]["7"]
    assert record["JobState"] == observed and "AllocCPUS" not in record
    assert result["sources"][-1]["resource_fields_available"] is False
    if observed == "UNKNOWN":
        assert result["jobs"]["errors_by_job"]["7"]["failure_class"] == "scheduler_state_unknown"


@pytest.mark.parametrize("overrides", [{"job_ids": []}, {"job_ids": ["7", "7"]},
                                       {"job_ids": ["7.batch"]}, {"timeout_seconds": False}])
def test_invalid_monitor_scope_never_calls_the_scheduler(overrides):
    monitor = load_mcp_module("servers.remote_slurm_monitor")
    result = monitor.remote_slurm_monitor_snapshot({
        "target": "fixture", "job_ids": ["7"], "_executor": lambda **kw: pytest.fail("unsafe scope"), **overrides,
    })
    assert result["status"] == "blocked" and not result["sources"] and not result["jobs"]["lookup_by_job"]


@pytest.mark.parametrize("malformed", [
    b"\xff\n", b"short-header\n", b"BAD|v1|queue||observed||||0\n\n",
    b"__CHEM_MONITOR_FRAME__|v1|other||observed||||0\n\n",
    b"__CHEM_MONITOR_FRAME__|v1|queue||observed||||x\n\n",
    b"__CHEM_MONITOR_FRAME__|v1|queue||observed||||9999999999\n\n",
    b"__CHEM_MONITOR_FRAME__|v1|queue|ff|observed||||0\n\n",
    b"__CHEM_MONITOR_FRAME__|v1|queue||failed||||0\n\n",
    b"__CHEM_MONITOR_FRAME__|v1|queue||observed||||1\na!",
])
def test_batch_boundary_failure_preserves_only_closed_observations(malformed):
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    with pytest.raises(monitor.MonitorFrameDecodeError) as caught:
        monitor.parse_remote_vasp_monitor_frames(_QUEUE.encode() + malformed + _COMPLETE.encode())
    assert list(caught.value.frames) == monitor.parse_remote_vasp_monitor_frames(_QUEUE)


@pytest.mark.parametrize("key,payload", [
    ("v1|2f61|2f61|bad|0", ""), ("v1|2f61|2f61|-1|0", ""), ("v1|||0|0", ""),
    ("v1|2f61||0|0", ""), ("v1|2f61|2f61|1|0", "x"),
    ("v1|2f61|2f61|2|0", "x__CHEM_MONITOR_FILE_END__"),
    ("band2|2f61|2f61|0|0|-1|", "__CHEM_MONITOR_FILE_END__"),
])
def test_parser_file_frame_needs_a_consistent_name_size_and_boundary(key, payload):
    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    with pytest.raises(monitor.MonitorFrameDecodeError) as caught:
        monitor.parse_remote_vasp_monitor_frames(_QUEUE + frame(source="parser_file", key=key, payload=payload))
    assert list(caught.value.frames) == monitor.parse_remote_vasp_monitor_frames(_QUEUE)
