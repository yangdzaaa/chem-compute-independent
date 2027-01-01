"""Exercise queue and accounting shell composition without accessing Slurm or SSH."""
import os
import shlex
import subprocess
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local Bash stubs")


def test_monitor_bash_frames_preserve_byte_lengths_and_arbitrary_keys():
    load_mcp_module("project_status_overview")
    from servers.remote_monitor_snapshot import _framed_script, parse_remote_vasp_monitor_frames

    keys = ["42_1|a'b%\\", "/项目/构型", "x" * 120, "43"]
    commands = [
        f"emit_monitor_frame scontrol {shlex.quote(key)} failed echo '计算中 | ΔE'"
        for key in keys
    ]
    result = subprocess.run(
        ["bash", "-c", _framed_script(commands, 30, 30)], capture_output=True, check=True
    )
    frames = parse_remote_vasp_monitor_frames(result.stdout)
    assert [row["key"] for row in frames] == keys
    assert all(row["payload"] == "计算中 | ΔE" and row["status"] == "observed" for row in frames)


def test_accounting_split_keeps_steps_under_their_exact_allocation():
    load_mcp_module("project_status_overview")
    from servers.remote_monitor_snapshot import _status_frames

    jobs = [str(i) for i in range(1, 1080)] + ["11_1", "11_10"]
    lines = ["JobID|State", "11_100.batch|FAILED"]
    for job in reversed(jobs):
        lines.extend([f"{job}|COMPLETED", f"{job}.batch|COMPLETED"])
    frame = dict(source="sacct", status="observed", key=",".join(jobs), payload="\n".join(lines))
    rows = _status_frames([frame], jobs)
    assert [r["key"] for r in rows] == jobs
    for job, row in zip(jobs, rows, strict=True):
        assert row["payload"].splitlines() == [
            "JobID|State", f"{job}|COMPLETED", f"{job}.batch|COMPLETED"
        ]


@pytest.fixture
def local_commands(tmp_path, monkeypatch):
    from chem_compute_ops import remote_observation

    mod = load_mcp_module("project_status_overview")
    # Isolated imports can leave a stale attribute on the servers package.
    # Patch the same module the background provider imports by full name.
    remote_cluster = load_mcp_module("servers.remote_cluster")

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    stubs = tmp_path / "bin"
    stubs.mkdir()
    env = dict(os.environ, PATH=f"{stubs}:/usr/bin:/bin", LOG=str(tmp_path / "calls"))
    for name, command in {
        "squeue": 'printf "%s\\n" "$ROWS"',
        "sacct": 'if [[ -n "$DENIED" ]]; then echo "Permission denied" >&2; exit 1; fi\n'
                 'printf "%s\\n" "$HISTORY"',
        "scontrol": 'echo "JobId=$3 WorkDir=/calc/$3 JobState=RUNNING"',
    }.items():
        file = stubs / name
        file.write_text(f'#!/bin/bash\necho "{name} $*" >>"$LOG"\n{command}\n')
        file.chmod(0o700)
    transport = []

    def emulate(**kw):
        transport.append(kw["remote_command"])
        # A login shell may reset PATH and bypass the isolated scheduler stubs.
        command = kw["remote_command"]
        parts = shlex.split(command)
        if len(parts) == 3 and parts[:2] in (["bash", "-lc"], ["/bin/bash", "-lc"]):
            command = parts[2]
        result = subprocess.run(
            ["bash", "-c", command], env=env, check=True, capture_output=True,
            text=True, timeout=10,
        )
        return dict(status="completed", stdout=result.stdout, stderr=result.stderr, exit_code=0)

    monkeypatch.setattr(remote_cluster, "run_remote_snapshot_process", emulate)
    monkeypatch.setattr(remote_cluster, "run_remote_process", emulate)
    monkeypatch.setattr(remote_observation, "run_remote_process", emulate)
    monkeypatch.setattr(remote_observation, "run_remote_snapshot_process", emulate)
    return mod, remote_cluster, env, transport


def test_1079_scheduler_only_observation_uses_one_trip(local_commands, tmp_path, monkeypatch):
    mod, cluster, env, transport = local_commands
    env["ROWS"] = "\n".join(
        f"{n}|cpu|vasp|test|PENDING|0|1|Resources|/calc/{n}|afterok:21" for n in range(1, 1079)
    )
    env["HISTORY"] = (
        "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|AllocCPUS|AllocTRES|ElapsedRaw|NTasks|TotalCPU|MaxRSS\n"
        "1079|vasp|COMPLETED|0:0|n1|/calc/1079|2026-01-02T01:00:00|2026-01-01T00:00:00|32|cpu=32|31|32|00:01:00|200\n"
        "1079.batch|batch|COMPLETED|0:0|n1||2026-01-02T01:00:00|2026-01-01T00:00:00|32|cpu=32|31|32|00:01:00|200"
    )

    def delegate(*, tool, arguments, **kwargs):
        assert tool == "remote_slurm_queue"
        queue = cluster.remote_slurm_queue(arguments)
        assert queue["terminal_allocations"]["1079"]["steps"][0]["JobId"] == "1079.batch"
        return {"result": queue}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    result = mod.project_status_overview(dict(
        target="default", project_root=str(tmp_path), remote_root="/calc", include_progress=False,
        expected_jobs={str(i): str(i) for i in range(1, 1080)},
    ))
    assert result["counts"] == {"pending": 1078, "completed": 1}
    assert result["dependency_counts"]["present"] == 1078
    assert len(transport) == 1
    calls = Path(env["LOG"]).read_text().splitlines()
    assert len(calls) == 2 and "-j 1079 " in calls[1] and "-u " in calls[1]
    assert result["jobs"][0]["scientific_status"] == "not_evaluated"


@pytest.mark.parametrize("error", ["duplicate", "wrong_path", "bad_dates", "denied", "step"])
def test_unconfirmed_accounting_keeps_original_fallback(local_commands, monkeypatch, tmp_path, error):
    mod, cluster, env, _ = local_commands
    env["ROWS"] = "\n".join(
        f"{n}|cpu|vasp|test|PENDING|0|1|Resources|/calc/{n}|(null)" for n in range(1, 33)
    )
    row = "33|vasp|COMPLETED|0:0|n1|/calc/33|2026-01-02T01:00:00|2026-01-01T00:00:00"
    env["HISTORY"] = "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit\n" + {
        "duplicate": row + "\n" + row, "wrong_path": row.replace("/33", "/wrong"),
        "bad_dates": row.replace("2026-01-02", "2025-01-02"), "denied": row,
        "step": row.replace("33|vasp", "33.batch|vasp"),
    }[error]
    if error == "denied":
        env["DENIED"] = "1"
    probes = []

    def delegate(*, tool, arguments, **kwargs):
        if tool == "remote_slurm_queue":
            return {"result": cluster.remote_slurm_queue(arguments)}
        probes.append(arguments["job_ids"])
        return {"result": {"status": "failed"}}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    result = mod.project_status_overview(dict(
        target="default", project_root=str(tmp_path), remote_root="/calc", include_progress=False,
        expected_jobs={str(i): str(i) for i in range(1, 34)},
    ))
    assert probes == [["33"]]
    assert result["counts"] == {"pending": 32, "unknown": 1}


def test_batch_details_share_transport_and_exact_step_accounting(local_commands):
    _, cluster, env, transport = local_commands
    env["HISTORY"] = (
        "JobID|JobName|State|ExitCode|NodeList|WorkDir\n"
        "1|job|RUNNING|0:0|n1|/calc/1\n1.batch|batch|RUNNING|0:0|n1|\n"
        "10|job|COMPLETED|0:0|n2|/calc/10\n"
    )
    result = cluster.remote_job_detail(dict(target="default", job_ids=["1", "2", "3"], include_sacct=True))
    assert len(transport) == 1
    assert result["status"] == "ok"
    assert [j["JobId"] for j in result["jobs"]] == ["1", "2", "3"]
    assert result["jobs"][0]["accounting"]["steps"][0]["JobId"] == "1.batch"
    assert result["jobs"][1]["accounting"] is None
    assert Path(env["LOG"]).read_text().count("sacct ") == 1


@pytest.mark.parametrize("copies", [0, 1, 2])
def test_cancelled_job_reports_exact_batch_signal_separately(local_commands, copies):
    _, cluster, env, _ = local_commands
    from chem_compute_vasp.run_inspection import inspect_job

    env["ROWS"] = ""
    env["HISTORY"] = (
        "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit\n"
        "33|vasp|CANCELLED by 1000|0:0|n1|/calc/33|2026-01-02T01:00:00|2026-01-01T00:00:00\n"
        "33.extern|extern|COMPLETED|0:0|n1|||\n"
        "331.batch|batch|FAILED|1:0|n2|||\n"
        + "33.batch|batch|CANCELLED|0:15|n1|||\n" * copies
    )
    result = cluster.remote_vasp_monitor_snapshot(dict(
        target="default", remote_root="/calc", job_ids=["33"], status_only=True,
    ))
    job = result["jobs"]["lookup_by_job"]["33"]
    summary = dict(job_id="33", workdir="/calc/33", status="cancelled", identity="matched",
                   scheduler_state="CANCELLED")
    scheduler = inspect_job(summary, {}, job)["scheduler"]
    assert scheduler["exit_code"] == "0:0"
    assert scheduler.get("batch_exit_code") == ("0:15" if copies == 1 else None)


def test_background_slurm_monitor_batches_active_jobs(local_commands):
    _, _, _, transport = local_commands
    from project_monitor_observation import _snapshot_provider

    ids = [str(i) for i in range(1, 51)]
    snapshot = _snapshot_provider({"target": "default", "job_ids": ids, "monitor_kind": "slurm"})
    assert len(transport) == 1
    assert snapshot["status"] == "completed"
    assert list(snapshot["jobs"]["lookup_by_job"]) == ids
    assert all(row["JobState"] == "RUNNING" for row in snapshot["jobs"]["lookup_by_job"].values())
    assert all(s.get("required") is False for s in snapshot["sources"] if s["source_id"].startswith("sacct:"))
    assert not any("sacct -j" in command for command in transport)


def test_default_test_ssh_is_isolated():
    from chem_compute_core.runtime_support import local_command_path

    stub = Path(__file__).resolve().parent / "fixtures/ssh"
    assert Path(local_command_path("ssh")) == stub
    assert subprocess.run(["ssh"], capture_output=True).returncode == 255
    assert subprocess.run([str(stub)], capture_output=True).returncode == 255


def test_relative_submission_script_is_not_an_absolute_workdir():
    load_mcp_module("project_status_overview")
    from servers.remote_cluster import enrich_job_detail_paths

    job = {"Command": "./.chem-compute-gromacs.X.sbatch", "WorkDir": "/project/arg",
           "StdOut": "/project/arg/log", "StdErr": "/project/arg/log", "JobState": "COMPLETED"}
    assert enrich_job_detail_paths([job])[0].get("failure_class") is None
    for command in ["/project/arg/run.sh", "/project/arg/submit/run.sh"]:
        item = enrich_job_detail_paths([{**job, "Command": command, "StdOut": "/other/log"}])[0]
        assert item["blockers"] == ["slurm_stdio_outside_command_workdir"]


def test_background_mixed_terminal_accounting_and_live(local_commands):
    _, _, env, transport = local_commands
    from project_monitor_observation import _snapshot_provider

    stubs = Path(env["LOG"]).parent / "bin"
    (stubs / "scontrol").write_text(
        '#!/bin/bash\nif [[ $3 != 99 ]]; then echo "Invalid job id specified" >&2; exit 1; fi\n'
        'echo "JobId=99 JobState=RUNNING"\n'
    )
    env["HISTORY"] = ("JobID|JobIDRaw|JobName|State|ExitCode|NodeList|WorkDir\n"
                      "13_2|18|a|COMPLETED|0:0|n|/a\n13_1|15|b|FAILED|7:0|n|/b\n"
                      "13_1.batch|15.batch|b|FAILED|7:0|n|/b\n99|99|c|COMPLETED|0:0|n|/c\n")
    result = _snapshot_provider({"target": "default", "monitor_kind": "slurm",
                                 "job_ids": ["13_2", "15", "99", "13"]})
    assert len(transport) == 2 and "13_2,15,13" in transport[-1]
    rows = result["jobs"]["lookup_by_job"]
    assert rows["99"]["JobState"] == "RUNNING" and rows["13_2"]["JobState"] == "COMPLETED"
    assert rows["15"]["ExitCode"] == "7:0" and rows["13"] is None
    assert result["jobs"]["errors_by_job"]["13"]["failure_class"] == "scheduler_array_parent_unsupported"


def test_partial_job_detail_batch_preserves_only_complete_frames(local_commands, monkeypatch):
    _, cluster, _, _ = local_commands
    from test_project_mcp_remote import monitor_snapshot_frame

    frame = monitor_snapshot_frame(
        source="scontrol", key="1", payload="JobId=1 JobState=RUNNING WorkDir=/calc/1"
    )
    elapsed = 0

    def interrupted(**kw):
        nonlocal elapsed
        elapsed += kw["timeout_seconds"]
        return {"status": "failed", "failure_class": "timeout", "stdout": frame + frame[:20]}

    monkeypatch.setattr(cluster, "monotonic", lambda: elapsed)
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", interrupted)
    result = cluster.remote_job_detail(dict(target="default", job_ids=["1", "2", "3"]))
    assert result["status"] == "partial_ok"
    assert result["found_job_ids"] == ["1"] and result["missing_job_ids"] == ["2", "3"]
    assert result["failed_by_job"]["2"]["primary"]["failure_class"] == "timeout"


def test_duplicate_or_unrelated_sacct_rows_cannot_replace_missing_details(local_commands):
    _, cluster, env, transport = local_commands
    (Path(env["PATH"].split(":")[0]) / "scontrol").write_text(
        '#!/bin/bash\necho "JobId=11 WorkDir=/calc/11 JobState=RUNNING"\n'
    )
    env["HISTORY"] = (
        "JobID|JobName|State|ExitCode|NodeList|WorkDir\n"
        "11|job|COMPLETED|0:0|n1|/calc/11\n"
        "1|job|COMPLETED|0:0|n1|/calc/1\n"
        "1|job|FAILED|1:0|n2|/calc/other\n"
        "2.batch|batch|COMPLETED|0:0|n2|/calc/2\n"
    )
    result = cluster.remote_job_detail(dict(target="default", job_ids=["1", "2"], include_sacct=True))
    assert len(transport) == 1
    assert result["jobs"] == [] and result["missing_job_ids"] == ["1", "2"]
    assert result["failed_by_job"]["1"]["fallback"]["failure_class"] == "scheduler_job_duplicate"


@pytest.mark.parametrize("fault", [
    {"status": "failed", "exit_code": 255, "failure_class": "disconnect"},
    {"timed_out": True}, {"stdout_truncated": True}, {"stderr_truncated": True},
    {"blockers": ["denied"]}, {"exit_code": 1},
])
def test_interrupted_batch_must_not_finish_monitor_or_project(local_commands, monkeypatch, tmp_path, fault):
    from project_monitor_observation import _snapshot_provider
    from project_monitor_store import _load_events
    from project_monitor_worker import monitor_tick
    from quantum_job_status import scheduler_observation
    from test_project_background import monitor_state
    from test_project_mcp_remote import monitor_snapshot_frame

    _, cluster, env, _ = local_commands
    ids = ["42_1", "42_2"]
    payload = "".join(monitor_snapshot_frame(
        source="scontrol", key=job, payload=f"JobId={job} WorkDir=/calc/{job} JobState=COMPLETED ExitCode=0:0",
    ) for job in ids)
    receipt = {"status": "completed", "exit_code": 0, "stdout": payload}
    current = {**receipt, **fault}
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", lambda **_: current)
    env["HISTORY"] = "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit\n" + "".join(
        f"{job}|fixture|COMPLETED|0:0|n1|/calc/{job}|2026-01-01T01:00:00|2026-01-01T00:00:00\n" for job in ids
    )
    args = dict(target="default", job_ids=ids)
    state = monitor_state()
    state["settings"].update(monitor_kind="slurm", workdirs=[], job_ids=ids)
    directory = tmp_path / "background-monitors" / state["monitor_id"]
    directory.mkdir(parents=True)
    for complete in (False, True):
        if complete:
            current = receipt
        result = cluster.remote_job_detail(args)
        assert result["found_job_ids"] == ids
        observation = scheduler_observation({"call_status": "ok", "result": result}, ids)
        assert all(job["terminal_confirmed"] is complete for job in observation["jobs"])
        monitor_tick(directory, state, _snapshot_provider)
        terminal = [e["details"]["job_id"] for e in _load_events(directory) if e["event_type"] == "terminal"]
        assert sorted(terminal) == (ids if complete else [])
        assert bool(state["terminal_jobs"]) is complete


def test_skill_reconnect_after_full_frames_with_failed_ssh_exit(tmp_path):
    import sys

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_project_mcp_remote import monitor_snapshot_frame

    request = skill_example("chem-real-compute-orchestration", "remote_job_detail")
    ids = ["42_1", "42_2"]
    request["arguments"].update(target="fixture.invalid", job_ids=ids, include_sacct=False)
    payload = "".join(monitor_snapshot_frame(
        source="scontrol", key=job, payload=f"JobId={job} WorkDir=/calc/{job} JobState=COMPLETED ExitCode=0:0",
    ) for job in ids)
    client = tmp_path / "ssh"
    code = tmp_path / "code"
    client.write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
        "assert 'scontrol show job' in sys.argv[-1]\n"
        f"sys.stdout.write({payload!r})\nsys.exit(int(Path({str(code)!r}).read_text()))\n"
    )
    client.chmod(0o700)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_COMMAND_SSH": str(client), "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
    }) as server:
        initialize_mcp(server)
        for index, rc in enumerate((255, 0), 2):
            code.write_text(str(rc))
            result = call_mcp_tool(server, "chem_compute_call_tool", request, index)["result"]
            assert result["found_job_ids"] == ids
            assert result["reconciliation_required_job_ids"] == (ids if rc else [])
            assert result["status"] == ("partial_ok" if rc else "ok")
            assert sorted(result["failed_by_job"]) == (ids if rc else [])
            assert not result["can_promote_to_success"]


def test_project_allocation_overview_is_bound_across_pages(local_commands, tmp_path, monkeypatch):
    from _mcp_router_helpers import load_chem_mcp_server

    mod, cluster, env, transport = local_commands
    env["ROWS"] = "\n".join([
        "1|cpu|vasp|lab|RUNNING|00:10|3|n[01-03]|/calc/1|(null)",
        "2|cpu|vasp|1234|RUNNING|00:20|1|n01|/calc/2|(null)",
        *(f"{j}|cpu|vasp|lab|PENDING|0|1|(Resources)|/calc/{j}|(null)" for j in range(3, 33)),
    ])
    env["HISTORY"] = (
        "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|End|User\n"
        "33|a|COMPLETED|0:0|n03|/calc/33|2025-01-01T00:10:00|2025-01-01T00:00:00|2025-01-01T00:40:00|lab\n"
        "33.batch|a|COMPLETED|0:0|n5||2025-01-01T00:10:00|2025-01-01T00:00:00|2025-01-05T00:40:00|lab\n"
        "34|a|CANCELLED by 875|0:15|n6|/calc/34|2025-01-01T00:11:00|2025-01-01T00:00:00|2025-01-01T09:05:00+08:00|lab\n"
        "35|a|COMPLETED|0:0|n7|/calc/35|2025-01-01T00:12:00|2025-01-01T00:00:00|2025-01-02T00:00:00|lab\n"
        "35|a|COMPLETED|0:0|n8|/calc/35|2025-01-03T00:12:00|2025-01-03T00:00:00|2025-01-04T00:00:00|lab"
    )

    def delegate(*, tool, arguments, **kwargs):
        if tool == "remote_slurm_queue":
            return {"result": cluster.remote_slurm_queue(arguments)}
        assert tool == "remote_vasp_monitor_snapshot" and arguments["job_ids"] == ["35"]
        raise TimeoutError

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")
    args = dict(project_root=str(tmp_path), target="default", remote_root="/calc", include_progress=False,
                limit=2, expected_jobs={str(i): f"/calc/{i}" for i in range(1, 36)})

    def discover(query):
        result = server.invoke_mcp_tool("compute", "chem_compute_list_tools", tools,
                                        dict(query=query, detail="index"))
        return result["payload"]["tools"]

    card, = discover("有一项被取消了\uff0c能看出来谁取消的吗\uff1f")
    assert card["name"] == "chem_compute_project_status" and card["call_with"] == "direct"
    assert all(field in card["description"] for field in (
        "cancellation.requester_uid", "node_filter", "exit_utc", "page_token",
    ))
    for question in ("谁撤销了这个任务\uff1f", "Slurm 记录里能看到谁撤单吗\uff1f", "能查出取消作业的账号吗\uff1f"):
        assert discover(question) == [card]
    assert discover("排队原因") == [card]
    assert discover("等待原因") == [card]
    assert discover("作业还在排队的原因是什么\uff1f")[0] == card
    assert discover("只补没收回来的文件")[0]["name"] == "chem_compute_project_tasks"
    for question in ("我关掉终端了\uff0c那批作业还占着几台机器\uff1f", "哪些作业还占着资源\uff1f"):
        matches = discover(question)
        assert matches[0] == card
        assert all(row["name"] == "chem_compute_project_tasks" for row in matches[1:])
    for question in ("我今天的学习任务还剩几个没做完\uff1f", "快递单号 431 和 438 怎么还没到\uff1f"):
        assert not discover(question)
    for question in ("刚才是谁取消了会议\uff1f", "航班被取消了怎么办\uff1f", "能帮我取消订单吗\uff1f"):
        assert not discover(question)
    assert not transport

    def invoke(**extra):
        result = server.invoke_mcp_tool("compute", card["name"], tools, {**args, **extra})
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    first = invoke()
    summary = first["allocation_summary"]
    assert first["counts"] == {"running": 2, "pending": 30, "completed": 1, "cancelled": 1, "unknown": 1}
    assert first["pending_reasons"] == {"(Resources)": 30}
    assert summary["active_count"] == 2 and summary["unresolved_count"] == 1
    active = {row["job_id"]: row for row in summary["active_sample"]}
    assert active["1"]["scheduler_login"] == "lab" and active["1"]["allocated_nodes"] == "n[01-03]"
    assert summary["observed_distinct_nodes"] == 3  # n01 shared by both allocations
    assert summary["observed_node_coverage"] == "partial"  # job 35 unresolved
    assert first["freshness"] == "current_poll" and active["1"]["observed_at"] == first["observed_at"]
    assert "scheduler_login" not in active["2"]
    latest = summary["latest_observed_exit"]
    assert latest["job_id"] == "34" and latest["status"] == "cancelled"
    assert latest["exit_utc"] == "2025-01-01T01:05:00.000000+00:00"
    assert latest["scheduler_login"] == "lab" and latest["allocated_nodes"] == "n6"
    assert latest["cancellation"] == dict(requester_uid="875", source="sacct",
                                          reported_state="CANCELLED by 875", reason_confirmed=False)
    assert not summary["release_prediction_available"]
    second = invoke(offset=first["next_offset"], page_token=first["page_token"])
    assert second["freshness"] == "cached_observation"
    assert second["observed_at"] == first["observed_at"]
    assert second["allocation_summary"] == summary and second["reads"] == 0
    def node(name):
        return invoke(page_token=first["page_token"], node_filter=name)

    shared = node("n03")
    assert shared["reads"] == 0 and shared["freshness"] == "cached_observation"
    assert shared["observed_at"] == first["observed_at"]
    assert shared["counts"] == first["counts"]
    assert {r["job_id"] for r in shared["jobs"]} == {"1", "33"}
    detail = shared["node_observation"]
    assert detail["active_count"] == detail["exited_count"] == detail["unresolved_count"] == 1
    assert detail["coverage"] == "partial"
    assert detail["latest_observed_exit"]["exit_utc"] == "2025-01-01T00:40:00.000000+00:00"
    exited = node("n6")
    assert exited["node_observation"]["active_count"] == 0
    assert exited["node_observation"]["latest_observed_exit"] == latest
    assert exited["allocation_summary"]["active_count"] == 2
    assert [row["job_id"] for row in exited["jobs"]] == ["34"]
    assert exited["jobs"][0]["cancellation"] == latest["cancellation"]
    assert not any("cancellation" in row for row in shared["jobs"])
    assert not node("n3")["jobs"] and not node("n8")["jobs"]
    assert len(transport) == 1 and "JobIDRaw,End" in transport[0]
    assert not exited["node_observation"]["cluster_availability_verified"]
    assert "next_observation" not in exited  # original unfiltered cursor must not lose the node
    env["HISTORY"] = env["HISTORY"].replace("33|a|COMPLETED|0:0", "33|a|CANCELLED|0:15")
    filtered = invoke(node_filter="n03", limit=1)
    assert filtered["counts"]["cancelled"] == 2
    bare = filtered["node_observation"]["latest_observed_exit"]
    assert bare["job_id"] == "33" and bare["scheduler_login"] == "lab"
    assert bare["cancellation"]["requester_uid"] is None
    assert node("n03")["node_observation"]["latest_observed_exit"]["status"] == "completed"
    page = server.invoke_mcp_tool("compute", "chem_compute_project_status", tools, {
        "project_root": str(tmp_path), "page_cursor": filtered["next_page_cursor"],
    })["payload"]
    assert page["reads"] == 0 and page["node_observation"] == filtered["node_observation"]
    assert {r["job_id"] for r in filtered["jobs"] + page["jobs"]} == {"1", "33"}


def test_observed_node_union_scopes_shared_hosts_and_bounds_expansion():
    mod = load_mcp_module("project_status_overview")

    def running(site, nodes):
        return dict(site=site, identity="matched", status="running", allocated_nodes=nodes)

    rows = [running("east", "n[01-03,07],n01"), running("west", "n01")]
    summary = mod.allocation_summary(rows, "multiple")
    assert summary["observed_distinct_nodes"] == 5
    assert summary["observed_node_coverage"] == "complete"
    for nodes in (None, "n[1-999999999]", "rack[1-2]n[0-4]", "n[8-3]"):
        unknown = mod.allocation_summary([running("east", nodes)], "east")
        assert unknown["observed_distinct_nodes"] is None
        assert unknown["observed_node_coverage"] == "partial"


def test_controller_limit_is_not_a_terminal_exit(local_commands, tmp_path, monkeypatch):
    mod, cluster, env, _ = local_commands
    env["ROWS"] = "7|cpu|vasp|lab|RUNNING|00:01|1|n07|/calc/7|(null)"
    env["HISTORY"] = "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|End|User"
    stub = Path(env["LOG"]).parent / "bin" / "scontrol"
    stub.write_text(
        '#!/bin/bash\necho "JobId=7 WorkDir=/calc/7 JobState=RUNNING UserId=lab(128) NodeList=n07 '
        'StartTime=2025-01-01T00:00:00 EndTime=2025-01-01T02:00:00 TimeLimit=02:00:00"\n'
    )
    zone = "UTC"

    def delegate(*, tool, arguments, **kwargs):
        assert tool == "remote_vasp_monitor_snapshot"
        result = cluster.remote_vasp_monitor_snapshot(arguments)
        result["scheduler_timezone"] = zone
        return {"result": result}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    args = dict(target="default", project_root=str(tmp_path), remote_root="/calc",
                include_progress=False, expected_jobs={"7": "/calc/7"})
    result = mod.project_status_overview(args)
    assert result["counts"] == {"running": 1}, result.get("issues")
    row, = result["jobs"]
    assert row["scheduler_login"] == "lab" and row["allocated_nodes"] == "n07"
    assert row["scheduler_limit_utc"] == "2025-01-01T02:00:00.000000+00:00"
    assert "exit_utc" not in row and not result["allocation_summary"]["latest_observed_exit"]
    zone = "site_local"
    local = mod.project_status_overview(args)
    assert local["counts"] == {"running": 1}
    assert "scheduler_limit_utc" not in local["jobs"][0]


def test_reopened_task_checks_submission_before_reporting_exit(local_commands, tmp_path, monkeypatch):
    from _mcp_router_helpers import load_chem_mcp_server
    from chem_compute_ops.project_task_store import save_task_event

    mod, cluster, env, _ = local_commands
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")
    (tmp_path / "project").mkdir()
    root = str(tmp_path / "project")
    key = dict(project_root=root, engine="vasp", backend="remote", task_id="sample", target="default",
               remote_root="/calc", remote_workdir="/calc/7")
    stamp = "2025-01-01T00:00:00"
    save_task_event(key, action="submit", result={
        "status": "submitted", "job_id": "7",
        "scheduler_identity": {"job_id": "7", "submit_time": stamp, "submit_time_clock": "UTC"},
    })

    def invoke(action, **args):
        result = server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + action, tools, dict(project_root=root, **args)
        )
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    def delegate(*, tool, arguments, **kwargs):
        assert tool == "remote_vasp_monitor_snapshot"
        return {"result": cluster.remote_vasp_monitor_snapshot(arguments)}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    task, = invoke("tasks", job_ids=["7"])["tasks"]
    args = dict(task_ids=[task["task_id"]], include_progress=False)
    env["ROWS"] = ""
    env["HISTORY"] = "JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit|End|User"
    stub = Path(env["LOG"]).parent / "bin" / "scontrol"
    stub.write_text(
        '#!/bin/bash\necho "JobId=7 WorkDir=/calc/7 JobState=COMPLETED UserId=lab(128) NodeList=n07 '
        'SubmitTime=$SUBMIT StartTime=2025-01-03T00:00:00 EndTime=2025-01-03T02:00:00 ExitCode=0:0"\n'
    )
    env["SUBMIT"] = stamp
    first = invoke("status", **args)
    assert first.get("counts") == {"completed": 1}, first
    env["SUBMIT"] = "2025-01-02T00:00:00"
    second = invoke("status", **args)
    assert second["counts"] == {"unknown": 1}, second["jobs"]
    assert second["jobs"][0]["identity"] == "mismatch"
    assert not second["allocation_summary"]["latest_observed_exit"]
    assert "chem_compute_project_reconcile" in second["jobs"][0]["next_step"]
    env["SUBMIT"] = "Unknown"
    missing = invoke("status", status_scope="project", include_progress=False)
    assert missing["counts"] == {"unknown": 1}
    assert "submission_time_unconfirmed" in missing["jobs"][0]["warnings"]
    assert invoke("tasks", job_ids=["7"])["tasks"] == [task]
