"""Run the shared runbook against the source router and real scheduler row formats."""
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate


def test_slurm_workflow_skill(tmp_path):
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_REMOTE_PROJECT_ROOT": "/project",
        "CHEM_REMOTE_PROJECT_ROOTS": "", "CHEM_REMOTE_SSH_TARGET": "",
        "CHEM_REMOTE_YZW_SSH_TARGET": "",
    })
    names = ["remote_job_detail", "remote_task_path_audit", "remote_node_status", "remote_scheduler"]
    try:
        initialize_mcp(server)
        assert "remote-cluster" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        catalog = call_mcp_tool(server, "chem_compute_list_tools", {"server": "remote-cluster", "tools": names}, 3)
        schemas = {t["name"]: t["inputSchema"] for t in catalog["tools"]}
        ids = iter(range(4, 30))

        def invoke(name, fields=None, **overrides):
            args = skill_example("chem-real-compute-orchestration", name)
            if fields:
                args["fields"] = fields
            args["arguments"].update(overrides)
            validate(args["arguments"], schemas[name])
            reply = call_mcp_tool(server, "chem_compute_call_tool", args, next(ids))
            assert reply["handler_executed"], reply
            assert reply["call_status"] == "ok", reply.get("error")
            return reply["result"]

        rows = ("JobId=125 ArrayJobId=123 ArrayTaskId=1 JobState=FAILED ExitCode=7:0\n"
                "JobId=124 ArrayJobId=123 ArrayTaskId=0 JobState=COMPLETED ExitCode=0:0\n")
        detail = invoke(names[0], fixture_stdout=rows)
        assert detail["missing_job_ids"] == []
        assert [(j["JobId"], j["SchedulerJobId"], j["ExitCode"]) for j in detail["jobs"]] == [
            ("123_0", "124", "0:0"), ("123_1", "125", "7:0")]
        assert invoke(names[0], fixture_stdout=rows.splitlines()[0])["missing_job_ids"] == ["123_0"]
        for role in ["calculations", "analyses", "exports"]:
            (tmp_path / role).mkdir()
        run = tmp_path / "calculations/water_01"
        local = dict(backend="local", remote_root=str(tmp_path), workdir=str(run))
        assert invoke(names[1], **local)["status"] == "BLOCK"
        run.mkdir()
        audit = invoke(names[1], **local)
        assert audit["status"] == "PASS" and audit["expected_workdir"] is None
        assert audit["target"] is None and audit["execution"]["status"] == "local"
        unconfigured = invoke(names[1])
        assert unconfigured["blockers"] == ["remote_target_not_configured"]
        assert unconfigured["execution"]["status"] == "not_run"
        assert set(schemas[names[1]]["properties"]["backend"]["enum"]) == {"local", "remote"}
        assert invoke(names[1], fixture_stdout="")["execution"]["status"] == "fixture"
        assert invoke(names[1], **local, logical_task_id="different")["status"] == "BLOCK"
        run.rmdir()
        run.symlink_to(tmp_path / "exports", target_is_directory=True)
        assert invoke(names[1], **local)["status"] == "BLOCK"
        node_rows = ("n1|idle|8|0/8/0/8|debug|gpu:a:2|gpu:a:1(IDX:0)|none\n"
                     "n1|alloc|8|8/0/0/8|batch|gpu:a:2|gpu:a:2(IDX:0-1)|none\n"
                     "n2|idle|8|0/8/0/8|batch|(null)|(null)|none\n")
        nodes = invoke(names[2], fixture_stdout=node_rows)
        assert nodes["query"]["parsed_node_count"] == 3
        n1, n2 = nodes["nodes"]
        assert n1["partitions"] == ["debug", "batch"]
        assert n1["eligible_reason"] == "conflicting_node_rows"
        assert n1["gres_used"] is None and n2["eligible_for_full_node_submit"]
        assert invoke(names[2], fixture_stdout=node_rows, full_node_only=True)["nodes"] == [n2]
        compact = invoke(names[2], fields=["nodes.state"], fixture_stdout=node_rows)
        assert [node["node"] for node in compact["nodes"]] == ["n1", "n2"]
        assert compact["parse_status"] == "valid" and "groups" not in compact
        denied = invoke(names[3], target="fixture.invalid")
        assert "authorization_ticket_required" in denied["blockers"]

    finally:
        server.terminate()
        server.wait(timeout=10)


def test_unknown_layout_backend_does_not_fall_back_to_remote():
    from _mcp_router_helpers import load_mcp_module

    layout = load_mcp_module("mcp_remote_layout")
    result = layout.remote_task_path_audit(
        {"backend": "typo"}, process_executor=None, remote_executor=None
    )
    assert result["status"] == "BLOCK" and result["execution"]["status"] == "not_run"


def test_truncated_job_detail_cannot_confirm_completion(monkeypatch):
    from _mcp_router_helpers import load_mcp_module

    load_mcp_module("project_status_overview")
    from servers import remote_cluster

    monkeypatch.setattr(remote_cluster, "remote_text_or_fixture", lambda *a, **kw: (
        "JobId=11 JobState=COMPLETED ExitCode=0:0", {"status": "completed", "stdout_truncated": True}
    ))
    result = remote_cluster.remote_job_detail({"job_ids": ["11"], "target": "fixture.invalid"})
    assert result["missing_job_ids"] == ["11"] and not result["jobs"]
    assert result["failed_by_job"]["11"]["primary"]["failure_class"] == "scheduler_output_truncated"


def test_one_second_monitor_still_attempts_first_read(monkeypatch):
    from chem_compute_ops import remote_slurm_monitor as monitor

    clock = iter([0.0, 0.001, 1.1])
    monkeypatch.setattr(monitor.time, "monotonic", lambda: next(clock))
    seen = []

    def run(args, cmd, **kwargs):
        seen.append(args["timeout_seconds"])
        return "", {"status": "failed"}

    monkeypatch.setattr(monitor.remote_cluster, "remote_text_or_fixture", run)
    monitor.remote_slurm_monitor_snapshot({"target": "fixture.invalid", "job_ids": ["31"], "timeout_seconds": 1})
    assert seen == [0.999]


def test_cancel_checks_job_owner_and_real_path_before_dispatch(tmp_path):
    import os
    import subprocess

    import pytest
    from _mcp_router_helpers import load_mcp_module

    if os.name != "posix":
        pytest.skip("Linux scheduler shell")
    scheduler = load_mcp_module("mcp_scheduler")
    root = tmp_path.resolve()
    run = root / "one"
    run.mkdir()
    alias = root / "alias"
    alias.symlink_to(run)
    commands = []
    for name, body in [
        ("squeue", 'printf "%s\\n" "$OBSERVED"'),
        ("scancel", 'printf "%s\\n" "$*"'),
    ]:
        stub = root / name
        stub.write_text("#!/bin/bash\n" + body)
        stub.chmod(0o700)
    owner = subprocess.check_output(["id", "-un"], text=True).strip()
    for directory, line in [(run, f"42|other|{run}"), (alias, f"42|{owner}|{run}"),
                            (run, f"42|{owner}|{root}"), (run, f"43|{owner}|{run}"),
                            (run, f"42|{owner}|{run}")]:
        command = scheduler.guarded_scancel(["42"], str(directory))
        result = subprocess.run(["bash", "-c", command], text=True, capture_output=True,
                                env=dict(os.environ, OBSERVED=line, PATH=f"{root}:/usr/bin:/bin"))
        commands.append((result.returncode, result.stdout.strip()))
    assert commands[:4] == [(65, "")] * 4
    assert commands[-1] == (0, f"--user={owner} -- 42")
    assert scheduler.guarded_scancel(["--user=somebody"], str(run)) is None
