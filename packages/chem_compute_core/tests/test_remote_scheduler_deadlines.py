"""Exercise the same timeout across initial reads, reconnects and rechecks."""

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate


@pytest.mark.parametrize("first,expected", [(0.75, [1, 0.25]), (1.1, [1])])
def test_job_detail_only_spends_remaining_budget(monkeypatch, first, expected):
    cluster = load_mcp_module("servers.remote_cluster")
    clock, calls = [10.0], []

    def probe(**kwargs):
        calls.append(kwargs["timeout_seconds"])
        clock[0] += first
        output = "JobId=11 JobState=RUNNING" if kwargs["tool_id"] == "scontrol" else ""
        return {"status": "completed", "exit_code": 0, "stdout": output}

    monkeypatch.setattr(cluster, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cluster, "run_remote_process", probe)
    result = cluster.remote_job_detail(dict(target="default", timeout_seconds=1,
                                            job_ids=["11"], include_sacct=True))
    assert calls == expected
    assert result["found_job_ids"] == ["11"]
    if len(expected) == 1:
        assert result["status"] == "partial_ok"
        assert result["failed_by_job"]["11"]["fallback"]["status"] == "not_run"


def test_queue_preserves_seen_rows_and_stops_rechecks_after_one_budget(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    clock, calls = [20.0], []

    def probe(**kwargs):
        calls.append(kwargs["timeout_seconds"])
        clock[0] += 0.375
        if len(calls) == 2:
            return {"status": "failed", "exit_code": 255, "stderr": "Connection reset by peer port 22"}
        job = "1" if len(calls) == 1 else "10"
        output = f"{job}|batch|job|owner|RUNNING|0:01|1|node|/run/{job}|none\n"
        return {"status": "completed", "exit_code": 0, "stdout": output}

    monkeypatch.setattr(cluster, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", probe)
    result = cluster.remote_slurm_queue(dict(target="default", timeout_seconds=1,
                                             expected_jobs={str(n): f"/run/{n}" for n in range(1, 140)}))
    assert calls == [1, 0.625, 0.25]
    assert result["status"] == "partial"
    assert [row["job_id"] for row in result["jobs"]] == ["1", "10"]
    assert result["rechecks"][0]["retried_after_ssh_disconnect"]
    assert result["rechecks"][-1]["failure_class"] == "queue_deadline_exceeded"


@pytest.mark.parametrize("failure", ["timed_out", "stdout_truncated", "nonzero"])
def test_interrupted_recheck_cannot_restore_completeness(monkeypatch, failure):
    cluster = load_mcp_module("servers.remote_cluster")
    replies = iter([
        {"status": "completed", "exit_code": 0, "stdout": ""},
        {"status": "completed", "exit_code": 3 if failure == "nonzero" else 0,
         failure: True, "stdout": "1|batch|job|owner|RUNNING|0:01|1|node|/run/1|none\n"},
    ])
    monkeypatch.setattr(cluster, "run_remote_snapshot_process", lambda **kwargs: next(replies))
    result = cluster.remote_slurm_queue(dict(target="default", expected_jobs={"1": "/run/1"}))
    assert result["status"] == "partial" and result["completeness"] == "partial"


def test_job_detail_timeout_retains_only_the_independent_controller_receipt(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    replies = iter([
        {"status": "completed", "exit_code": 0, "stdout": "JobId=11 JobState=RUNNING"},
        {"status": "completed", "exit_code": 0, "timed_out": True,
         "stdout": "JobID|State|ExitCode\n11|COMPLETED|0:0\n"},
    ])
    monkeypatch.setattr(cluster, "run_remote_process", lambda **kwargs: next(replies))
    result = cluster.remote_job_detail(dict(target="default", job_ids=["11"], include_sacct=True))
    assert result["status"] == "partial_ok"
    assert result["jobs"][0]["JobState"] == "RUNNING" and "accounting" not in result["jobs"][0]
    assert result["failed_by_job"]["11"]["fallback"]["failure_class"] == "scheduler_command_timeout"


@pytest.mark.parametrize("fault", ["timeout", "missing"])
def test_late_missing_receipt_preserves_prior_observations(monkeypatch, fault):
    cluster = load_mcp_module("servers.remote_cluster")

    def read(**kwargs):
        if kwargs["tool_id"] == "scontrol":
            return {"status": "completed", "exit_code": 0, "stdout": "JobId=11 JobState=RUNNING"}
        if fault == "timeout":
            raise TimeoutError("no accounting response")
        return None

    monkeypatch.setattr(cluster, "run_remote_process", read)
    result = cluster.remote_job_detail(dict(target="default", job_ids=["11"], include_sacct=True))
    assert result["status"] == "partial_ok" and result["found_job_ids"] == ["11"]
    assert result["failed_by_job"]["11"]["fallback"]["status"] == "failed"


def test_accounting_without_requeue_information_cannot_certify_preemption():
    cluster = load_mcp_module("servers.remote_cluster")
    output = ("JobID|JobName|State|ExitCode|NodeList|WorkDir|Start|Submit\n"
              "42|x|PREEMPTED|0:0|n|/job|2026-12-01T01:02:04|2026-12-01T01:02:03\n")
    assert not cluster._terminal_allocations(output, {"42"})
    assert "42" in cluster._terminal_allocations(output.replace("PREEMPTED", "COMPLETED"), {"42"})


def test_process_timeout_failure_class_preserves_timeout_flag(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    monkeypatch.setattr(cluster, "run_remote_process", lambda **_: {
        "status": "failed", "failure_class": "timeout", "stdout": "", "exit_code": None,
    })
    result = cluster.remote_job_detail(dict(target="default", job_ids=["11"]))
    primary = result["failed_by_job"]["11"]["primary"]
    assert primary["failure_class"] == "timeout" and primary["timed_out"] is True


def test_unconfigured_job_detail_distinguishes_fixture_and_live_probe(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    monkeypatch.setattr(cluster, "REMOTE_DEFAULT_TARGET", "")
    monkeypatch.setattr(cluster, "run_remote_process", lambda **_: pytest.fail("unexpected transport"))
    monkeypatch.setattr(cluster, "normalize_remote_target", lambda _: (_ for _ in ()).throw(
        ValueError("remote_target_not_configured")
    ))
    fixture = cluster.remote_job_detail({"job_ids": ["12"], "fixture_stdout": "JobId=12 JobState=RUNNING"})
    assert fixture["target"] == "fixture" and fixture["found_job_ids"] == ["12"]
    live = cluster.remote_job_detail({"job_ids": ["12"]})
    assert live["status"] == "blocked" and live["blockers"] == ["remote_target_not_configured"]
    assert live["missing_job_ids"] == ["12"] and not live["jobs"]


def test_skill_partial_queue_feeds_exact_job_detail(tmp_path):
    skill = "chem-real-compute-orchestration"
    queue = skill_example(skill, "remote_slurm_queue", case="verify_directory")
    detail = skill_example(skill, "remote_job_detail")
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }) as server:
        initialize_mcp(server)
        assert queue["server"] in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        query = {"server": queue["server"], "tools": [queue["tool"], detail["tool"]]}
        catalog = call_mcp_tool(server, "chem_compute_list_tools", query, 3)
        schemas = {spec["name"]: spec["inputSchema"] for spec in catalog["tools"]}
        queue["arguments"]["fixture_stdout"] = "123_0|q|j|user|RUNNING|0:01|1|node|/project/run_a|none\n"
        validate(queue["arguments"], schemas[queue["tool"]])
        rows = call_mcp_tool(server, "chem_compute_call_tool", queue, 4)["result"]
        assert rows["completeness"] == "partial" and rows["missing_job_ids"] == ["123_1"]
        detail["arguments"].update(job_ids=rows["missing_job_ids"], fixture_stdout=(
            "JobId=125 ArrayJobId=123 ArrayTaskId=1 JobState=RUNNING WorkDir=/project/run_b"
        ))
        validate(detail["arguments"], schemas[detail["tool"]])
        followup = call_mcp_tool(server, "chem_compute_call_tool", detail, 5)["result"]
        item, = followup["jobs"]
        assert item["SchedulerJobId"] == "125"
        assert item["WorkDir"] == queue["arguments"]["expected_jobs"][item["JobId"]]
        assert not followup["can_promote_to_success"]
