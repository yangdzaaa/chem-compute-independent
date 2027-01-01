"""Offline queue proofs for admission, campaign binding and partial reads."""

import os
import shlex
import subprocess

import pytest
from _mcp_router_helpers import load_mcp_module
from chem_compute_core.slurm_queue import project_queue_guard
from chem_compute_ops.job_execution import active_queue_guard


def active(workdir, **opts):
    return dict(dict(job_id="42", name="other", workdir=workdir, state="RUNNING"), **opts)


def conflict(*jobs):
    selector = load_mcp_module("servers.vasp_submission_nodes")
    return selector.vasp_active_submit_conflict(
        {}, backend="remote", target="site", workdir="/test/x", logical_task_id="task",
        scheduler_snapshot=([], list(jobs), dict(queue=dict(status="completed", exit_code=0),
                                                queue_complete=True)),
    )


@pytest.mark.parametrize("path", ["/test/./x", "/test//x", "/test/x/.", "//test/x///"])
def test_alias_prevents_submission_and_binds_to_directory(path):
    assert conflict(active(path))["blockers"] == ["existing_active_job_same_workdir"]
    campaign = load_mcp_module("servers.vasp_campaign_paths")
    assert campaign.matching_scheduler_job(dict(workdir="/test/x"), [active(path)])


def test_uncertainty_blocks_but_does_not_attribute_jobs_to_a_directory():
    campaign = load_mcp_module("servers.vasp_campaign_paths")
    task = dict(name="other", workdir="/test/x", target="site", scheduler_job_id="42")
    for job in (active("/test/a/../x"), active("")):
        assert conflict(job)["status"] == "BLOCK"
        assert campaign.matching_scheduler_job(task, [job]) is None
    for job in (active("/test/x1"), active("/test/X"), active("/test/x", target="elsewhere"),
                active("/test/x", state="COMPLETED")):
        assert conflict(job)["status"] == "PASS"
    for jobs in ([active("/test/x", target="elsewhere")], [active("/test/x", job_id="43")],
                 [active("/test/x"), active("/other")]):
        assert campaign.matching_scheduler_job(task, jobs) is None


@pytest.mark.skipif(os.name != "posix", reason="Bash admission")
@pytest.mark.parametrize("capped", [True, False])
def test_lock_rechecks_physical_identity_once(tmp_path, capped):
    root = tmp_path.resolve()
    work = root / "dir with spaces"
    work.mkdir()
    (root / "link").symlink_to(work, target_is_directory=True)
    for alias, allowed in [("link", False), ("./dir with spaces//.", False),
                           ("dir with spaces2", True), ("dir with spaces|ambiguous", False)]:
        command = "\n".join([
            "set -euo pipefail", f"root={shlex.quote(str(root))}", f"path={shlex.quote(str(work))}",
            "flock() { :; }",
            'squeue() { echo called >&2; printf "%s\\n" "$ROW"; }',
            *(project_queue_guard(str(root), 2, 1) if capped else []),
            *active_queue_guard(str(work)), "echo admitted",
        ])
        row = f"other|{root}/{alias}|RUNNING"
        if capped:
            row = f"42|{root}/{alias}|1|other|foreign|RUNNING"
        result = subprocess.run(["bash", "-c", command], text=True, capture_output=True,
                                env=dict(os.environ, ROW=row), timeout=5)
        assert result.stderr.splitlines().count("called") == 1
        assert (result.returncode == 0) is allowed, (alias, result)
        assert ("admitted" in result.stdout) is allowed


def row(i, path, state="RUNNING", partition="p", stamp=""):
    return f"{i}|{partition}|test|owner|{state}|0:00|1|n1|{path}|(null){stamp}"


def test_directory_scope_and_partial_reconciliation():
    queue = load_mcp_module("servers.remote_cluster").remote_slurm_queue
    rows = [
        row(1, "/run/./one"), row(2, "/run/two/.", "PENDING"),
        row(3, "/runaway/three"), row(4, "/Run/four"), row(5, "/run/../run/five"),
        row(6, "/elsewhere"), row(6, "/run/six"), row(7, "/run/seven", "COMPLETED"),
        row(8, "/run/eight", "PREEMPTED"),
    ]
    result = queue(dict(
        fixture_stdout="\n".join(rows), workdir_prefix="/run",
        expected_jobs={"1": "/run//one", "2": "/run/two", "3": "/run/three", "6": "/run/six",
                       "7": "/run/seven", "8": "/run/eight"},
    ))
    assert result["status"] == "partial"
    assert [j["job_id"] for j in result["jobs"]] == ["1", "2", "6", "7", "8"]
    assert result["missing_job_ids"] == ["3"]
    assert result["ambiguous_job_ids"] == ["6"]
    assert result["workdir_mismatch_job_ids"] == []
    summary = result["expected_job_summary"]
    assert [summary[k] for k in ("running", "pending", "unobserved", "awaiting_review", "other")
            ] == [1, 1, 2, 1, 1]
    assert summary["open_wait_unknown"] == 1 and summary["open_wait_s"] is None
    assert not result["can_promote_to_success"]


@pytest.mark.skipif(os.name != "posix", reason="Bash reservation and receipt")
def test_dropped_submit_response_keeps_exact_lock_for_reconciliation(tmp_path):
    from chem_compute_ops.job_execution import SUBMIT_LOCK, submit_job_script

    root = tmp_path.resolve()
    work = root / "test job"
    work.mkdir()
    receipt = work / SUBMIT_LOCK / "job-id"
    calls = root / "delivered"

    def fake_transport(remote_command, **kw):
        # Capture the acknowledgement in the same locked workdir, then drop
        # the client response. A later call must stop before invoking sbatch.
        shell = shlex.split(remote_command)[-1]
        script = """
squeue() { :; }
sbatch() { cat >/dev/null; echo sent >> "$DELIVERED"; echo '42;site'; }
"""
        proc = subprocess.run(["bash", "-c", script + shell], text=True, capture_output=True,
                              env=dict(os.environ, DELIVERED=str(calls)), timeout=5)
        if proc.returncode == 0:
            assert receipt.read_text().strip() == "42;site"
            return dict(status="failed", exit_code=255, stderr="Connection reset by peer")
        return dict(status="failed", exit_code=proc.returncode, stderr=proc.stderr)

    def submit(path):
        return submit_job_script(
            target="site", workdir=path, remote_root=str(root), input_hashes={}, protected_outputs=[],
            script="#!/bin/bash\nset -euo pipefail\ntrue\n", executor=fake_transport, timeout_seconds=5,
            pre_submit_guard=active_queue_guard(path),
        )

    first = submit(str(work))
    assert first["submission_uncertain"] and first["next_action"] == "reconcile"
    assert not first["retry_permitted"]
    queue = load_mcp_module("servers.remote_cluster").remote_slurm_queue
    job, site = receipt.read_text().strip().split(";")
    for observed in ("", row(job, f"{work}2")):
        check = queue(dict(fixture_stdout=observed, target=site, expected_jobs={job: str(work)}))
        assert check["status"] == "partial"
        assert check["expected_job_summary"]["unobserved"] == 1
    current = queue(dict(fixture_stdout=row(job, f"{root}/./test job/."), target=site,
                         expected_jobs={job: str(work)}))
    assert current["expected_job_summary"]["running"] == 1
    # Replay a stale concurrent caller, not a retry recommendation.
    stale = submit(f"{root}//test job/.")
    assert stale["submission_uncertain"] and not stale["retry_permitted"]
    assert calls.read_text().splitlines() == ["sent"]


@pytest.mark.parametrize("workdir", ["/test/./x", "/test//x/.", "/test/link/../x", ""])
def test_shared_parser_prevents_gaussian_preflight_aliases(workdir):
    cluster = load_mcp_module("servers.remote_cluster")
    gaussian = load_mcp_module("mcp_gaussian_resources")
    snapshot = cluster.submission_scheduler_fixture(dict(fixture_squeue_stdout=row(1, workdir)))
    result = gaussian.gaussian_active_workdir_conflict(
        {}, backend="remote", target="test", resolved_workdir="/test/x", scheduler_snapshot=snapshot,
    )
    assert result["status"] == "BLOCK"
    if workdir and ".." not in workdir:
        assert result["conflicts"][0]["workdir_raw"] == workdir
    else:
        assert "queue_snapshot_unavailable" in result["blockers"]


@pytest.mark.parametrize(("requested", "seen", "site", "blocker"), [
    ("/test/x", "/test//x/.", "site", "active_job_for_workdir"),
    ("/test/./x", "/test/x", "site", "active_job_for_workdir"),
    ("/test/x", "/test/link/../x", "site", "scheduler_workdir_ambiguous"),
    ("/test/x", "", "site", "scheduler_workdir_ambiguous"),
    ("/test/x", "/test/x", "other", None),
    ("/test/x", "/test/x2", "site", None),
])
def test_gaussian_raw_snapshot_has_same_directory_semantics(requested, seen, site, blocker):
    gaussian = load_mcp_module("mcp_gaussian_resources")
    snapshot = ([], [active(seen, target=site)], {"queue": {"status": "completed", "exit_code": 0}})
    result = gaussian.gaussian_active_workdir_conflict(
        {}, backend="remote", target="site", resolved_workdir=requested, scheduler_snapshot=snapshot,
    )
    assert result["status"] == ("BLOCK" if blocker else "PASS")
    assert result["blockers"] == ([blocker] if blocker else [])


@pytest.mark.parametrize("fault", [
    {"timed_out": True}, {"stderr_truncated": True}, {"exit_code": False},
    {"failure_class": "transport_unavailable"}, {"blockers": ["partial_queue"]},
])
@pytest.mark.parametrize("nested", [False, True])
def test_queue_transport_failure_never_clears_the_workdir(fault, nested):
    receipt = {"status": "completed", "exit_code": 0, **fault}
    execution = {"queue": receipt, "queue_complete": True} if nested else receipt
    options = dict(backend="remote", target="site", scheduler_snapshot=([], [], execution))
    gaussian = load_mcp_module("mcp_gaussian_resources")
    vasp = load_mcp_module("servers.vasp_submission_nodes")
    for response in (
        gaussian.gaussian_active_workdir_conflict({}, resolved_workdir="/test/x", **options),
        vasp.vasp_active_submit_conflict({}, workdir="/test/x", logical_task_id="x", **options),
    ):
        assert response["status"] == "BLOCK" and "queue_snapshot_unavailable" in response["blockers"]


def test_expected_queue_replays_partial_snapshot_and_independent_jobs():
    queue = load_mcp_module("servers.remote_cluster").remote_slurm_queue
    expected = {str(i): f"/run/{i}" for i in range(1, 1080)}
    rows = [row(i, path, "RUNNING" if int(i) <= 100 else "PENDING") for i, path in expected.items()]
    args = dict(expected_jobs=dict(list(expected.items())[:520]), scheduler_match_count=520)
    result = queue(dict(args, fixture_stdout="\n".join(rows[:117])))
    summary = result["expected_job_summary"]
    assert summary["running"] == 100 and summary["pending"] == 17
    assert summary["unobserved"] == 403 and not summary["awaiting_review"]
    rows[0] = row(1, "/run/1", partition="new")
    result = queue(dict(expected_jobs=expected, fixture_stdout="\n".join(rows)))
    assert result["completeness"] == "complete" and len(result["jobs"]) == 1079
    assert result["expected_job_summary"]["pending"] == 979
    assert all(item["dependency_status"] == "none" for item in result["jobs"])
    assert result["jobs"][0]["partition"] == "new"


def test_incomplete_initial_receipt_cannot_clear_or_certify_queue(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    for fault in [dict(exit_code=1), dict(timed_out=True), dict(stderr_truncated=True)]:
        def probe(*a, fault=fault, **kw):
            return row(1, "/run/a"), dict(status="completed", **fault)

        monkeypatch.setattr(cluster, "remote_text_or_fixture", probe)
        result = cluster.remote_slurm_queue(dict(expected_jobs={"1": "/run/a"}))
        assert result["completeness"] != "complete"
        assert result["expected_job_summary"]["unobserved"] == 1
        assert result["jobs"][0]["job_id"] == "1"


def test_monitor_does_not_promote_finished_from_unrelated_jobs_or_reread_queue(tmp_path, monkeypatch):
    from _mcp_test_helpers import write_minimal_vasp_input_set

    monitor = load_mcp_module("servers.vasp_campaign_monitor")
    cluster = load_mcp_module("servers.remote_cluster")
    workdir = tmp_path / "sample"
    write_minimal_vasp_input_set(workdir)
    commands = []

    def probe(args, command, **kwargs):
        commands.append(command)
        return "\n".join([
            row(1, f"{tmp_path}/./sample"),
            row(2, f"{tmp_path}/other", state="COMPLETED"),
            row(3, f"{tmp_path}-outside/sample"),
        ]), {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(cluster, "remote_text_or_fixture", probe)
    monkeypatch.setattr(cluster, "remote_node_status", lambda _: dict(status="ok", nodes=[]))
    result = monitor.monitor_vasp_campaign_readonly(dict(
        backend="remote", target="default", project_root=str(tmp_path),
        task_dirs=["sample"], remote_fixture_mode="local_snapshot",
    ))
    assert len(commands) == 1
    assert [job["job_id"] for job in result["queue"]["jobs"]] == ["1", "2"]
    assert result["stage_dag"]["summary"]["finished"] == 0
    assert result["stage_dag"]["summary"]["running"] == 1
    assert result["queue"]["summary"]["awaiting_review"] == 1
    assert not result["can_promote_to_success"]


def test_wrapper_uses_directory_boundaries_and_rejects_ambiguous_stdio_paths():
    cluster = load_mcp_module("servers.remote_cluster")
    job = dict(JobId="42", WorkDir="/test/./x", Command="/test/x//submit/run.sh",
               StdOut="/test/x/logs/file", StdErr="/test/x/err")
    valid, = cluster.enrich_job_detail_paths([job])
    assert not valid.get("blockers")
    for err in ("/test/x/../sibling/file", "/test/x1/file", "/test/x/link/../file"):
        invalid, = cluster.enrich_job_detail_paths([dict(job, WorkDir="/test/x", StdErr=err)])
        assert "slurm_stdio_outside_command_workdir" in invalid["blockers"]


def test_alias_accounting_is_bound_only_to_matching_allocation(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    args = dict(target="default", job_ids=["42"], include_sacct=True)
    for path, accepted in (("/test/./x", True), ("/test/x1", False), ("/test/link/../x", False)):
        def probe(*a, tool_id, path=path, **kw):
            header = "JobID|State|WorkDir|AllocCPUS|ElapsedRaw|ExitCode"
            text = ("JobId=42 JobState=COMPLETED WorkDir=/test//x" if tool_id == "scontrol"
                    else f"{header}\n42|COMPLETED|{path}|64|1800|0:0")
            return text, {"status": "completed", "exit_code": 0}

        monkeypatch.setattr(cluster, "remote_text_or_fixture", probe)
        result = cluster.remote_job_detail(args)
        controller, = result["jobs"]
        if accepted:
            assert result["status"] == "ok"
            assert controller["accounting"]["AllocCPUS"] == "64"
            assert controller["accounting"]["WorkDir"] == controller["WorkDir"] == "/test/x"
            assert controller["accounting"]["WorkDirRaw"] == path
        else:
            assert result["status"] == "partial_ok" and not controller.get("accounting")
            assert result["failed_by_job"]["42"]["fallback"]["failure_class"] == "scheduler_allocation_identity_mismatch"
            assert not result["can_promote_to_success"]


def test_later_rechecks_do_not_charge_wait_beyond_original_observation(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    commands = []

    def query(args, command, **kwargs):
        commands.append(command)
        i = len(commands)
        return (f"__CHEM_QUEUE_UTC__2026-04-05T11:0{i}:00\n" +
                row(i, f"/run/{i}", state="PENDING", stamp="|submitted:2026-04-05T11:00:00"),
                dict(status="completed", exit_code=0))

    monkeypatch.setattr(cluster, "remote_text_or_fixture", query)
    rejected = cluster.remote_slurm_queue(dict(workdir_prefix="/run/../other"))
    assert rejected["status"] == "BLOCK" and not commands
    result = cluster.remote_slurm_queue(dict(expected_jobs={"1": "/run/1", "2": "/run/2"}))
    assert result["status"] == "ok" and len(commands) == 2
    assert all("--local --array" in cmd and "submitted:%V" in cmd and "TZ=UTC0" in cmd for cmd in commands)
    assert "--jobs=2 " in commands[1]
    assert result["expected_job_summary"]["open_wait_s"] == 60 + 120
    assert not result["can_promote_to_success"]


@pytest.mark.parametrize("clock", ["", "invalid", "2026-04-05T10:59:59"])
def test_wait_without_compatible_site_clock_is_not_an_elapsed_duration(clock):
    cluster = load_mcp_module("servers.remote_cluster")
    header = f"__CHEM_QUEUE_UTC__{clock}\n" if clock else ""
    data = row(1, "/run/1", state="PENDING", stamp="|submitted:2026-04-05T11:00:00")
    result = cluster.remote_slurm_queue(dict(expected_jobs={"1": "/run/1"}, fixture_stdout=header + data))
    summary = result["expected_job_summary"]
    assert summary["open_wait_s"] is None and summary["open_wait_unknown"] == 1


@pytest.mark.skipif(os.name != "posix", reason="Bash fixture transport")
def test_live_queue_command_and_clock_in_one_stdio_roundtrip(tmp_path):
    from _mcp_test_helpers import initialize_mcp, skill_example, start_mcp_server
    from test_slurm_partition_matching import domain_call

    transport = tmp_path / "fake-queue"
    transport.write_text("""#!/bin/bash
set -euo pipefail
date() {
    [[ "$1" == -u ]] || exit 42
    printf '%s\\n' '__CHEM_QUEUE_UTC__2026-12-27T17:54:24'
}
squeue() {
    [[ "$TZ" == UTC0 && "$SLURM_TIME_FORMAT" == standard ]] || exit 43
    [[ "$*" == *"--local --array"* && "$*" == *'|submitted:%V'* ]] || exit 44
    echo query >> "${0%/*}/calls"
    echo '123_0|p|test|owner|PENDING|0:00|1|Resources|/project/./run_a|none|submitted:2026-12-27T17:53:14'
    echo '123_1|q|test|owner|RUNNING|0:00|1|node|/project/run_b|none|submitted:2026-12-27T17:48:38'
}
export -f date squeue
exec /bin/bash -eu -c "${!#}" "$0"
""")
    transport.chmod(0o700)
    query = skill_example("chem-real-compute-orchestration", "remote_slurm_queue", case="verify_directory")
    query["arguments"]["target"] = "fixture.invalid"
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_COMMAND_SSH": str(transport), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }) as server:
        initialize_mcp(server)
        result = domain_call(server, query, 2)
    assert result["status"] == "ok", result
    assert result["expected_job_summary"]["open_wait_s"] == 70
    assert (tmp_path / "calls").read_text().splitlines() == ["query"]


@pytest.mark.skipif(os.name != "posix", reason="Bash fixture transport")
def test_stdio_retry_only_pending_jobs_without_a_usable_wait_clock(tmp_path):
    from _mcp_test_helpers import initialize_mcp, skill_example, start_mcp_server
    from test_slurm_partition_matching import domain_call

    transport = tmp_path / "fixture"
    transport.write_text("""#!/bin/bash
set -eu
date() {
    if test -s "${0%/*}/calls"; then t=17:58:00; else t=17:54:00; fi
    echo "__CHEM_QUEUE_UTC__2026-12-27T$t"
}
squeue() {
    echo "$*" >> "${0%/*}/calls"
    case "$*" in
    *--jobs=123_2*) echo "123_2|p|job|lab|PENDING|0|1|Resources|/project/run_c|none|submitted:2026-12-27T17:56:00";;
    *--jobs=123_1,123_3*)
        echo "123_1|p|job|lab|PENDING|0|1|Resources|/project/run_b|none|submitted:2026-12-27T17:56:00"
        echo "123_3|p|job|lab|PENDING|0|1|Resources|/project/other|none|submitted:2026-12-27T17:57:00";;
    *)  echo "123_0|p|job|lab|PENDING|0|1|Resources|/project/run_a|none|submitted:2026-12-27T17:50:00"
        echo "123_1|p|job|lab|PENDING|0|1|Resources|/project/run_b|none|submitted:2026-12-27T17:56:00"
        echo "123_3|p|job|lab|PENDING|0|1|Resources|/project/run_d|none";;
    esac
}
export -f date squeue
exec /bin/bash -eu -c "${!#}" "$0"
""")
    transport.chmod(0o700)
    query = skill_example("chem-real-compute-orchestration", "remote_slurm_queue", case="verify_directory")
    args = query["arguments"]
    expected = {f"123_{i}": f"/project/run_{letter}" for i, letter in enumerate("abcd")}
    args.update(target="fixture.invalid", expected_jobs=expected)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "CHEM_COMPUTE_COMMAND_SSH": str(transport), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }) as proc:
        initialize_mcp(proc)
        initial = domain_call(proc, query, 2)
        summary = initial["expected_job_summary"]
        assert summary["open_wait_s"] == 360 and summary["open_wait_unknown"] == 2
        missing = summary["open_wait_unknown_job_ids"]
        assert missing == ["123_1", "123_3"]
        rows = {j["job_id"]: j for j in initial["jobs"]}
        # Same SubmitTime, but the original poll predated it and the ID recheck did not.
        assert rows["123_1"]["submitted_utc"] == rows["123_2"]["submitted_utc"]
        assert rows["123_1"]["wait_observed_utc"] < rows["123_2"]["wait_observed_utc"]
        assert rows["123_2"]["open_wait_s"] == 120 and "open_wait_s" not in rows["123_1"]
        args.update(expected_jobs_only=True, expected_jobs={j: expected[j] for j in missing})
        retry = domain_call(proc, query, 4)
        assert retry["workdir_mismatch_job_ids"] == ["123_3"]
        assert retry["expected_job_summary"]["open_wait_s"] == 120
        assert retry["expected_job_summary"]["unobserved"] == 1
        assert "open_wait_s" not in retry["jobs"][1]
    original, recheck, targeted = (tmp_path / "calls").read_text().splitlines()
    assert "--jobs" not in original and "--jobs=123_2 " in recheck
    assert "--jobs=123_1,123_3 " in targeted and "--local --array" in targeted
