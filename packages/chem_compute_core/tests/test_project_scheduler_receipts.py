import csv
import hashlib
import json
import os
import re
import resource
import shlex
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from threading import Barrier
from urllib.parse import urlsplit

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example
from jsonschema import validate
from test_project_task_continuation import seed
from test_project_usability import tool

pytest_plugins = ["test_project_execution_flow"]


@pytest.fixture
def task_postgres(monkeypatch):
    from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
    from psycopg import connect, sql

    dsn = os.getenv("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN")
    if not dsn:
        pytest.skip("requires the dedicated chem-compute-test database")
    destination = urlsplit(dsn)
    assert (destination.hostname, destination.port, destination.path) == (
        "localhost", 54329, "/chem_compute_test",
    )
    schema = "test_ops_receipts_" + uuid.uuid4().hex[:12]
    PostgresqlDurableStateStore(dsn=dsn, schema=schema)
    monkeypatch.setenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", dsn)
    monkeypatch.setenv("CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA", schema)
    try:
        yield {"CHEM_COMPUTE_TASK_AUTHORITY_DSN": dsn, "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA": schema}
    finally:
        with connect(dsn) as connection:
            connection.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))


def test_postgres_known_task_preview_restores_restart_identity_without_writes(project, task_postgres):
    from _mcp_test_helpers import start_mcp_server
    from project_host import project_task_call
    from project_tasks import latest_task, save_task_event

    _, args, evidence = project
    digest = {"CHGCAR": {"sha256": "a" * 64, "bytes": 1024}}
    save_task_event({**args, "restart_identity": digest}, action="prepare",
                    result={"status": "prepared", "input_identity": digest})
    record = latest_task(args)
    preview = project_task_call(lambda values: {
        "status": "planned", "restart_identity": values.get("restart_identity"),
        "remote_workdir": values.get("remote_workdir"),
    }, action_name="submit")
    key = {"project_root": args["project_root"], "task_id": args["task_id"]}
    for request in (key, args):
        result = preview({**request, "execute": False})
        assert result.get("restart_identity") == digest, result
        assert result["remote_workdir"] == args["remote_workdir"]
    tool = "chem_compute_project_submit"
    with start_mcp_server("compute", env_overrides={
        **task_postgres,
        "CHEM_COMPUTE_PROJECT_ROOT": key["project_root"], "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
    }) as process:
        initialize_mcp(process)
        example = skill_example("chem-real-compute-orchestration", tool, case="recorded_restart_preview")
        rejected = call_mcp_tool(process, tool, {**example, **key, "target": "wrong-cluster"}, 2)
        assert "task_context_conflict:target" in rejected["blockers"], rejected
    assert latest_task(args)["event_id"] == record["event_id"]


def test_postgres_submit_preview_reuses_job_without_local_event_directory(project, task_postgres, monkeypatch):
    from project_host import project_task_call
    from project_tasks import latest_task, task_directory

    _, args, evidence = project
    args = seed(args)
    prior = latest_task(args)
    other = evidence.parent / "second-device"
    other.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(other))
    directory = task_directory(args)[0]
    assert not directory.exists()
    preview = project_task_call(lambda _: pytest.fail("second device replanned an existing job"),
                                action_name="submit")
    result = preview({**args, "execute": False})
    assert result["submission_reused"] and result["job_id"] == "123"
    assert result["can_submit"] is False and result["next_action"] == "monitor"
    assert not directory.exists()
    assert latest_task(args)["event_id"] == prior["event_id"]


@pytest.mark.parametrize("count", [
    1000,
    pytest.param(10000, marks=pytest.mark.skipif(
        os.getenv("CHEM_COMPUTE_TEST_OPS_SCALE") != "1", reason="explicit 10,000-task PostgreSQL replay",
    )),
])
def test_postgres_interrupted_batch_adoption_has_equivalent_order_and_receipts(
    project, task_postgres, monkeypatch, count,
):
    import project_vasp
    from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
    from chem_compute_ops.project_task_store import TASK_AUTHORITY_SCOPE, save_task_event

    _, args, _ = project
    inputs = ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
    tasks = [
        {"task_id": f"batch-{i}", "job_id": str(7000 + i),
         "remote_workdir": args["remote_root"] + f"/metal-{i}/01_NO3",
         "input_hashes": {name: hashlib.sha256(f"{name}:{i}".encode()).hexdigest() for name in inputs}}
        for i in range(count)
    ]
    calls = []
    interrupted = True
    per_job = {task["job_id"]: task for task in tasks}

    def scheduler(**request):
        assert request["side_effect_level"] == "P3_remote_probe"
        job = re.search(r"--jobs=(\d+)", request["remote_command"])[1]
        row = per_job[job]
        calls.append(job)
        if interrupted and job == "7207":
            return {"status": "unknown"}
        path = row["remote_workdir"]
        return {"status": "completed", "stdout": (
            f"OWNER=fixture\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n"
            f"{job}|fixture|{path}|PENDING|2026-12-16T10:00:00\n"
            + "".join(f"INPUT|{name}|{digest}\n" for name, digest in row["input_hashes"].items())
        )}

    call = {**args, "tasks": tasks, "execute": True, "submission_mode": "adopt", "failure_policy": "stop"}
    handler = tool("batch", scheduler)

    def replay(handler, *, offset=0):
        outcomes, bytes_returned = [], 0
        while offset is not None:
            result = handler({**call, "offset": offset})
            outcomes.extend(result["tasks"])
            bytes_returned += len(json.dumps(result, ensure_ascii=False).encode())
            offset = result["progress"]["next_offset"]
            if result["status"] == "blocked":
                break
        return outcomes, bytes_returned, offset

    first, _, next_offset = replay(handler)
    assert next_offset == 207 and len(first) == 208
    assert [row["status"] for row in first] == ["adopted"] * 207 + ["blocked"]
    interrupted = False
    handler = tool("batch", scheduler)
    remaining, _, offset = replay(handler, offset=next_offset)
    assert offset is None and len(remaining) == count - next_offset
    assert all(row["status"] == "adopted" for row in remaining)
    assert calls == [row["job_id"] for row in tasks[:208]] + [row["job_id"] for row in tasks[207:]]

    reads = []
    task_reads = []
    writes = []
    fetch = PostgresqlDurableStateStore._fetchall
    commit = PostgresqlDurableStateStore.compare_and_set

    def count_read(store, statement, *a, **kw):
        if "durable_state_records" in statement:
            reads.append(statement)
            if a and a[0][0] == TASK_AUTHORITY_SCOPE:
                task_reads.append(statement)
        return fetch(store, statement, *a, **kw)

    def count_write(store, request, **kw):
        writes.append(request.key.scope)
        return commit(store, request, **kw)

    monkeypatch.setattr(PostgresqlDurableStateStore, "_fetchall", count_read)
    monkeypatch.setattr(PostgresqlDurableStateStore, "compare_and_set", count_write)

    def no_prefetch(_):
        raise ValueError("run the per-task authority path")

    started = time.perf_counter()
    with monkeypatch.context() as patch:
        patch.setattr(project_vasp, "selected_latest_tasks", no_prefetch)
        baseline = replay(handler)
    baseline_stats = (time.perf_counter() - started, len(reads), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    reads.clear()
    started = time.perf_counter()
    optimized = replay(handler)
    optimized_stats = (time.perf_counter() - started, len(reads), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert optimized == baseline
    outcomes, bytes_returned, offset = optimized
    assert [row["task_id"] for row in outcomes] == [row["task_id"] for row in tasks]
    assert all(row["status"] == "already_adopted" for row in outcomes)
    assert baseline_stats[1] == count and optimized_stats[1] == count // 100
    assert not writes and len(calls) == count + 1
    print("task replay wall seconds, SQL reads and process peak bytes", baseline_stats, optimized_stats)
    print("task replay response bytes", bytes_returned)
    assert offset is None

    changed = {**tasks[0], "input_hashes": {**tasks[0]["input_hashes"], "INCAR": "f" * 64}}
    clean = {"task_id": "clean", "remote_workdir": args["remote_root"] + "/metal-0/00_clean"}
    changed_reply = handler({**call, "tasks": [changed]})
    assert changed_reply["tasks"][0]["adoption"]["input_identity_mismatches"] == ["INCAR"]
    assert handler({**call, "tasks": [tasks[0], clean]})["status"] == "blocked"
    assert not writes and len(calls) == count + 1
    update, created = tasks[-1], {
        **tasks[1], "task_id": "late-arrival", "job_id": "61000",
        "remote_workdir": args["remote_root"] + "/late-metal/01_NO3",
    }
    per_job[created["job_id"]] = created
    before_mixed = len(reads)
    before_mixed_task_reads = len(task_reads)
    save_task_event({**args, **update}, action="status", result={
        "status": "running", "input_identity": {
            name: {"sha256": digest} for name, digest in update["input_hashes"].items()
            if name != "POTCAR"
        },
    })
    mixed = handler({
        **call, "tasks": [changed, update, tasks[2], created], "failure_policy": "isolate",
    })
    assert [row["status"] for row in mixed["tasks"]] == [
        "blocked", "adopted", "already_adopted", "adopted",
    ]
    assert calls[-2:] == [update["job_id"], created["job_id"]]
    assert len(task_reads) - before_mixed_task_reads == 4 and writes.count(TASK_AUTHORITY_SCOPE) == 3
    print("mixed replay total authority reads and CAS calls", len(reads) - before_mixed, len(writes))


def test_postgres_write_checks_same_revision_used_to_reduce_task(
    project, task_postgres, monkeypatch,
):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = project
    args = seed(args)
    original = tasks._persist_task_authority
    prior = tasks.latest_task(args)

    def concurrent_commit(arguments, record, **options):
        changed = {**prior, "recorded_at_ns": record["recorded_at_ns"] - 1, "status": "cancelled"}
        original(args, changed, retain_history=False)
        return original(arguments, record, **options)

    with monkeypatch.context() as patch:
        patch.setattr(tasks, "_persist_task_authority", concurrent_commit)
        with pytest.raises(ValueError, match="task_authority_revision_conflict"):
            tasks.save_task_event(args, action="status", result={"status": "running"})
    assert tasks.latest_task(args)["status"] == "cancelled"


@pytest.mark.parametrize("disconnect", [False, True], ids=["lost-reply", "lost-write"])
def test_postgres_concurrent_submit_recovers_after_lost_reply_or_write(project, task_postgres, tmp_path, disconnect):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = project
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "CHEM_COMPUTE_OPS_TEST_REQUEST": json.dumps({**args, "execute": True}),
           "PYTHONPATH": os.pathsep.join([
               str(repo / "tools/mcp"), *(str(src) for src in sorted((repo / "packages").glob("*/src"))),
           ])}
    command = [sys.executable, "-c", """
import json, os, sys
from unittest.mock import patch
from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
from chem_compute_ops import project_task_store as tasks

save = tasks.save_task_event
first_process = sys.argv[1] == "first"

connect = PostgresqlDurableStateStore._connect
compare = PostgresqlDurableStateStore.compare_and_set

def close_before_write(store):
    context = connect(store)

    class ClosedConnection:
        def __enter__(self):
            connection = context.__enter__()
            connection.close()
            return connection

        def __exit__(self, *args):
            return context.__exit__(*args)

    return ClosedConnection()

def compare_and_set(store, request, **kwargs):
    if request.payload.get("record", {}).get("action") == "submit":
        with patch.object(PostgresqlDurableStateStore, "_connect", close_before_write):
            return compare(store, request, **kwargs)
    return compare(store, request, **kwargs)

lost_reply = sys.argv[2] == "lost-reply"

def inject_lost_result(*args, **kwargs):
    result = save(*args, **kwargs)
    if first_process and lost_reply and kwargs["action"] == "submit":
        os._exit(73)
    return result

tasks.save_task_event = inject_lost_result
if first_process and not lost_reply:
    PostgresqlDurableStateStore.compare_and_set = compare_and_set

@tasks.project_task_call
def synthetic_submit(request):
    if not first_process:
        raise AssertionError("unexpected scheduler dispatch")
    print("dispatch", flush=True)
    assert sys.stdin.read(1) == "g"
    return {"status": "submitted", "job_id": "123", "scheduler_accepted": True}

print(json.dumps(synthetic_submit(json.loads(os.environ["CHEM_COMPUTE_OPS_TEST_REQUEST"]))))
"""]
    fault = "lost-write" if disconnect else "lost-reply"
    first = subprocess.Popen(
        [*command, "first", fault], cwd=tmp_path, env=env, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    def attempt():
        return subprocess.run(
            [*command, "retry", fault], cwd=tmp_path, env=env, text=True,
            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=20,
        ).stdout

    try:
        assert first.stdout is not None
        ready, _, _ = __import__("select").select([first.stdout], [], [], 15)
        assert ready and first.stdout.readline().strip() == "dispatch"
        started = time.perf_counter()
        pending = json.loads(attempt())
        wait = time.perf_counter() - started
        assert pending["next_action"] == "reconcile" and pending["retry_permitted"] is False
        response, error = first.communicate("g", timeout=15)
        assert first.returncode == (0 if disconnect else 73), error
    finally:
        if first.poll() is None:
            first.kill()
            first.wait(timeout=10)
    if disconnect:
        accepted = json.loads(response)
        assert accepted["scheduler_accepted"] and accepted["job_id"] == "123"
        assert accepted["persistence_status"] == "failed" and accepted["next_action"] == "reconcile"
        assert accepted["recording_error"] == "durable state write integrity failure"
        still_pending = json.loads(attempt())
        assert still_pending["submission_uncertain"] and not still_pending["retry_permitted"]
        path = args["remote_workdir"]
        recovered = tool("reconcile", lambda **_: {"status": "completed", "stdout": (
            f"WORKDIR={path}\nACCOUNT_USER=fixture\nACCOUNT|123|COMPLETED|0:0|fixture|{path}\n"
        )})({**args, "execute": True})
        assert recovered["persistence_status"] == "saved" and recovered["scheduler_terminal_confirmed"]
    reused = json.loads(attempt())
    assert reused["submission_reused"] and reused["job_id"] == "123"
    assert tasks.latest_task(args)["job_ids"] == ["123"]
    print("competing process startup and reservation check, seconds", wait)


@pytest.mark.parametrize("same", [True, False])
def test_postgres_simultaneous_adopters_reuse_only_same_allocation(project, task_postgres, same):
    from chem_compute_ops.project_task_store import _task_authority_key, _task_authority_store

    _, args, _ = project
    path = args["remote_workdir"]
    request = {**args, "job_id": "123", "execute": True}
    fuse = Barrier(2)

    def adopt(submit_time):
        def scheduler(**request):
            fuse.wait(timeout=10)
            return {"status": "completed", "stdout": (
                f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n"
                f"123|me|{path}|PENDING|{submit_time}\n"
            )}

        return tool("adopt", scheduler)(request)

    with ThreadPoolExecutor(max_workers=2) as pool:
        observed = list(pool.map(adopt, [
            "2026-12-16T10:05:01",
            "2026-12-16T10:05:01" if same else "2026-12-16T10:15:01",
        ]))
    assert sorted(item["status"] for item in observed) == [
        "adopted", "already_adopted" if same else "blocked",
    ]
    history = _task_authority_store(args, read_only=True).read_history(_task_authority_key(args))
    assert len(history) == 1


@pytest.mark.parametrize("first_action", ["cancel", "adjust_queue"])
def test_postgres_interrupted_action_blocks_cross_action_until_reconcile(
    project, task_postgres, tmp_path, first_action,
):
    from servers.authorization import authorization_create_project_lease

    _, args, _ = project
    args = seed(args)
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel", "adjust_queue"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })
    assert lease["status"] == "ok"
    request = {**args, "execute": True, "project_lease_path": lease["lease_path"]}
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "CHEM_COMPUTE_OPS_TEST_REQUEST": json.dumps(request),
           "PYTHONPATH": os.pathsep.join([
               str(repo / "tools/mcp"), *(str(src) for src in sorted((repo / "packages").glob("*/src"))),
           ])}
    command = [sys.executable, "-c", """
import json, os, sys
from chem_compute_ops import project_task_actions

def scheduler(**kwargs):
    assert sys.argv[2] == "first", "unexpected scheduler dispatch"
    print(kwargs["tool_id"], flush=True)
    assert sys.stdin.read(1) == "g"
    os._exit(73)

actions = project_task_actions._ProjectTaskActions(scheduler)
values = json.loads(os.environ["CHEM_COMPUTE_OPS_TEST_REQUEST"])
if sys.argv[1] == "adjust_queue":
    values["partition"] = "free"
print(json.dumps(getattr(actions, sys.argv[1])(values)))
"""]
    first = subprocess.Popen(
        [*command, first_action, "first"], cwd=tmp_path, env=env, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    other_action = "adjust_queue" if first_action == "cancel" else "cancel"
    try:
        assert first.stdout is not None
        ready, _, _ = __import__("select").select([first.stdout], [], [], 15)
        assert ready
        assert first.stdout.readline().strip() == ("scancel" if first_action == "cancel" else "scontrol")
        started = time.perf_counter()
        concurrent = subprocess.run(
            [*command, other_action, "second"], cwd=tmp_path, env=env, text=True,
            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=15,
        )
        print(first_action, "competing process startup and reservation check, seconds", time.perf_counter() - started)
        assert json.loads(concurrent.stdout)["scheduler_request_sent"] is False
        _, error = first.communicate("g", timeout=15)
        assert first.returncode == 73, error
    finally:
        if first.poll() is None:
            first.kill()
            first.wait(timeout=10)
    path = args["remote_workdir"]
    result = tool("reconcile", lambda **kwargs: {
        "status": "completed", "stdout": (
            f"WORKDIR={path}\nACCOUNT_USER=me\nACCOUNT|123|CANCELLED|0:15|me|{path}\n"
        ),
    })(request)
    assert result["scheduler_terminal_confirmed"]
    assert result["scheduler_action_receipts"][f"{first_action}:123"]["scheduler_accepted"] is None
    repeated = subprocess.run(
        [*command, first_action, "retry"], cwd=tmp_path, env=env, text=True,
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=15,
    )
    assert json.loads(repeated.stdout)["scheduler_request_sent"] is False


def test_scheduler_reconciliation_skill_rejects_recycled_jobs_through_stdio(project, tmp_path):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = project
    example = skill_example(
        "chem-real-compute-orchestration", "chem_compute_project_reconcile", case="scheduler_receipt",
    )
    args = {**args, "task_id": example["task_id"]}
    submit_time = "2026-12-01T08:30:01"
    tasks.save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123", "scheduler_identity": {
            "job_id": "123", "owner": "fixture", "submit_time": submit_time,
        },
    })
    repo = Path(__file__).resolve().parents[3]
    evidence_row = tmp_path / "scheduler-observation.txt"
    env = {**os.environ, "CHEM_COMPUTE_PROJECT_ROOT": args["project_root"],
           "CHEM_COMPUTE_TEST_SCHEDULER_OBSERVATION": str(evidence_row)}
    process = subprocess.Popen(
        [sys.executable, "-c", """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import chem_mcp_server, mcp_router_catalog

def scheduler(**request):
    assert request["tool_id"] == "squeue"
    assert request["side_effect_level"] == "P3_remote_probe"
    assert "--local --duplicates" in request["remote_command"]
    stdout = Path(os.environ["CHEM_COMPUTE_TEST_SCHEDULER_OBSERVATION"]).read_text()
    return {"status": "completed", "stdout": stdout, "stdout_truncated": "TRUNCATED" in stdout}

mcp_router_catalog.run_remote_process = scheduler
raise SystemExit(chem_mcp_server.main([]))
""", str(repo / "tools/mcp")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert "vasp" in servers["servers"]
        name = "chem_compute_project_reconcile"
        discovery = call_mcp_tool(
            process, "chem_compute_list_tools", {"server": "chem-compute", "tool": name, "detail": "full"}, 3,
        )
        validate(example, discovery["tools"][0]["inputSchema"])
        path = args["remote_workdir"]
        replacement = f"123|{path}|2026-12-15T09:30:01\n"
        account = f"ACCOUNT|123|COMPLETED|0:0|fixture|{path}|{submit_time}\n"
        header = f"WORKDIR={path}\nACCOUNT_USER=fixture\n"
        evidence_row.write_text(header + replacement + account)
        wrong = call_mcp_tool(process, name, example, 4)
        assert not wrong["scheduler_terminal_confirmed"] and not wrong["matching_active_job_ids"]
        assert wrong["allocation_conflict_job_ids"] == ["123"]
        assert "persistence_status" not in wrong
        evidence_row.write_text(header + account + "QUEUE_UNAVAILABLE\n")
        unavailable = call_mcp_tool(process, name, example, 5)
        assert unavailable["queue_unavailable"] and not unavailable["scheduler_terminal_confirmed"]
        evidence_row.write_text(header + account + "TRUNCATED\n")
        truncated = call_mcp_tool(process, name, example, 6)
        assert truncated["blockers"] == ["scheduler_reconciliation_output_truncated"]
        evidence_row.write_text(header + account + account.replace(submit_time, "2026-12-15T09:30:01"))
        verified = call_mcp_tool(process, name, example, 7)
        assert verified["scheduler_terminal_confirmed"] and verified["persistence_status"] == "saved"
        assert not tasks.latest_task(args)["scientific_qualification_passed"]
        lost = {**args, "task_id": "lost-reply"}
        tasks.save_task_event(lost, action="submit_intent", result={
            "status": "started", "submission_uncertain": True,
        })
        request = {**example, "task_id": lost["task_id"]}
        lock = header + "LOCK_JOB=123\n"
        evidence_row.write_text(lock + account + "QUEUE_UNAVAILABLE\n")
        uncertain = call_mcp_tool(process, name, request, 8)
        assert uncertain["submission_uncertain"] and uncertain["next_action"] == "reconcile"
        assert not tasks.latest_task(lost)["job_ids"]
        evidence_row.write_text(lock + account + replacement)
        conflict = call_mcp_tool(process, name, request, 9)
        assert conflict["submission_uncertain"] and not tasks.latest_task(lost)["job_ids"]
        evidence_row.write_text(lock + replacement)
        recovered = call_mcp_tool(process, name, request, 10)
        assert recovered["persistence_status"] == "saved"
        identity = tasks.latest_task(lost)["scheduler_identity"]
        assert identity["submit_time"] == "2026-12-15T09:30:01" and identity["submit_time_clock"] == "UTC"
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_batch_adoption_skill_isolates_cross_site_reconciliation_and_lost_write(project, tmp_path):
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    name = "chem_compute_project_batch"
    example = skill_example("chem-real-compute-orchestration", name, case="adopt_scheduler_receipts")
    gaussian, orca = example["tasks"]
    save_task_event({**args, **gaussian}, action="submit_intent", result={
        "status": "started", "submission_uncertain": True,
    })
    repo = Path(__file__).resolve().parents[3]
    fail = tmp_path / "fail"
    calls = tmp_path / "calls"
    fail.touch()
    process = subprocess.Popen(
        [sys.executable, "-c", """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import chem_mcp_server, mcp_router_catalog, project_vasp

def scheduler(**request):
    assert request["tool_id"] == "squeue" and request["side_effect_level"] == "P3_remote_probe"
    if request["target"] == "site-a":
        assert "--local --duplicates" in request["remote_command"]
        path = "/scratch/project/gaussian-a"
        return {"status": "completed", "stdout": (
            f"WORKDIR={path}\\nACCOUNT_USER=fixture\\nLOCK_JOB=123\\n123|{path}|2026-12-16T10:00:00\\n"
        )}
    assert request["target"] == "site-b"
    with Path(sys.argv[3]).open("a") as path:
        path.write("site-b:123\\n")
    path = "/scratch/project/orca-b"
    return {"status": "completed", "stdout": (
        f"OWNER=fixture\\nWORKDIR={path}\\nSCHEDULER_WORKDIR={path}\\nSOURCE=squeue\\n"
        f"123|fixture|{path}|PENDING|2026-12-16T10:00:00\\n"
    )}

save = project_vasp.save_task_event

def save_event(arguments, **receipt):
    if arguments["task_id"] == "orca-parent" and Path(sys.argv[2]).exists():
        raise OSError("test_task_authority_write_failure")
    return save(arguments, **receipt)

project_vasp.save_task_event = save_event
mcp_router_catalog.run_remote_process = scheduler
raise SystemExit(chem_mcp_server.main([]))
""", str(repo / "tools/mcp"), str(fail), str(calls)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "CHEM_COMPUTE_PROJECT_ROOT": args["project_root"]},
    )
    try:
        initialize_mcp(process)
        assert "gaussian" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        discovery = call_mcp_tool(
            process, "chem_compute_list_tools", {"server": "chem-compute", "tool": name, "detail": "full"}, 3,
        )
        validate(example, discovery["tools"][0]["inputSchema"])
        interrupted = call_mcp_tool(process, name, example, 4)
        assert interrupted["status"] == "partial", interrupted
        assert interrupted["progress"]["reconcile_task_ids"] == [gaussian["task_id"]]
        assert interrupted["progress"]["retry_adoption_task_ids"] == [orca["task_id"]]
        assert [row["next_action"] for row in interrupted["tasks"]] == ["reconcile", "adopt"]
        assert interrupted["tasks"][1]["adoption"]["job_identity_verified"]
        fail.unlink()
        resumed = call_mcp_tool(process, name, {**example, "offset": 1}, 5)
        assert resumed["status"] == "completed" and resumed["tasks"][0]["status"] == "adopted"
        reused = call_mcp_tool(process, name, {**example, "offset": 1}, 6)
        assert reused["tasks"][0]["status"] == "already_adopted"
        # A job number can arrive before its acknowledgement is confirmed.
        # It is not evidence that the original submit intent was resolved.
        save_task_event({**args, **gaussian}, action="submit", result={
            "status": "submitted", "submission_uncertain": True, "job_id": gaussian["job_id"],
        })
        mixed = call_mcp_tool(process, name, example, 7)
        assert mixed["status"] == "partial"
        assert mixed["progress"]["reconcile_task_ids"] == [gaussian["task_id"]]
        assert mixed["progress"]["incomplete_task_ids"] == [gaussian["task_id"]]
        assert mixed["progress"]["reused_task_ids"] == [orca["task_id"]]
        stopped = call_mcp_tool(process, name, {**example, "failure_policy": "stop"}, 8)
        assert stopped["status"] == "blocked" and stopped["progress"]["next_offset"] == 0
        assert stopped["progress"]["processed"] == 1
        reconciled = call_mcp_tool(process, "chem_compute_project_reconcile", {
            "task_id": gaussian["task_id"], "execute": True,
        }, 9)
        assert reconciled["persistence_status"] == "saved" and not reconciled["submission_uncertain"]
        complete = call_mcp_tool(process, name, example, 10)
        assert complete["status"] == "completed"
        assert complete["progress"]["reused_task_ids"] == [gaussian["task_id"], orca["task_id"]]
        assert calls.read_text().splitlines() == ["site-b:123"] * 2
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_independent_batch_preserves_engine_target_without_dependencies_through_stdio(project):
    from _mcp_test_helpers import start_mcp_server

    _, args, evidence = project
    name = "chem_compute_project_batch"
    example = skill_example("chem-real-compute-orchestration", name, case="independent_mixed_preview")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": args["project_root"],
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_EXECUTION_MODE": "assist",
    })
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        discovery = call_mcp_tool(
            process, "chem_compute_list_tools", {"server": "chem-compute", "tool": name, "detail": "full"}, 3,
        )
        validate(example, discovery["tools"][0]["inputSchema"])
        preview = call_mcp_tool(process, name, example, 4)
        assert [row["task_id"] for row in preview["tasks"]] == ["vasp-relax", "orca-relax"]
        for row, task in zip(preview["tasks"], example["tasks"], strict=True):
            assert row.get("preparation", {}).get("engine") == task["engine"], row
            assert row["preparation"].get("execution_performed") is not True
        rejected = call_mcp_tool(process, name, {**example, "submission_mode": "array"}, 5)
        assert rejected["blockers"] == ["native_batch_array_requires_vasp"]
    finally:
        process.terminate()
        process.wait(timeout=10)
    submits = []
    batch = tool("batch", None, facade={
        "prepare": lambda _: {"status": "prepared"},
        "submit": lambda task: submits.append(task) or {"status": "submitted", "job_id": str(700 + len(submits))},
    })
    result = batch({**args, **example, "execute": True})
    assert result["status"] == "completed"
    assert [item["submission"]["job_id"] for item in result["tasks"]] == ["701", "702"]
    assert [(row["engine"], row["target"], row.get("scheduler_dependency")) for row in submits] == [
        ("vasp", "site-a", None), ("orca", "site-b", None),
    ]


@pytest.mark.parametrize("real_vaspkit", [
    False, pytest.param(True, marks=pytest.mark.skipif(
        os.getenv("CHEM_COMPUTE_TEST_VASPKIT_402") != "1", reason="requires local VASPKIT 1.5.0",
    )),
])
def test_vasp_recovery_with_vaspkit_skill_through_stdio(project, tmp_path, real_vaspkit):
    from chem_compute_ops.project_execution import file_identity
    from chem_compute_ops.project_task_store import latest_task, save_task_event
    from servers.structure import parse_poscar

    _, args, _ = project
    repo = Path(__file__).resolve().parents[3]
    root = Path(args["project_root"])
    inputs = root / "initial"
    inputs.mkdir()
    existing_mask = repo / "packages/chem_compute_vasp/tests/fixtures/contcar_minimal_converged.txt"
    coordinates = existing_mask.read_bytes()
    (inputs / "POSCAR").write_bytes(coordinates)
    (inputs / "INCAR").write_text("ENCUT=400\nNSW=40\nIBRION=2\nEDIFF=1E-6\n")
    (inputs / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    (inputs / "POTCAR").write_text("\n".join(
        f"TITEL = PAW_PBE {symbol}\nVRHFIN ={symbol}:\nEnd of Dataset" for symbol in ("Pt", "C", "O")
    ))
    name = "chem_compute_project_recover"
    example = skill_example("chem-real-compute-orchestration", name, case="vasp_relaxation_vaspkit")
    args = {**args, "task_id": example["task_id"], "task_family": "relax"}
    counter = tmp_path / "runs"
    env = {**os.environ, "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_TEST_VASPKIT_COUNT": str(counter)}
    real_flag = "real" if real_vaspkit else "fixture"

    def server():
        return subprocess.Popen(
            [sys.executable, "-c", """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import chem_mcp_server, mcp_router_catalog
from chem_compute_ops import project_recovery
from servers import vasp_input_compiler as compiler

def no_remote(**request):
    raise AssertionError("this workflow should run entirely locally")

real_runner = compiler.run_local_vaspkit
save = project_recovery.save_task_event
counter = Path(os.environ["CHEM_TEST_VASPKIT_COUNT"])

def save_child(arguments, **event):
    if counter.with_suffix(".write-failure").exists():
        raise OSError("test_recovery_write_failure")
    return save(arguments, **event)

def local_runner(**request):
    with counter.open("a") as stream:
        stream.write("402\\n")
    if sys.argv[2] == "real":
        return real_runner(**request)
    directory = Path(request["workdir"])
    assert request["stdin_text"].splitlines()[:4] == ["04", "402", "1", "1"]
    expected = (directory / "POSCAR").read_text()
    if counter.with_suffix(".bad").exists():
        expected = expected.replace("0.520000 0.500000 0.500000", "0.600000 0.500000 0.500000")
    (directory / "POSCAR_FIX.vasp").write_text(expected.replace("T T F", "F F F"))
    return {"status": "completed", "version": "1.5.0", "interactive_transport": "fixture"}

compiler.run_local_vaspkit = local_runner
project_recovery.save_task_event = save_child
mcp_router_catalog.run_remote_process = no_remote
raise SystemExit(chem_mcp_server.main([]))
""", str(repo / "tools/mcp"), real_flag],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )

    def discover(process):
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        tools = call_mcp_tool(
            process, "chem_compute_list_tools", {"server": "chem-compute", "tool": name, "detail": "full"}, 3,
        )["tools"]
        validate(example, tools[0]["inputSchema"])

    process = server()
    try:
        discover(process)
        prepared = call_mcp_tool(process, "chem_compute_project_prepare", {
            **{key: args[key] for key in ("task_id", "engine", "target", "remote_root", "resources", "task_family")},
            "source_directory": str(inputs), "display_name": "Relaxation", "remote_name": "fixture_relax",
            "execute": True,
        }, 4)
        assert prepared["status"] == "prepared", prepared
        bundle = Path(prepared["workdir"])
        contcar = bundle / "CONTCAR"
        observed = coordinates.replace(b"0.500000 0.500000 0.500000", b"0.520000 0.500000 0.500000")
        observed += b"\nCartesian\n0 0 0\n0 0 0\n0 0 0\n"
        contcar.write_bytes(observed)
        save_task_event(args, action="collect", result={
            "status": "collected", "scheduler_terminal_confirmed": True,
            "output_origin": "collected", "output_identity": {"CONTCAR": file_identity(contcar)},
        })
        before = {item.name: file_identity(item) for item in bundle.iterdir() if item.is_file()}
        preview = call_mcp_tool(process, name, {**example, "execute": False}, 5)
        assert preview["status"] == "planned", preview
        assert not Path(preview["new_workdir"]).exists() and not counter.exists()
        assert "POSCAR" not in preview["input_identity"]
        invalid = call_mcp_tool(process, name, {**example, "selective_dynamics_policy": {
            "groups": [{"name": "support", "role": "support", "indices": [300], "constraint": "fixed"}],
        }}, 6)
        assert "selective_dynamics_policy_group_invalid" in invalid["blockers"]
        assert not counter.exists() and not Path(preview["new_workdir"]).exists()
        if not real_vaspkit:
            counter.with_suffix(".bad").touch()
            invalid = call_mcp_tool(process, name, example, 7)
            assert "vaspkit_constraint_geometry_changed" in invalid["blockers"]
            assert not Path(preview["new_workdir"]).exists()
            counter.with_suffix(".bad").unlink()
            counter.with_suffix(".write-failure").touch()
            uncommitted = call_mcp_tool(process, name, example, 8)
            assert "test_recovery_write_failure" in uncommitted["blockers"]
            assert latest_task({**args, "task_id": example["new_task_id"]}) is None
            assert Path(preview["new_workdir"]).is_dir()
            counter.with_suffix(".write-failure").unlink()
        recovered = call_mcp_tool(process, name, example, 9)
        assert recovered["status"] == "prepared", recovered
        report = recovered["recovery_report"]
        child = Path(recovered["workdir"])
        assert report["selective_dynamics"]["generation_source"] == "vaspkit_402_verified"
        assert report["selective_dynamics"]["ionic_velocity_block_removed"]
        assert report["incar_changes"]["IBRION"]["after"] == 1
        assert report["incar_changes"]["NSW"]["after"] == 60
        assert report["source_contcar_sha256"] == before["CONTCAR"]["sha256"]
        assert report["child_sha256"] == {p.name: file_identity(p)["sha256"] for p in child.iterdir() if p.is_file()}
        assert parse_poscar(child / "POSCAR")["selective_flags"] == [
            [False, False, False], [True, True, True], [False, False, False],
        ]
        assert report["readback_verified"] and not recovered["submission_performed"]
    finally:
        process.terminate()
        process.wait(timeout=10)

    process = server()
    try:
        discover(process)
        contcar.write_bytes(observed[:-12])
        blocked = call_mcp_tool(process, name, example, 4)
        assert "recovery_output_identity_changed" in blocked["blockers"]
        contcar.write_bytes(observed)
        replay = call_mcp_tool(process, name, example, 5)
        assert replay["recovery_reused"] and replay["event_id"] == recovered["event_id"]
        assert replay["recovery_report"] == report
        assert counter.read_text().splitlines() == ["402"] * (1 if real_vaspkit else 3)
        assert {item.name: file_identity(item) for item in bundle.iterdir() if item.is_file()} == before
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_reconciliation_executes_generated_slurm_probe_against_loopback(project, tmp_path):
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    root = (tmp_path / "site").resolve()
    path = root / "metal" / "01_adsorbed"
    path.mkdir(parents=True)
    args = {**args, "remote_root": str(root), "remote_workdir": str(path), "execute": True}
    owner = subprocess.check_output(["id", "-un"], text=True).strip()
    submit_time = "2026-12-01T08:30:01"
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123",
        "scheduler_identity": {"owner": owner, "job_id": "123", "submit_time": submit_time},
    })
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    for name in ("squeue", "sacct"):
        executable = mock_bin / name
        executable.write_text(
            "#!/bin/sh\ncase \" $* \" in (*' --local '*) ;; (*) exit 66;; esac\n"
            'case "$*" in (*--jobs=*) if test -f "$0.invalid"; then echo "Invalid job id specified" >&2; exit 1; fi;; esac\n'
            'test ! -f "$0.unavailable" || exit 1\n'
            'cat "$0.rows"\n',
        )
        executable.chmod(0o700)
        (mock_bin / f"{name}.rows").touch()
    (mock_bin / "sacct.rows").write_text(
        f"123|COMPLETED|0:0|{owner}|{path}|{submit_time}\n"
    )
    (mock_bin / "squeue.rows").write_text(f"123|{path}|2026-12-15T09:30:01\n")

    def loopback(**request):
        assert request["side_effect_level"] == "P3_remote_probe"
        shell = shlex.split(request["remote_command"])
        assert shell[:2] == ["bash", "-lc"]
        finished = subprocess.run(
            ["bash", "-c", shell[2]], env={**os.environ, "PATH": str(mock_bin) + os.pathsep + os.environ["PATH"]},
            text=True, capture_output=True, timeout=10, check=True,
        )
        return {"status": "completed", "stdout": finished.stdout, "stderr": finished.stderr}

    reconcile = tool("reconcile", loopback)
    assert reconcile(args)["allocation_conflict_job_ids"] == ["123"]
    (mock_bin / "squeue.rows").write_text(f"123|{path}|{submit_time}\n")
    (mock_bin / "sacct.unavailable").touch()
    active = reconcile(args)
    assert active["matching_active_job_ids"] == ["123"] and active["accounting_unavailable"]
    assert not active["scheduler_terminal_confirmed"]
    (mock_bin / "squeue.rows").write_text("")
    (mock_bin / "squeue.invalid").touch()
    (mock_bin / "sacct.unavailable").unlink()
    terminal = reconcile(args)
    assert terminal["scheduler_terminal_confirmed"] and terminal["persistence_status"] == "saved"


def test_reconciliation_binds_array_cluster_and_sluid_metadata(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    _, args, _ = project
    identity = {
        "owner": "fixture", "job_id": "123_4", "array_job_id": "123",
        "array_task_id": "4", "cluster": "site-a", "sluid": "s-2",
        "original_sluid": "s-1", "restarts": "1", "submit_time": "2026-12-16T10:05:01",
    }
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123_4", "scheduler_identity": identity,
    })
    path = args["remote_workdir"]

    def scheduler(**kwargs):
        return {"status": "completed", "stdout": (
            f"WORKDIR={path}\nACCOUNT_USER=fixture\n"
            "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,ArrayJobID,ArrayTaskID,Cluster,SLUID,OriginalSLUID,Restarts\n"
            "ACCOUNT|123_4|COMPLETED|0:0|fixture|" + path
            + "|2026-12-16T10:05:01|123|4|site-a|s-2|s-1|1\n"
        )}

    result = tool("reconcile", scheduler)({**args, "execute": True})
    assert result["scheduler_terminal_confirmed"]
    assert result["accounting"]["123_4"]["sluid"] == "s-2"
    assert result["accounting"]["123_4"]["restarts"] == "1"
    changed = identity | {"sluid": "s-3"}
    save_task_event(args, action="status", result={
        "status": "running", "job_ids": ["123_4"], "scheduler_identity": changed,
    })
    conflict = tool("reconcile", scheduler)({**args, "execute": True})
    assert conflict["scheduler_terminal_confirmed"] is False
    assert conflict["allocation_conflict_job_ids"] == ["123_4"]

    def requeued(**kwargs):
        result = scheduler(**kwargs)
        result["stdout"] += (
            f"ACCOUNT|123_4|COMPLETED|0:0|fixture|{path}|2026-12-16T11:05:01"
            "|123|4|site-a|s-4|s-1|2\n"
        )
        return result

    descendant = tool("reconcile", requeued)({**args, "execute": True})
    assert descendant["scheduler_terminal_confirmed"]
    assert descendant["verified_requeue_submit_times"] == {"123_4": "2026-12-16T11:05:01"}
    assert latest_task(args)["scheduler_identity"] == {
        **changed, "sluid": "s-4", "restarts": "2", "submit_time": "2026-12-16T11:05:01", "requeue_verified": True,
    }


def test_active_requeue_retires_output_and_terminal_evidence_from_prior_run(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event, task_review

    _, args, _ = project
    job = "123"
    previous_submit = "2026-12-16T10:05:01"
    new_submit = "2026-12-16T11:05:01"
    path = args["remote_workdir"]
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": job, "scheduler_identity": {
            "owner": "fixture", "job_id": job, "cluster": "fixture", "sluid": "s-1",
            "original_sluid": "s-1", "restarts": "0", "submit_time": previous_submit,
        },
    })
    save_task_event(args, action="collect", result={
        "status": "collected", "scheduler_terminal_confirmed": True,
        "output_origin": "collected", "output_identity": {"CONTCAR": {"sha256": "a" * 64}},
    })
    save_task_event(args, action="supplement", result={
        "status": "collected", "note": "reviewed initial run", "labels": {"reviewed": "yes"},
    })
    stale = latest_task(args)
    assert task_review(stale)["labels"] == {"reviewed": "yes"}
    output = (
        f"WORKDIR={path}\nACCOUNT_USER=fixture\n{job}|{path}|{new_submit}|{job}|N/A\n"
        "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID,OriginalSLUID,Restarts\n"
        f"ACCOUNT|{job}|COMPLETED|0:0|fixture|{path}|{previous_submit}|fixture|s-1|s-1|0\n"
        f"ACCOUNT|{job}|RUNNING|0:0|fixture|{path}|{new_submit}|fixture|s-2|s-1|1\n"
    )
    run = tool("reconcile", lambda **_: {"status": "completed", "stdout": output})
    for _ in range(2):
        reconciled = run({**args, "execute": True})
        assert reconciled["matching_active_job_ids"] == [job]
        assert not reconciled["scheduler_terminal_confirmed"]
        record = latest_task(args)
        assert record["scheduler_identity"]["sluid"] == "s-2"
        assert not record["scheduler_terminal_confirmed"]
        assert not record["output_origin"] and not record["output_identity"]
        assert "collect" not in record["operation_results"]
        assert record["lifecycle_stage"] in {"submitted", "running"}
        assert task_review(record)["labels"] == {}
        assert record["supplements"] == stale["supplements"]
    save_task_event(args, action="supplement", result={
        "status": "running", "note": "second attempt", "labels": {"progress": "checking"},
    })
    assert task_review(latest_task(args))["labels"] == {"progress": "checking"}
    with pytest.raises(ValueError, match="task_context_changed_during_operation"):
        save_task_event(args, action="collect", expected_record=stale, result={
            "status": "collected", "scheduler_terminal_confirmed": True,
            "output_origin": "collected", "output_identity": stale["output_identity"],
        })


@pytest.mark.parametrize("live_run", ["s-1", "s-2"])
def test_queue_update_reuse_is_limited_to_the_same_scheduler_attempt(project, monkeypatch, live_run):
    from chem_compute_ops.project_task_store import save_task_event

    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    job = "123"
    initial = "2026-12-16T10:05:01"
    path = args["remote_workdir"]
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": job, "scheduler_identity": {
            "owner": "fixture", "job_id": job, "cluster": "fixture", "sluid": "s-1",
            "original_sluid": "s-1", "restarts": "0", "submit_time": initial,
        },
    })
    monkeypatch.setattr(actions, "record_project_execution", lambda event: {
        "status": "ok", "authorization": {"lease_path": "fixture"}, "lease_id": "fixture",
    })
    mutations = []

    def accept(**receipt):
        mutations.append(receipt["remote_command"])
        return {"status": "completed"}

    adjust = tool("adjust_queue", accept)
    request = {**args, "nice": 10, "execute": True}
    assert adjust(request)["allocation"]["sluid"] == "s-1"
    assert adjust(request)["reused"]
    # The same-run fixture changes only the accounting segment and restart
    # count. A new live run must also corroborate the prior row and submit time.
    stamp = initial if live_run == "s-1" else "2026-12-16T11:05:01"
    output = (
        f"WORKDIR={path}\nACCOUNT_USER=fixture\n{job}|{path}|{stamp}|{job}|N/A\n"
        "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID,OriginalSLUID,Restarts\n"
        f"ACCOUNT|{job}|PENDING|0:0|fixture|{path}|{stamp}|fixture|s-2|{live_run}|1\n"
    )
    if live_run != "s-1":
        output += f"QUEUE_SLUID={live_run}\nACCOUNT|{job}|TIMEOUT|0:9|fixture|{path}|{initial}|fixture|s-1|s-1|0\n"
    observed = tool("reconcile", lambda **_: {"status": "completed", "stdout": output})(request)
    assert observed["verified_requeue_submit_times"] == {job: stamp}
    assert observed["persistence_status"] == "saved"
    assert adjust(request)["allocation"] == {
        "cluster": "fixture", "sluid": "s-2", "restarts": "1", "submit_time": stamp,
    }
    assert adjust(request)["reused"]
    assert len(mutations) == 2
    # squeue's live SLUID is sacct OriginalSLUID, not the segment SLUID.
    for command, expected in zip(mutations, ("s-1", live_run), strict=True):
        script = shlex.split(command)[-1]
        assert "--Format=SLUID:64" in script
        assert f"""test "$sluid" = '{expected}' || {{ echo SCHEDULER_ALLOCATION_UNCONFIRMED""" in script


@pytest.mark.parametrize("action,job", [
    ("cancel", "123_4"), ("cancel", "123+1"), ("cancel", "67108987"), ("adjust_queue", "123+1"),
])
def test_scheduler_mutation_requires_the_live_cluster_and_sluid(project, tmp_path, action, job):
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    site = (tmp_path / "site").resolve()
    path = site / "run"
    path.mkdir(parents=True)
    args = {**args, "remote_root": str(site), "remote_workdir": str(path), "job_id": job}
    owner = subprocess.check_output(["id", "-un"], text=True).strip()
    stamp = "2026-12-16T10:05:01"
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": job, "scheduler_identity": {
            "job_id": job, "owner": owner, "submit_time": stamp, "cluster": "site-a", "sluid": "s-123",
            "submission_received_at_utc": stamp + "+00:00",
        },
    })
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    for name, script in {
        "squeue": (
            'test "$TZ" = UTC && test "$SLURM_TIME_FORMAT" = standard || exit 64\n'
            'for arg in "$@"; do case "$arg" in '
            '--format=%T) printf "%s\\n" "$OBSERVED_STATE"; exit;; '
            '--format=*%T*) state="|PENDING";; '
            '--Format=Origin:*) printf "%s\\n" "$OBSERVED_ORIGIN"; exit;; '
            '--Format=SLUID:*) printf "%s\\n" "$OBSERVED_SLUID"; exit;; '
            'esac; done\n'
            f'printf "%s%s|%s\\n" {shlex.quote(f"{job}|{owner}|{path}")} "${{state:-}}" {stamp}'
        ),
        "scontrol": (
            'if test "$1 $2" = "show config"; then printf "ClusterName = %s\\n" "$OBSERVED_CLUSTER"; '
            'else echo dispatched >> "$ACTION_COUNT"; fi'
        ),
        "scancel": 'echo dispatched >> "$ACTION_COUNT"',
    }.items():
        executable = mock_bin / name
        executable.write_text("#!/bin/sh\n" + script + "\n")
        executable.chmod(0o700)

    def run_command(plan, cluster, sluid, state="RUNNING", origin="NA"):
        return subprocess.run(
            ["bash", "-c", plan],
            env={**os.environ, "PATH": str(mock_bin) + os.pathsep + os.environ["PATH"],
                 "OBSERVED_CLUSTER": cluster, "OBSERVED_SLUID": sluid, "OBSERVED_STATE": state,
                 "OBSERVED_ORIGIN": origin,
                 "TZ": "Asia/Shanghai", "SLURM_TIME_FORMAT": "relative",
                 "ACTION_COUNT": str(tmp_path / "actions")},
            text=True, capture_output=True, timeout=10,
        )

    request = {**args, **({"nice": 10} if action == "adjust_queue" else {})}
    if action == "adjust_queue":
        from chem_compute_ops.project_task_actions import _ProjectTaskActions

        # Exercise the generated shell without writing to scheduler or project authority.
        commands = []
        from unittest.mock import patch

        def capture(**kw):
            commands.append(shlex.split(kw["remote_command"])[-1])
            return {"status": "failed", "stderr": "JOB_NOT_PENDING_OR_IDENTITY_MISMATCH"}

        with patch("chem_compute_ops.project_task_actions.record_project_execution", return_value={"status": "ok"}):
            _ProjectTaskActions(capture).adjust_queue({**request, "execute": True})
        command = commands[0]
    else:
        cancel = tool(action, lambda **_: pytest.fail("preview must not dispatch"))
        command = cancel(request)["remote_command"]
        if "+" in job:
            assert "HETEROGENEOUS_COMPONENT_NOT_STARTED" in run_command(
                command, "site-a", "s-123", "PENDING",
            ).stderr
            assert cancel({**request, "only_pending": True})["scheduler_request_sent"] is False
        if job == "67108987":
            assert "FEDERATED_CANCEL_SCOPE_UNVERIFIED" in run_command(
                command, "site-a", "s-123", origin="site-b",
            ).stderr
            assert "SCHEDULER_ALLOCATION_UNCONFIRMED" in run_command(
                command, "site-a", "s-123", origin="",
            ).stderr
    assert run_command(command, "site-b", "s-123").returncode != 0
    assert run_command(command, "site-a", "s-other").returncode != 0
    assert run_command(command, "site-a", "").returncode != 0
    assert not (tmp_path / "actions").exists()
    assert run_command(command, "site-a", "s-123").returncode == 0
    assert (tmp_path / "actions").read_text() == "dispatched\n"


@pytest.mark.parametrize("source,job", [
    ("squeue", "123_4"), ("sacct", "123_4"), ("sacct", "123+1"),
])
def test_adoption_accepts_current_scheduler_column_shapes(project, tmp_path, source, job):
    _, args, _ = project
    site = (tmp_path / "site").resolve()
    path = site / "run"
    path.mkdir(parents=True)
    args = {**args, "remote_root": str(site), "remote_workdir": str(path), "job_id": job}
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    owner = subprocess.check_output(["id", "-un"], text=True).strip()
    queue = f"{job}|{owner}|{path}|PENDING|2026-12-16T10:05:01|123|4"
    account = f"{job}|{owner}|{path}|COMPLETED|0:0|2026-12-16T10:05:01|site-a|2|s-2|s-1"
    for name, script in (
        ("squeue", f"printf '%s\\n' {shlex.quote(queue)}" if source == "squeue" else ":"),
        ("sacct", 'if test "$1" = --helpformat; then echo "Cluster Restarts SLUID OriginalSLUID"; '
         f"else printf '%s\\n' {shlex.quote(account)}; fi"),
    ):
        executable = mock_bin / name
        executable.write_text("#!/bin/sh\n" + script + "\n")
        executable.chmod(0o700)

    def loopback(**request):
        _, _, command = shlex.split(request["remote_command"])
        finished = subprocess.run(
            ["bash", "-c", command],
            env={**os.environ, "PATH": str(mock_bin) + os.pathsep + os.environ["PATH"]},
            text=True, capture_output=True, timeout=10, check=True,
        )
        return {"status": "completed", "stdout": finished.stdout}

    result = tool("adopt", loopback)({**args, "execute": True})
    assert result["status"] == "adopted", result
    identity = result["job_identity"]
    assert identity["source"] == source
    if "_" in job:
        assert identity["array_task_id"] == "4"
    else:
        assert identity["het_job_offset"] == "1"
    if source == "sacct":
        assert identity["cluster"] == "site-a" and identity["original_sluid"] == "s-1"


def test_unbound_lock_job_without_matching_observation_remains_unknown(project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = project
    tasks.save_task_event(args, action="submit_intent", result={
        "status": "started", "submission_uncertain": True,
    })
    path = args["remote_workdir"]
    reconcile = tool("reconcile", lambda **kw: {
        "status": "completed", "stdout": f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123\n",
    })
    result = reconcile({**args, "execute": True})
    assert result["submission_uncertain"] and result["retry_permitted"] is False
    assert result["job_id"] == "123"
    assert tasks.latest_task(args)["job_ids"] == []

    def timeout(**kwargs):
        raise subprocess.TimeoutExpired("ssh", 30)

    interrupted = tool("reconcile", timeout)({**args, "execute": True})
    assert interrupted["status"] == "blocked" and interrupted["next_action"] == "reconcile"
    assert interrupted["retry_permitted"] is False and interrupted["submission_uncertain"]
    assert tasks.latest_task(args)["job_ids"] == []


def test_single_active_job_in_directory_without_receipt_cannot_bind_uncertain_submit(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    _, args, _ = project
    save_task_event(args, action="submit_intent", result={"status": "started", "submission_uncertain": True})
    path = args["remote_workdir"]
    seen = f"WORKDIR={path}\nACCOUNT_USER=fixture\n123|{path}|2026-12-16T10:05:01\n"
    reconcile = tool("reconcile", lambda **_: {"status": "completed", "stdout": seen})
    request = {**args, "execute": True}
    blocked = reconcile(request)
    assert blocked["blockers"] == ["scheduler_reconciliation_exact_job_evidence_required"]
    assert blocked["matching_active_job_ids"] == ["123"] and blocked["retry_permitted"] is False
    assert latest_task(args)["job_ids"] == []
    seen += "LOCK_JOB=123\n"
    assert reconcile(request)["persistence_status"] == "saved"
    assert latest_task(args)["job_ids"] == ["123"]
    saved = latest_task(args)["scheduler_identity"]
    assert saved["submit_time"] == "2026-12-16T10:05:01" and saved["owner"] == "fixture"
    preview = tool("cancel", lambda **_: pytest.fail("preview only"))(args)
    assert saved["submit_time"] in preview["remote_command"] and "TZ=UTC" in preview["remote_command"]
    seen = seen.replace("10:05:01", "11:05:01")
    assert reconcile(request)["allocation_conflict_job_ids"] == ["123"]


@pytest.mark.parametrize("conflict", ["account", "second_queue", "wrong_directory"])
def test_lost_reply_does_not_splice_another_allocation(project, conflict):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    _, args, _ = project
    save_task_event(args, action="submit_intent", result={"status": "started", "submission_uncertain": True})
    path = args["remote_workdir"]
    old, new = "2026-12-16T10:05:01", "2026-12-16T11:05:01"
    other = {
        "account": f"ACCOUNT|123|FAILED|1:0|fixture|{path}|{old}",
        "second_queue": f"123|{path}|{old}",
        "wrong_directory": f"123|{path}/stale|{new}",
    }[conflict]
    seen = f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123\n123|{path}|{new}\n{other}\n"
    reconcile = tool("reconcile", lambda **_: {"status": "completed", "stdout": seen})
    result = reconcile({**args, "execute": True})
    assert result["submission_uncertain"] and result["next_action"] == "reconcile"
    assert not latest_task(args)["job_ids"]


def test_postgres_racing_reconciliation_preserves_first_verified_allocation(project, task_postgres):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    _, args, _ = project
    save_task_event(args, action="submit_intent", result={"status": "started", "submission_uncertain": True})
    path = args["remote_workdir"]
    header = f"WORKDIR={path}\nACCOUNT_USER=fixture\nLOCK_JOB=123\n"
    barrier = Barrier(2)

    def recover(stamp):
        def scheduler(**kwargs):
            barrier.wait(timeout=10)
            return {"status": "completed", "stdout": header + (
                "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID\n"
                f"ACCOUNT|123|COMPLETED|0:0|fixture|{path}|{stamp}|site|run-{stamp[-1]}\n"
            )}
        return tool("reconcile", scheduler)({**args, "execute": True})

    # Both simulated allocations must be possible after this intent.
    intent = latest_task(args)["recorded_at_ns"] // 10**9
    stamps = [time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(intent + offset)) for offset in (0, 1)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(recover, stamps))
    assert sorted(reply["persistence_status"] for reply in replies) == ["failed", "saved"]
    saved = next(reply for reply in replies if reply["persistence_status"] == "saved")
    identity = latest_task(args)["scheduler_identity"]
    assert identity == saved["scheduler_identity"]
    assert identity["cluster"] == "site" and identity["sluid"] == "run-" + identity["submit_time"][-1]


@pytest.mark.parametrize("after_intent", [False, True])
def test_reconcile_releases_submit_reservation_only_before_dispatch(
    project, monkeypatch, after_intent,
):
    from chem_compute_ops import project_layout
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = project
    request = {**args, "execute": True}
    calls = []

    @tasks.project_task_call
    def fake_submit(request):
        calls.append(request["task_id"])
        return {"status": "submitted", "job_id": "701"}

    def stop_before_dispatch(*args, **kwargs):
        raise SystemExit(73)

    with monkeypatch.context() as patch:
        if after_intent:
            patch.setattr(project_layout, "replace_text", stop_before_dispatch)
        else:
            patch.setattr(tasks, "save_task_event", stop_before_dispatch)
        with pytest.raises(SystemExit):
            fake_submit(request)

    reply = tool("reconcile", lambda **kw: pytest.fail("no scheduler dependency"))(request)
    assert reply["status"] == "submission_not_dispatched" and reply["retry_permitted"]
    assert fake_submit(request)["job_id"] == "701"
    assert calls == [args["task_id"]]


@pytest.mark.parametrize("engine", ["orca", "gaussian", "md"])
def test_adopt_cross_site_same_job_and_path_without_vasp_hashes(project, engine):
    from chem_compute_ops.project_task_store import latest_task

    _, args, _ = project
    path = args["remote_workdir"]
    seen = []

    def scheduler(**kwargs):
        seen.append(kwargs["target"])
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n"
            f"123|me|{path}|RUNNING|2026-12-16T10:05:01\n"
        )}

    tasks = [
        {"task_id": f"{engine}-{site}", "job_id": "123", "target": site,
         "remote_workdir": path, "engine": engine}
        for site in ("alpha", "beta")
    ]
    result = tool("batch", scheduler)({
        **args, "tasks": tasks, "submission_mode": "adopt", "execute": True,
    })
    assert [row["status"] for row in result["tasks"]] == ["adopted"] * 2
    assert seen == ["alpha", "beta"]
    for task in tasks:
        saved = latest_task({**args, **task})
        assert saved["context"]["engine"] == engine
        assert saved["historical_job"]["target"] == task["target"]
        assert not saved["input_identity"]


def test_repeated_queue_update_reuses_committed_receipt(project, monkeypatch):
    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    monkeypatch.setattr(actions, "record_project_execution", lambda event: {
        "status": "ok", "authorization": {"lease_path": "fixture"}, "lease_id": "fixture",
    })
    calls = []

    def scheduler(**kwargs):
        calls.append(kwargs)
        return {"status": "completed"}

    request = {**args, "partition": "free", "execute": True}
    adjust = tool("adjust_queue", scheduler)
    original = adjust(request)
    reused = adjust(request)
    assert reused["run_id"] == original["run_id"] and reused["reused"] is True
    assert reused["scheduler_request_sent"] is False
    assert adjust({**request, "partition": "new"})["scheduler_accepted"]
    assert len(calls) == 2


def test_matching_queue_value_does_not_unlock_an_update_still_in_flight(project, monkeypatch):
    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    valid = {"status": "ok", "authorization": {"lease_path": "fixture"}, "lease_id": "fixture"}
    monkeypatch.setattr(actions, "record_project_execution", lambda event: valid)
    request = {**args, "partition": "free", "execute": True}
    path = args["remote_workdir"]
    calls = 0

    def scheduler(**kwargs):
        nonlocal calls
        calls += 1
        observed = tool("reconcile", lambda **kw: {
            "status": "completed", "stdout": f"WORKDIR={path}\n123|{path}\nSETTING|123|Partition=free\n",
        })(request)
        assert observed["scheduler_action_receipts"]["adjust_queue:123"]["settings_confirmed"]
        pending = tool("adjust_queue", lambda **kw: pytest.fail("duplicate dispatch"))(request)
        assert pending["next_action"] == "reconcile"
        return {"status": "completed"}

    result = tool("adjust_queue", scheduler)(request)
    assert result["scheduler_accepted"] and calls == 1


def test_cancel_and_queue_adjustment_share_one_job_reservation(project):
    from servers.authorization import authorization_create_project_lease

    _, args, _ = project
    args = seed(args)
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel", "adjust_queue"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })
    assert lease["status"] == "ok"
    calls = []

    def scheduler(**kwargs):
        calls.append(kwargs["tool_id"])
        return {"status": "unknown", "stderr": "transport timeout"}

    cancel = tool("cancel", scheduler)
    adjust = tool("adjust_queue", scheduler)
    request = {
        **args, "execute": True, "project_lease_path": lease["lease_path"],
    }
    first = cancel(request)
    assert first["status"] == "cancel_unconfirmed"
    blocked = adjust({**request, "partition": "free"})
    assert blocked["next_action"] == "reconcile"
    assert blocked["scheduler_request_sent"] is False
    assert calls == ["scancel"]


def test_cancel_receipt_survives_worker_exit_before_outcome_write(project, monkeypatch):
    from servers.authorization import authorization_create_project_lease

    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })
    assert lease["status"] == "ok"
    request = {"project_root": args["project_root"], "task_id": args["task_id"], "execute": True}

    def interrupted(*args, **kwargs):
        raise SystemExit(73)

    with monkeypatch.context() as patch:
        patch.setattr(actions, "record_scheduler_outcome", interrupted)
        with pytest.raises(SystemExit):
            tool("cancel", lambda **kw: {"status": "completed"})(request)
    result = tool("reconcile", lambda **kw: {
        "status": "completed",
        "stdout": (f"WORKDIR={args['remote_workdir']}\nACCOUNT_USER=fixture\n"
                   f"ACCOUNT|123|CANCELLED|0:15|fixture|{args['remote_workdir']}\n"),
    })(request)
    assert result["scheduler_action_receipts"]["cancel:123"]["scheduler_accepted"] is True
    assert result["persistence_status"] == "saved"


def test_submit_receipt_survives_worker_exit_before_outcome_write(project, monkeypatch):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = project
    request = {**args, "execute": True}
    save = tasks.save_task_event

    def interrupted(*args, **kwargs):
        if kwargs["action"] == "submit":
            raise SystemExit(73)
        return save(*args, **kwargs)

    @tasks.project_task_call
    def sample_submit(request):
        return {"status": "submitted", "job_id": "123", "scheduler_accepted": True}

    with monkeypatch.context() as patch:
        patch.setattr(tasks, "save_task_event", interrupted)
        with pytest.raises(SystemExit):
            sample_submit(request)

    def accounting(**kwargs):
        assert "sacct -n -P -j 123" in kwargs["remote_command"]
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\nACCOUNT_USER=fixture\n"
            f"ACCOUNT|123|COMPLETED|0:0|fixture|{args['remote_workdir']}\n"
        )}

    assert tool("reconcile", accounting)(request)["persistence_status"] == "saved"
    assert sample_submit(request)["submission_reused"] is True


@pytest.mark.parametrize("timeout", [False, True])
def test_cancel_after_send_cannot_replay_on_write_failure(project, monkeypatch, timeout):
    from servers.authorization import authorization_create_project_lease

    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })
    assert lease["status"] == "ok"
    request = {"project_root": args["project_root"], "task_id": args["task_id"], "execute": True}
    calls = []

    def executor(**kw):
        calls.append(kw)
        if timeout:
            raise TimeoutError
        return {"status": "completed", "stdout": ""}

    def broken(*a, **kw):
        raise ValueError("durable state write integrity failure")

    with monkeypatch.context() as patch:
        patch.setattr(actions, "save_task_event", broken)
        result = tool("cancel", executor)(request)
    assert result["job_id"] == "123"
    assert result["scheduler_accepted"] is (None if timeout else True)
    assert result["persistence_status"] == "failed"
    assert result["next_action"] == "reconcile"
    assert tool("cancel", executor)(request)["retry_permitted"] is False
    assert len(calls) == 1

    def reconcile(**kw):
        assert kw["tool_id"] == "squeue"
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\nACCOUNT_USER=fixture\n"
            f"ACCOUNT|123|CANCELLED|0:15|fixture|{args['remote_workdir']}\n"
        )}

    from chem_compute_ops.project_task_store import latest_task

    recovered = tool("reconcile", reconcile)(request)
    assert recovered["scheduler_terminal_confirmed"] is True
    assert recovered["persistence_status"] == "saved"
    record = latest_task(request)
    assert record["operation_results"]["cancel:123"]["run_id"] == result["run_id"]
    assert record["lifecycle_stage"] == "cancelled"
    from chem_compute_ops.project_task_store import task_directory

    assert not (task_directory(request)[0] / "cancel-123.reservation").exists()
    assert tool("reconcile", reconcile)(request)["persistence_status"] == "saved"
    assert latest_task(request)["event_id"] == record["event_id"]
    assert tool("cancel", executor)(request)["scheduler_request_sent"] is False
    assert len(calls) == 1


@pytest.fixture
def scheduler_action_case(project, monkeypatch):
    from servers.authorization import authorization_create_project_lease

    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    assert authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["cancel"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })["status"] == "ok"
    monkeypatch.setattr(actions, "record_project_execution", lambda event: {
        "status": "ok", "authorization": {"lease_path": "fixture"}, "lease_id": "fixture",
    })
    return args


def test_pending_only_skill_previews_the_exact_job_without_dispatch(scheduler_action_case):
    request = skill_example("chem-real-compute-orchestration", "chem_compute_project_cancel",
                            case="pending_only_preview", reference="workflows.md")
    request.update({k: scheduler_action_case[k] for k in ("project_root", "task_id")})
    preview = tool("cancel", lambda **_: pytest.fail("preview dispatched a request"))(request)
    assert preview["status"] == "planned" and preview["side_effects_executed"] is False
    assert preview["job_id"] == "123"
    assert "--state=PENDING" in preview["remote_command"]


@pytest.mark.parametrize(("action", "marker", "reason"), [
    ("cancel", "JOB_OWNER_OR_WORKDIR_MISMATCH", "job_identity_mismatch"),
    ("cancel", "HISTORICAL_JOB_OWNER_MISMATCH", "historical_job_owner_mismatch"),
    ("cancel", "SCHEDULER_ALLOCATION_UNCONFIRMED", "scheduler_allocation_unconfirmed"),
    ("cancel", "FEDERATED_CANCEL_SCOPE_UNVERIFIED", "federated_cancel_scope_unverified"),
    ("adjust_queue", "JOB_NOT_PENDING_OR_IDENTITY_MISMATCH", "job_not_pending_or_identity_mismatch"),
    ("adjust_queue", "SCHEDULER_ALLOCATION_UNCONFIRMED", "scheduler_allocation_unconfirmed"),
])
def test_completed_scheduler_guard_diagnoses_unsent_action(scheduler_action_case, action, marker, reason):
    request = {**scheduler_action_case, "execute": True}
    if action == "adjust_queue":
        request["partition"] = "free"
    reply = tool(action, lambda **_: {"status": "failed", "exit_code": 65, "stderr": marker + "\n"})(request)
    assert reply["blockers"] == [reason]
    assert reply["scheduler_request_sent"] is reply["scheduler_accepted"] is False


@pytest.mark.parametrize(("action", "only_pending", "receipt"), [
    ("cancel", False, {"status": "completed", "stdout": "SKIPPED_NOT_PENDING\n"}),
    ("cancel", True, {"status": "completed", "stdout": "previous: SKIPPED_NOT_PENDING\n"}),
    ("cancel", True, {"status": "completed", "stdout": "SKIPPED_NOT_PENDING\nother output\n"}),
    ("cancel", False, {"status": "failed", "stderr": "trace: JOB_OWNER_OR_WORKDIR_MISMATCH", "exit_code": 65}),
    ("cancel", False, {"status": "failed", "stderr": "JOB_OWNER_OR_WORKDIR_MISMATCH", "exit_code": 65.0}),
    ("cancel", False, {"status": "failed", "stderr": "JOB_OWNER_OR_WORKDIR_MISMATCH", "exit_code": 255}),
    ("cancel", False, {"status": "failed", "stderr": "SCHEDULER_ALLOCATION_UNCONFIRMED",
                       "exit_code": 65, "stderr_truncated": True}),
    ("adjust_queue", False, {"status": "timeout", "stderr": "HISTORICAL_JOB_OWNER_MISMATCH"}),
    ("adjust_queue", False, {"status": "failed", "stderr": "JOB_NOT_PENDING_OR_IDENTITY_MISMATCH",
                             "exit_code": 65, "timed_out": True}),
    ("adjust_queue", False, {"status": "failed", "stderr": "old: JOB_NOT_PENDING_OR_IDENTITY_MISMATCH"}),
])
def test_ambiguous_scheduler_markers_never_release_an_armed_action(
    scheduler_action_case, action, only_pending, receipt,
):
    attempts = []

    def execute(**options):
        attempts.append(options["tool_id"])
        return receipt

    request = {**scheduler_action_case, "execute": True}
    request.update({"only_pending": only_pending} if action == "cancel" else {"partition": "free"})
    first = tool(action, execute)(request)
    again = tool(action, execute)(request)
    assert len(attempts) == 1, (first, again)
    assert first["status"] == ("cancel_unconfirmed" if action == "cancel" else "queue_update_unconfirmed")
    assert first["scheduler_accepted"] is None and first["side_effects_executed"] is None
    assert again["scheduler_request_sent"] is False and again["next_action"] == "reconcile"


def test_adjustment_after_authority_write_failure(project, monkeypatch):
    from chem_compute_ops import project_task_actions as actions

    _, args, _ = project
    args = seed(args)
    calls = []

    def record(event):
        if event["event"] == "started":
            return {"status": "ok", "authorization": {"lease_path": "fixture"}, "lease_id": "fixture"}
        raise OSError("database unavailable")

    def executor(**kwargs):
        if kwargs["tool_id"] == "scontrol":
            calls.append(kwargs)
            return {"status": "completed"}
        assert "scontrol show job" in kwargs["remote_command"]
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\n123|{args['remote_workdir']}\n"
            "SETTING|123|Partition=free\n"
        )}

    monkeypatch.setattr(actions, "record_project_execution", record)
    request = {"project_root": args["project_root"], "task_id": args["task_id"],
               "execute": True, "partition": "free"}
    update = tool("adjust_queue", executor)
    first = update(request)
    assert first["persistence_status"] == "failed" and first["scheduler_accepted"]
    assert update(request)["retry_permitted"] is False
    assert len(calls) == 1
    del request["partition"]
    result = tool("reconcile", executor)(request)
    receipt = result["scheduler_action_receipts"]["adjust_queue:123"]
    assert receipt["run_id"] == first["run_id"]
    assert receipt["settings_confirmed"] is True
    assert result["persistence_status"] == "saved"


def test_batch_stops_on_accepted_but_unsaved_submission(project):
    _, args, _ = project
    result = tool("batch", None, facade={
        "prepare": lambda _: {"status": "prepared"},
        "submit": lambda _: {"status": "submitted", "job_id": "123", "scheduler_accepted": True,
                             "persistence_status": "failed"},
    })({**args, "failure_policy": "stop", "tasks": [
        {"task_id": key, "remote_workdir": args["remote_root"] + "/" + key} for key in ["Cu", "Ag"]
    ]})
    assert result["status"] == "blocked"
    assert result["progress"]["reconcile_task_ids"] == ["Cu"]
    assert result["progress"]["processed"] == 1
    assert result["progress"]["next_offset"] == 0
    assert result["tasks"][0]["submission"]["job_id"] == "123"


def test_batch_avoids_same_launcher_after_environment_failure(project):
    _, args, _ = project
    tasks = [{"task_id": key, "remote_workdir": args["remote_root"] + "/" + key} for key in ("Cu", "Ag", "Sn")]
    tasks[2]["module"] = "different/module"
    calls = []

    def submit(values):
        calls.append(values["task_id"])
        if values["task_id"] == "Cu":
            return {"status": "failed", "job_id": "101", "failure_diagnosis": {
                "job_id": "101", "failure_domain": "cluster_environment",
                "observations": [{"code": "vasp_dynamic_library_missing"}],
            }}
        return {"status": "submitted", "job_id": "103"}

    batch = tool("batch", None, facade={"prepare": lambda _: {"status": "prepared"}, "submit": submit})
    result = batch({**args, "execute": True, "tasks": tasks})
    assert calls == ["Cu", "Sn"]
    assert result["status"] == "partial"
    assert result["tasks"][1]["environment_failure_task_id"] == "Cu"
    assert result["tasks"][1]["submission_attempted"] is False


@pytest.mark.parametrize("dependency", [None, "afterok:101"])
def test_process_exit_during_nested_batch_reconciles_then_resumes(project, tmp_path, dependency):
    from chem_compute_ops.project_task_store import latest_task, project_task_call

    _, args, _ = project
    rows = []
    for key in ("Cu", "Ag", "Sn"):
        local = Path(args["project_root"]) / "03_计算" / "cases" / key / "01_NO3"
        local.mkdir(parents=True)
        (local / "INCAR").write_text("NSW = 30\n")
        rows.append({"task_id": key, "remote_workdir": args["remote_root"] + "/" + key + "/01_NO3",
                     "local_bundle_dir": str(local)})
    if dependency:
        rows[-1].update(scheduler_dependency=dependency, target=args["target"])
    rows[1].update(engine="orca", target="site-b")
    rows[2].setdefault("target", "site-c")
    rows[2]["engine"] = "gaussian"
    request = {**args, "execute": True, "tasks": rows, "failure_policy": "stop", "background_monitor": False}
    repo = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(repo / "tools/mcp"), *(str(src) for src in sorted((repo / "packages").glob("*/src"))),
        env.get("PYTHONPATH", ""),
    ])
    child = subprocess.run([sys.executable, "-c", """
import json, os, sys
from chem_compute_ops.project_task_store import project_task_call
from project_vasp import _ProjectVaspActions

@project_task_call
def mock_submit(values):
    key = values["task_id"]
    print("dispatched", key, values["engine"], values["target"], flush=True)
    if key == "Ag":
        os._exit(73)
    return {"status": "submitted", "job_id": "101"}

handler = _ProjectVaspActions(None, facade={"prepare": lambda _: {"status": "prepared"}, "submit": mock_submit})
print(handler.batch(json.load(sys.stdin)))
"""], input=json.dumps(request), cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert child.returncode == 73, (child.stdout, child.stderr)
    assert child.stdout.splitlines() == ["dispatched Cu vasp test-cluster", "dispatched Ag orca site-b"]
    assert latest_task({**args, "task_id": "Cu"})["job_ids"] == ["101"]
    assert latest_task({**args, "task_id": "Ag"})["submission_uncertain"]
    assert latest_task({**args, "task_id": "Sn"}) is None
    calls = []

    @project_task_call
    def mock_submit(values):
        calls.append(values["task_id"])
        assert values.get("scheduler_dependency") == dependency
        assert values["engine"] == "gaussian" and values["target"] == rows[2]["target"]
        return {"status": "submitted", "job_id": "103"}

    batch = tool("batch", None, facade={"prepare": lambda _: {"status": "prepared"}, "submit": mock_submit})
    blocked = batch(request)
    assert blocked["progress"]["reconcile_task_ids"] == ["Ag"], blocked
    assert blocked["progress"]["reused_task_ids"] == ["Cu"]
    assert calls == []
    path = rows[1]["remote_workdir"]
    def reconcile(**request):
        assert request["target"] == "site-b"
        return {"status": "completed", "stdout": f"WORKDIR={path}\nLOCK_JOB=102\n102|{path}\n"}

    receipt = tool("reconcile", reconcile)({"project_root": args["project_root"], "task_id": "Ag", "execute": True})
    assert receipt["job_ids"] == ["102"]
    resumed = batch(request)
    assert resumed["status"] == "completed", resumed
    assert resumed["progress"]["reused_task_ids"] == ["Cu", "Ag"]
    assert calls == ["Sn"]
    assert latest_task({**args, "task_id": "Sn"})["context"].get("scheduler_dependency") == dependency
    (Path(rows[1]["local_bundle_dir"]) / "INCAR").write_text("NSW = 99\n")
    assert batch(request)["status"] == "blocked"
    assert calls == ["Sn"]


def test_nested_bundle_only_for_existing_inputs(project):
    from chem_compute_ops.project_layout import bind_project_paths

    _, args, _ = project
    path = Path(args["project_root"]) / "03_计算/NO3RR221_20261215/Cu_FCC111/01_NO3"
    args = {**args, "local_bundle_dir": str(path),
            "remote_workdir": args["remote_root"] + "/Cu_FCC111/01_NO3"}
    args.pop("workdir", None)
    with pytest.raises(ValueError):
        bind_project_paths(args, action="submit", persist=False)
    path.mkdir(parents=True)
    assert bind_project_paths(args, action="submit", persist=False)["workdir"] == str(path)
    assert not list(path.iterdir())
    with pytest.raises(ValueError):
        bind_project_paths({**args, "local_bundle_dir": None, "workdir": str(path)},
                           action="prepare", persist=False)
    assert bind_project_paths(args, action="prepare")["workdir"] == str(path)
    assert bind_project_paths(args, action="submit")["workdir"] == str(path)


def test_submit_timeout_retains_reservation(project):
    from chem_compute_ops.project_task_tracking import project_task_call

    _, args, _ = project
    calls = []

    @project_task_call
    def test_submit(request):
        calls.append(request)
        raise ConnectionError

    for _ in range(2):
        result = test_submit({**args, "execute": True})
        assert result["next_action"] == "reconcile", result
        assert result["retry_permitted"] is False
    assert len(calls) == 1


def test_submit_intent_database_failure_does_not_reserve_unsent_job(project, monkeypatch):
    from chem_compute_ops.project_task_tracking import project_task_call

    from chem_compute_ops import project_task_store

    _, args, _ = project
    calls = []

    @project_task_call
    def sample_submit(request):
        calls.append(request)
        return {"status": "submitted", "job_id": "123", "scheduler_accepted": True}

    def broken(*a, **kw):
        raise OSError("database unavailable before dispatch")

    with monkeypatch.context() as patch:
        patch.setattr(project_task_store, "save_task_event", broken)
        result = sample_submit({**args, "execute": True})
        assert result["execution_performed"] is False and not calls
    assert sample_submit({**args, "execute": True})["job_id"] == "123"
    assert len(calls) == 1


@pytest.mark.parametrize("probe", ["active", "accounting"])
def test_submit_receipt_survives_final_database_failure(project, monkeypatch, probe):
    from chem_compute_ops.project_task_tracking import project_task_call

    from chem_compute_ops import project_task_store

    _, args, _ = project
    calls = []
    save = project_task_store.save_task_event

    def fail_final(*args, **kwargs):
        if kwargs["action"] == "submit":
            raise ValueError("durable state write integrity failure")
        return save(*args, **kwargs)

    @project_task_call
    def sample_submit(request):
        calls.append(request)
        return {"status": "submitted", "job_id": "123", "scheduler_accepted": True}

    with monkeypatch.context() as patch:
        patch.setattr(project_task_store, "save_task_event", fail_final)
        first = sample_submit({**args, "execute": True})
    assert first["scheduler_accepted"] is True and first["job_id"] == "123"
    assert first["persistence_status"] == "failed"
    from mcp_results import _compact_project_receipt

    compact = _compact_project_receipt({**first, "task_id": args["task_id"], "action": "submit",
                                      "contract_version": "chem.mcp.project-facade.v1", "execution_mode": "assist"})
    assert compact["next_action"] == "reconcile" and compact["job_id"] == "123"
    assert sample_submit({**args, "execute": True})["next_action"] == "reconcile"

    def reconcile(**kw):
        assert kw["tool_id"] == "squeue"
        if probe == "accounting":
            assert "sacct -n -P -j 123" in kw["remote_command"]
            return {"status": "completed", "stdout": (
                f"WORKDIR={args['remote_workdir']}\nACCOUNT_USER=fixture\n"
                f"ACCOUNT|123|COMPLETED|0:0|fixture|{args['remote_workdir']}\n"
            )}
        return {"status": "completed", "stdout": (
            f"WORKDIR={args['remote_workdir']}\nLOCK_JOB=123\n123|{args['remote_workdir']}\n"
        )}

    if probe == "accounting":
        def different_owner(**kwargs):
            return {"status": "completed", "stdout": reconcile(**kwargs)["stdout"].replace("|fixture|", "|other|")}

        assert tool("reconcile", different_owner)({**args, "execute": True})["submission_uncertain"]
        assert not project_task_store.latest_task(args)["job_ids"]
    assert tool("reconcile", reconcile)({**args, "execute": True})["persistence_status"] == "saved"
    assert project_task_store.latest_task(args)["job_ids"] == ["123"]
    assert project_task_store.latest_task(args)["scheduler_terminal_confirmed"] == (probe == "accounting")
    assert sample_submit({**args, "execute": True})["submission_reused"] is True
    assert len(calls) == 1


def _adopt_twice(args, rows):
    # Replay scheduler and checksum observations. No remote or production writes.
    from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore

    remaining = iter(rows)
    calls = []

    def executor(**kwargs):
        assert kwargs["tool_id"] == "squeue"
        row = next(remaining)
        directory = row["remote_workdir"]
        calls.append(row["job_id"])
        return {"status": "completed", "stdout": (
            f"OWNER=fixture\nWORKDIR={directory}\nSCHEDULER_WORKDIR={directory}\n"
            f"SOURCE=squeue\n{row['job_id']}|fixture|{directory}|PENDING\n"
            + "".join(f"INPUT|{name}|{digest}\n" for name, digest in row["input_hashes"].items())
        )}

    batch = tool("batch", executor)
    request = {**args, "tasks": rows, "execute": True, "submission_mode": "adopt"}

    def replay(expected):
        offset = 0
        events = []
        while offset is not None:
            result = batch({**request, "offset": offset})
            page = result["tasks"]
            end = offset + len(page)
            assert offset < end <= len(rows)
            assert result["status"] == ("completed" if end == len(rows) else "partial")
            for item, row in zip(page, rows[offset:end], strict=True):
                assert item["status"] == expected
                receipt = item["adoption"]
                assert item["task_id"] == row["task_id"] and receipt["job_id"] == row["job_id"]
                if expected == "adopted":
                    events.append(receipt["task_record_ref"].rsplit("/", 1)[-1])
                else:
                    assert receipt["reused"] and not receipt["side_effects_executed"]
                    events.append(receipt["event_id"])
            offset = result["progress"]["next_offset"]
            assert offset == (end if end < len(rows) else None)
        assert len(events) == len(rows)
        return events

    first = replay("adopted")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SqliteDurableStateStore, "compare_and_set",
                      lambda *a, **kw: pytest.fail("second adoption wrote to task authority"))
        assert replay("already_adopted") == first
    assert calls == [row["job_id"] for row in rows]
    assert batch({**request, "submission_mode": "independent"})["status"] == "blocked"
    rows[0]["input_hashes"]["INCAR"] = "f" * 64
    assert batch({**request, "limit": 1})["tasks"][0]["status"] == "blocked"


@pytest.mark.parametrize("fault", [{"timed_out": True}, {"exit_code": 1}, {"exit_code": False},
                                   {"stderr_truncated": True}, {"failure_class": "ssh_transport"},
                                   {"blockers": ["probe_failed"]}, None])
def test_adoption_requires_complete_unambiguous_receipt(project, fault):
    _, args, _ = project
    path = args["remote_workdir"]
    data = f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|PENDING\n"
    reply = None if fault is None else {"status": "completed", "stdout": data, **fault}
    result = tool("adopt", lambda **kw: reply)({**args, "job_id": "123", "execute": True})
    assert result["status"] == "blocked" and not result.get("task_record_ref")


@pytest.mark.parametrize("damage", ["short", "duplicate", "reordered", "state", "conflicting_metadata"])
def test_adoption_rejects_incomplete_accounting_schema_before_registration(project, damage):
    _, args, _ = project
    path = args["remote_workdir"]
    cols = ["JobID%64", "User%128", "WorkDir%4096", "State%32", "ExitCode", "Submit%32", "Cluster"]
    fields = ["123", "me", path, "COMPLETED", "0:0", "2026-03-01T09:00:00", "alpha"]
    if damage == "short":
        cols, fields = cols[:3], fields[:3]
    elif damage == "reordered":
        cols[3], cols[4] = cols[4], cols[3]
    elif damage == "state":
        fields[3] = " "
    elif damage == "conflicting_metadata":
        cols.append("Cluster")
        fields.append("beta")
    header = f"ACCOUNT_FIELDS={','.join(cols)}\n"
    reply = {"status": "completed", "stdout": (
        header * (2 if damage == "duplicate" else 1)
        + f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=sacct\n" + "|".join(fields)
    )}
    result = tool("adopt", lambda **kw: reply)({**args, "job_id": "123", "execute": True})
    assert result["status"] == "blocked" and not result.get("task_record_ref")


@pytest.mark.parametrize("state,stage,action", [
    ("PENDING", "submitted", "monitor"), ("RUNNING", "running", "monitor"),
    ("COMPLETED", "completed", "collect"), ("FAILED", "failed", "review"),
    ("CANCELLED by 1000", "cancelled", "review"), ("TIMEOUT", "timeout", "review"),
])
def test_adoption_stage_matches_verified_allocation(project, state, stage, action):
    from chem_compute_ops.project_task_store import latest_task, task_recovery_card
    from chem_compute_ops.workbench_service import _task_overview_row

    _, args, _ = project
    path = args["remote_workdir"]
    data = (f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=sacct\n"
            f"123|me|{path}|{state}|0:0|2026-03-01T09:00:00")
    adopt = tool("adopt", lambda **kw: {"status": "completed", "stdout": data})
    assert adopt(dict(args, job_id="123", execute=True))["status"] == "adopted"
    record = latest_task(args)
    assert record["lifecycle_stage"] == stage
    assert task_recovery_card(record)["next_action"] == action
    assert not record["scientific_qualification_passed"]
    overview = _task_overview_row({"record": record}, "", 30)
    assert overview["scheduler"]["state"] == state
    assert overview["scheduler"]["exit_code"] == "0:0"
    assert overview["observed_at"] and not overview["stale"]


def test_repeated_adoption_refreshes_only_after_live_identity_check(project):
    from chem_compute_ops.project_task_store import latest_task

    _, args, _ = project
    path = args["remote_workdir"]
    stamp = "2026-03-01T09:00:00"
    observed = {"status": "completed", "stdout": (
        f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|PENDING|{stamp}"
    )}
    adopt = tool("adopt", lambda **kw: observed)
    request = dict(args, job_id="123", execute=True)
    assert adopt(request)["status"] == "adopted"
    observed["stdout"] = observed["stdout"].replace("squeue", "sacct").replace("PENDING", "COMPLETED|0:0")
    assert not adopt(request)["live_state_verified"]
    assert latest_task(args)["lifecycle_stage"] == "submitted"
    checked = dict(request, expected_job_identity={"submit_time": stamp})
    assert adopt(checked)["status"] == "already_adopted"
    completed = latest_task(args)
    assert completed["lifecycle_stage"] == "completed"
    assert completed["last_observation"]["scheduler_states"] == ["COMPLETED"]
    assert adopt(checked)["event_id"] == completed["event_id"]
    assert latest_task(args)["event_id"] == completed["event_id"]
    observed["stdout"] = observed["stdout"].replace("COMPLETED", "FAILED")
    conflict = adopt(checked)
    assert conflict["status"] == "blocked" and conflict["next_action"] == "reconcile"
    assert latest_task(args)["event_id"] == completed["event_id"]


def test_adoption_clock_reuses_utc_for_native_submission(project):
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    path = args["remote_workdir"]
    stamp = "2026-03-01T09:00:00"
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123", "scheduler_identity": {
            "job_id": "123", "submit_time_clock": "UTC", "submit_time": stamp, "owner": "me",
        },
    })

    def probe(**values):
        seen = stamp if "TZ=UTC" in values["remote_command"] else "2026-03-01T17:00:00"
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|RUNNING|{seen}"
        )}

    result = tool("adopt", probe)(dict(args, job_id="123", execute=True, expected_job_identity={"submit_time": stamp}))
    assert result["status"] == "already_adopted", result
    assert result["job_identity"]["submit_time_clock"] == "UTC"


def test_invalid_submit_calendar_is_not_allocation_evidence(project):
    _, args, _ = project
    path = args["remote_workdir"]
    stamp = "2026-02-30T10:00:00"
    data = f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|RUNNING|{stamp}"
    adopt = tool("adopt", lambda **kw: {"status": "completed", "stdout": data})
    result = adopt(dict(args, job_id="123", execute=True, expected_job_identity={"submit_time": stamp}))
    assert result["status"] == "blocked" and "task_record_ref" not in result
    assert adopt(dict(args, job_id="123", execute=True))["status"] == "blocked"


def test_adoption_does_not_advance_completed_job_with_failed_exit(project):
    _, args, _ = project
    path = args["remote_workdir"]
    data = f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=sacct\n123|me|{path}|COMPLETED|1:0"
    adopt = tool("adopt", lambda **kw: {"status": "completed", "stdout": data})
    result = adopt(dict(args, job_id="123", execute=True))
    assert result["status"] == "blocked" and result["next_action"] == "reconcile"
    assert result["scheduler_exit_code"] == "1:0" and "task_record_ref" not in result


def test_reused_job_number_must_match_supplied_receipt(project):
    _, args, _ = project
    path = args["remote_workdir"]
    stamp = "2026-03-01T09:00:00"
    data = f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|PENDING|"
    observed = {"status": "completed", "stdout": data + stamp}
    adopt = tool("adopt", lambda **kw: observed)
    request = {**args, "job_id": "123", "execute": True, "expected_job_identity": {"submit_time": stamp}}
    for wrong in ({"owner": "other"}, {"submit_time": "2025-03-01T09:00:00"}, {"sluid": "old"}):
        result = adopt({**request, "expected_job_identity": wrong})
        assert result["status"] == "blocked"
        assert result["identity_conflicts"] == list(wrong)
    assert adopt(request)["status"] == "adopted"
    observed["stdout"] = data + "2026-03-02T09:00:00"
    assert adopt(request)["status"] == "blocked"
    assert adopt({**request, "expected_job_identity": {"owner": "me"}})["status"] == "blocked"
    observed["stdout"] = data + stamp
    assert adopt(request)["status"] == "already_adopted"


def test_new_recovery_lease_supersedes_preparation_scope_without_rewriting_history(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event, task_recovery_card
    from servers.authorization import authorization_create_project_lease

    _, args, _ = project
    stamp = "2026-03-01T09:00:00"
    path = args["remote_workdir"]
    old = "lease.initial"
    save_task_event(args, action="prepare", result={
        "status": "prepared", "preparation_plan": {"lease_id": old},
    })
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123",
        "scheduler_identity": {"job_id": "123", "submit_time": stamp, "owner": "me"},
    })
    assert task_recovery_card(latest_task(args))["authorization_scope"]["lease_id"] == old
    data = f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=sacct\n123|me|{path}|COMPLETED|0:0|{stamp}"
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["collect"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00", "ttl_seconds": 600,
    })
    result = tool("adopt", lambda **kw: {"status": "completed", "stdout": data})({
        **args, "job_id": "123", "execute": True, "inherit_lease_for": "collect",
        "project_lease_path": lease["lease_path"],
    })
    assert result["status"] == "adopted", result
    record = latest_task(args)
    assert record["preparation_plan"]["lease_id"] == old
    assert record["context"]["lease_id"] == result["lease_id"] != old
    card = task_recovery_card(record)
    assert card["authorization_scope"]["lease_id"] == result["lease_id"]
    assert card["history_is_authorization"] is False
    record["context"].pop("lease_id")
    assert "lease_id" not in task_recovery_card(record)["authorization_scope"]


def test_adoption_remembers_only_explicit_checked_lease_and_revalidates(project):
    from chem_compute_ops.project_task_store import hydrate_task
    from servers.authorization import (
        authorization_create_project_lease,
        authorization_revoke_project_lease,
    )

    _, args, _ = project
    path = args["remote_workdir"]
    data = f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|RUNNING|2026-04-01T09:30:11"
    adopt = tool("adopt", lambda **kw: {"status": "completed", "stdout": data})
    lease = authorization_create_project_lease({
        **args, "engines": ["vasp"], "allowed_operations": ["collect"],
        "resource_budget": "nodes<=1; ntasks<=2", "walltime_budget": "00:02:00",
        "ttl_seconds": 600,
    })
    request = {**args, "job_id": "123", "execute": True, "inherit_lease_for": "collect"}
    assert adopt(request)["blockers"] == ["explicit_project_lease_required"]
    request["project_lease_path"] = lease["lease_path"]
    assert adopt({**request, "inherit_lease_for": "cancel"})["status"] == "blocked"
    assert hydrate_task(args)[1] is None
    result = adopt(request)
    assert result["status"] == "adopted", result
    assert result["history_is_authorization"] is False
    assert adopt(request)["status"] == "already_adopted"
    restored, _ = hydrate_task({"project_root": args["project_root"], "task_id": args["task_id"]})
    assert restored["lease_id"] == result["lease_id"] and restored["project_lease_path"] == lease["lease_path"]
    assert "project_lease_path" not in hydrate_task({**args, "lease_id": "other"})[0]
    assert "lease_id" not in hydrate_task({**args, "project_lease_path": "/other"})[0]
    authorization_revoke_project_lease({**args, "lease_path": lease["lease_path"], "reason": "test"})
    assert "project_lease_revoked" in adopt(request)["blockers"]


@pytest.mark.parametrize("uncertain", [True, False])
def test_adoption_race_rechecks_confirmation_before_reuse(project, monkeypatch, uncertain):
    import project_vasp

    _, args, _ = project
    path = args["remote_workdir"]
    save = project_vasp.save_task_event

    def concurrent_record(arguments, *, action, result):
        save(arguments, action=action, result={**result, "submission_uncertain": uncertain})
        raise ValueError("task_record_already_exists")

    monkeypatch.setattr(project_vasp, "save_task_event", concurrent_record)
    adopt = tool("adopt", lambda **_: {"status": "completed", "stdout": (
        f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|PENDING\n"
    )})
    request = {**args, "job_id": "123", "execute": True}
    for _ in range(2):
        receipt = adopt(request)
        if uncertain:
            assert receipt["status"] == "blocked" and receipt["next_action"] == "reconcile"
            assert not receipt.get("reused")
        else:
            assert receipt["status"] == "already_adopted" and receipt["reused"]


def test_adoption_write_failure_preserves_verified_job(project, monkeypatch):
    import project_vasp

    _, args, _ = project
    request = {**args, "job_id": "123", "execute": True}
    path = args["remote_workdir"]

    def executor(**kwargs):
        assert kwargs["tool_id"] == "squeue"
        return {"status": "completed", "stdout": (
            f"OWNER=me\nWORKDIR={path}\nSCHEDULER_WORKDIR={path}\nSOURCE=squeue\n123|me|{path}|PENDING\n"
        )}

    def broken(*args, **kwargs):
        raise ValueError("durable state write integrity failure")

    adopt = tool("adopt", executor)
    with monkeypatch.context() as patch:
        patch.setattr(project_vasp, "save_task_event", broken)
        failed = adopt(request)
    assert failed["status"] == "blocked" and failed["job_id"] == "123"
    assert failed["persistence_status"] == "failed" and failed["scheduler_state"] == "PENDING"
    assert adopt(request)["status"] == "adopted"
    assert adopt(request)["status"] == "already_adopted"


def test_monitor_recovery_checks_bound_task_identity(project, monkeypatch):
    import project_background as background
    import project_monitor_control as control
    from chem_compute_ops.project_task_store import latest_task, save_task_event, task_recovery_card

    _, args, _ = project
    args = seed(args)
    ref = save_task_event(args, action="monitor_registered", result={
        "status": "submitted", "job_id": "123",
        "background_monitor": {"status": "registered", "monitor_id": "monitor.recover"},
    })
    card = task_recovery_card(latest_task(args))
    request = card["monitor_recovery"]["arguments"]
    assert request == {"action": "recover", "project_root": args["project_root"], "monitor_id": "monitor.recover"}
    directory = control._monitor_directory(request, request["monitor_id"])
    directory.mkdir(parents=True)
    state = {"schema_version": background.MONITOR_SCHEMA, "monitor_id": request["monitor_id"],
             "status": "monitoring", "project_root": args["project_root"],
             "settings": {"job_ids": ["222"], "task_refs": [ref], "submission_followup": True,
                          "target": args["target"], "workdirs": [args["remote_workdir"]],
                          "remote_root": args["remote_root"]}}
    background._atomic_json(directory / "state.json", state)
    monkeypatch.setattr(control, "_worker_is_alive", lambda _: False)
    monkeypatch.setattr(control, "_spawn_worker", lambda _: 4243)
    assert control.background_monitor_control(request)["reason"] == "monitor_task_identity_mismatch"
    state["settings"]["job_ids"] = ["123"]
    background._atomic_json(directory / "state.json", state)
    assert control.background_monitor_control(request)["status"] == "recovered"


def test_repeated_adoption(project):
    _, args, _ = project
    rows = [{"task_id": f"case_{i}", "job_id": str(i + 1),
             "remote_workdir": args["remote_root"] + f"/metal_{i}/01_NO3",
             "input_hashes": {k: "b" * 64 for k in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}}
            for i in range(8)]
    _adopt_twice(args, rows)


def test_adoption_reconciles_prepared_task_with_partial_input_identity(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    _, args, _ = project
    hashes = {name: "b" * 64 for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR")}
    save_task_event(args, action="submit_intent", result={
        "status": "started", "submission_uncertain": True,
        "input_identity": {k: {"sha256": v} for k, v in hashes.items() if k != "POTCAR"},
    })
    _adopt_twice(args, [{"task_id": args["task_id"], "job_id": "123",
                         "remote_workdir": args["remote_workdir"], "input_hashes": hashes}])
    record = latest_task(args)
    assert record["job_ids"] == ["123"] and not record["submission_uncertain"]
    assert record["historical_job"]["owner"] == "fixture"
    assert record["input_identity"]["POTCAR"]["content_redacted"]


@pytest.mark.skipif(not os.getenv("CHEM_JOBSUB_EVENTS"), reason="optional native jobsub receipts")
def test_historical_jobsub_receipts(project, monkeypatch):
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    _, args, _ = project
    # A receipt-only replay must not open licensed potential files. Keep the
    # original byte-for-byte comparison for full, authorized archive replays.
    potcar_source = os.getenv("CHEM_JOBSUB_POTCAR_SOURCE", "file")
    assert potcar_source in {"file", "manifest"}
    base = Path(os.environ["CHEM_JOBSUB_BENCHMARK"])
    with Path(os.environ["CHEM_JOBSUB_EVENTS"]).open() as stream:
        completed = [row for row in map(json.loads, stream)
                     if row["action"] == "jobsub_submit" and row["event"] == "completed"]
    cases = json.loads((base / "dft_input_selection.json").read_text())["cases"]
    observed = json.loads((base / "progress_readonly_20261208.json").read_text())["rows"]
    jobs = {row["task_path"]: row for row in completed}
    checks = {row["job_id"]: row for row in observed}
    assert len(completed) == len(jobs) == len(observed) == len(checks) == len(cases) == 8
    assert {row["job_id"] for row in completed} == set(checks)
    assert {case["remote_workdir"] for case in cases} == set(jobs)
    assert len({case["task_id"] for case in cases}) == len(cases)
    rows = []
    root = base.parents[1].resolve() / "03_计算"
    potential_digests = {}
    for case in cases:
        record = jobs[case["remote_workdir"]]
        observation = checks[record["job_id"]]
        assert record["status"] == "submitted" and observation["workdir"] == record["task_path"]
        assert observation["label"] == case["label"]
        directory = Path(case["local_bundle_dir"])
        hashes = case["input_hashes"]
        mapping = json.dumps(case["potential_mapping"], sort_keys=True)
        assert potential_digests.setdefault(mapping, hashes["POTCAR"]) == hashes["POTCAR"]
        for name in ("INCAR", "KPOINTS", "POSCAR", "POTCAR"):
            assert re.fullmatch("[a-f0-9]{64}", hashes[name])
            if name != "POTCAR" or potcar_source == "file":
                path = directory / name
                assert path.is_relative_to(root) and path.resolve(strict=True) == path
                with path.open("rb") as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == hashes[name]
            if name in observation["files"]:
                assert observation["files"][name]["sha256"] == hashes[name]
        rows.append({"task_id": case["task_id"], "target": record["target"], "job_id": record["job_id"],
                     "remote_workdir": record["task_path"], "input_hashes": hashes})
    assert len(potential_digests) == len(set(potential_digests.values())) == 2
    remote_root = str(PurePosixPath(rows[0]["remote_workdir"]).parents[1])
    _adopt_twice({**args, "remote_root": remote_root}, rows)


@pytest.mark.skipif(not os.getenv("CHEM_RECEIPT_REPLAY"), reason="optional historical receipt files")
def test_historical_receipts(project, monkeypatch):
    from chem_compute_ops.project_layout import bind_project_paths

    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    _, args, _ = project
    base = Path(os.environ["CHEM_RECEIPT_REPLAY"])
    inputs = Path(os.environ["CHEM_RECEIPT_INPUTS"])
    manifest = json.loads((base / "verify.json").read_text())
    with (base / "slurm_check.tsv").open() as stream:
        snapshot = list(csv.DictReader(stream, delimiter="\t"))
        jobs = {row["job_id"]: row for row in snapshot}
    with (base / "sbatch_receipts.tsv").open() as stream:
        receipts = list(csv.DictReader(stream, delimiter="\t"))
    assert len(receipts) == len(snapshot) == len(jobs) == 1079
    assert {row["job_id"] for row in receipts} == set(jobs)
    assert len(manifest) == 1162
    assert inputs.resolve(strict=True) == inputs
    for case in manifest:
        for name in ("INCAR", "KPOINTS", "POSCAR"):
            path = inputs / case / name
            assert path.is_relative_to(inputs) and path.resolve(strict=True) == path
    assert {r["workdir"] for r in receipts} == {k for k in manifest if not k.endswith("/00_clean")}
    clean = {path for path in manifest if path.endswith("/00_clean")}
    assert len(clean) == 83
    assert {receipt["workdir"].split("/")[0] + "/00_clean" for receipt in receipts} == clean
    for case in clean:
        for name in ("INCAR", "KPOINTS", "POSCAR"):
            assert hashlib.sha256((inputs / case / name).read_bytes()).hexdigest() == manifest[case][name]
    root = str(PurePosixPath(jobs[receipts[0]["job_id"]]["workdir"]).parents[1])
    rows = []
    for receipt in receipts:
        case, job = receipt["workdir"], receipt["job_id"]
        assert jobs[job]["workdir"] == f"{root}/{case}"
        assert jobs[job]["state"] == "PENDING" and not jobs[job]["dependency"]
        for name in ("INCAR", "KPOINTS", "POSCAR"):
            assert hashlib.sha256((inputs / case / name).read_bytes()).hexdigest() == manifest[case][name]
        row = {"task_id": case.replace("/", "-"), "job_id": job, "remote_workdir": jobs[job]["workdir"],
               "input_hashes": {k: manifest[case][k] for k in ("INCAR", "KPOINTS", "POSCAR", "POTCAR")}}
        bound = bind_project_paths({**row, "project_root": str(inputs.parents[1]), "remote_root": root,
                                    "local_bundle_dir": str(inputs / case)}, action="submit",
                                   persist=False, read_authority=False)
        assert bound["workdir"] == str(inputs / case)
        rows.append(row)
    _adopt_twice({**args, "remote_root": root}, rows)


def test_public_nested_bundle_preview_and_adoption(project, monkeypatch, tmp_path):
    from _mcp_router_helpers import load_mcp_module

    server, base, evidence = project
    root = Path(base["project_root"])
    local = root / "03_计算/series/Cu111/01_clean"
    remote_root = tmp_path / "cluster"
    remote = remote_root / "Cu111/01_clean"
    source = {"POSCAR": "Cu\n1\n3 0 0\n0 3 0\n0 0 18\nCu\n1\nDirect\n0 0 0.5\n",
              "INCAR": "NSW = 0\nENCUT = 400\n", "KPOINTS": "Grid\n0\nGamma\n1 1 1\n0 0 0\n",
              "POTCAR": "fixture identity only; no pseudopotential data\n"}
    for directory in (local, remote):
        directory.mkdir(parents=True)
        for name, value in source.items():
            (directory / name).write_text(value)
    hashes = {name: hashlib.sha256((local / name).read_bytes()).hexdigest() for name in source}
    calls = []
    scheduled_directory = remote
    change_during_probe = False

    def scheduler(**request):
        assert request["tool_id"] == "squeue" and request["side_effect_level"] == "P3_remote_probe"
        calls.append(request["tool_id"])
        command = shlex.split(request["remote_command"])[2]
        assert "sbatch" not in command and "scancel" not in command
        fixture = 'squeue() { printf "431|%s|%s|RUNNING|2030-05-11T00:00:00\\n" "$(id -un)" "$FIXTURE"; }\nsacct() { exit 99; }\n'
        result = subprocess.run(["bash", "-c", fixture + command], env=dict(os.environ, FIXTURE=str(scheduled_directory)),
                                capture_output=True, text=True, check=True)
        if change_during_probe:
            (local / "INCAR").write_text("NSW = 20\n")
        return {"status": "completed", "stdout": result.stdout}

    monkeypatch.setattr(load_mcp_module("mcp_router_catalog"), "run_remote_process", scheduler)
    tools = server.build_tools("compute")
    common = dict(project_root=str(root), target=base["target"], remote_root=str(remote_root), engine="vasp")
    row = dict(task_id="cu111", local_bundle_dir=str(local), remote_workdir=str(remote), task_family="static")
    existing = dict(row, job_id="431", input_hashes=hashes)

    def invoke(mode, task, execute=False):
        result = server.invoke_mcp_tool("compute", "chem_compute_project_batch", tools,
            dict(common, submission_mode=mode, tasks=[task], execute=execute), execution_mode="assist")
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    def tree():
        return {p: p.read_bytes() if p.is_file() else None for folder in (root, remote_root, evidence)
                for p in folder.rglob("*")}

    before = tree()
    preview = invoke("independent", row)
    assert preview["tasks"][0]["preparation"]["workdir"] == str(local)
    assert preview["tasks"][0]["preparation"]["status"] == "planned"
    assert preview["tasks"][0]["submission"]["execution_performed"] is False
    assert not calls and tree() == before, set(tree()) ^ set(before)
    assert invoke("adopt", existing)["tasks"][0]["status"] == "planned"
    assert not calls and tree() == before, set(tree()) ^ set(before)
    (local / "INCAR").write_text("NSW = 10\n")
    bad = invoke("adopt", existing, True)
    assert bad["tasks"][0]["status"] == "blocked" and not calls
    rejected = bad["tasks"][0]["adoption"]
    assert rejected["input_identity_mismatches"][0]["field"] == "INCAR"
    assert rejected["blockers"] == ["adoption_local_input_identity_mismatch"]
    (local / "INCAR").write_text(source["INCAR"])
    (remote / "POSCAR").write_text("different geometry")
    mismatch = invoke("adopt", existing, True)["tasks"][0]["adoption"]
    assert mismatch["status"] == "blocked" and mismatch["input_identity_mismatches"][0]["field"] == "POSCAR"
    (remote / "POSCAR").write_text(source["POSCAR"])
    scheduled_directory = remote.parent
    wrong_path = invoke("adopt", existing, True)["tasks"][0]["adoption"]
    assert wrong_path["blockers"] == ["job_owner_or_workdir_not_verified"]
    scheduled_directory = remote
    change_during_probe = True
    changed = invoke("adopt", existing, True)["tasks"][0]["adoption"]
    assert changed["blockers"] == ["adoption_local_input_identity_mismatch"]
    change_during_probe = False
    (local / "INCAR").write_text(source["INCAR"])
    adopted = invoke("adopt", existing, True)["tasks"][0]["adoption"]
    assert adopted["status"] == "adopted" and adopted["scheduler_state"] == "RUNNING"
    assert adopted["input_identity"]["POTCAR"]["content_redacted"] is True
    assert not adopted.get("scientific_qualification_passed")
    assert invoke("adopt", existing, True)["tasks"][0]["status"] == "already_adopted"
    assert calls == ["squeue"] * 4

    # Reopen a repacked local bundle. Its depth is not a scheduler identity.
    moved = root / "03_计算/repacked/clean"
    moved.parent.mkdir()
    local.rename(moved)
    repacked = dict(existing, local_bundle_dir=str(moved))
    tools = server.build_tools("compute")
    before = tree()
    reused = invoke("adopt", repacked, True)["tasks"][0]["adoption"]
    assert reused["status"] == "already_adopted" and reused["job_id"] == "431"
    assert not reused["live_state_verified"]
    for override, fields in [
        ({"remote_workdir": str(remote.parent)}, ["remote_workdir", "scheduler_workdir"]),
        ({"job_id": "432"}, ["job_id"]),
    ]:
        conflict = invoke("adopt", dict(repacked, **override), True)
        assert conflict["progress"]["incomplete_task_ids"] == ["cu111"]
        blocked = conflict["tasks"][0]
        assert blocked["blockers"] == ["task_record_already_exists"]
        assert blocked["adoption"]["task_identity_mismatches"] == fields
    assert calls == ["squeue"] * 4 and tree() == before

    # This fixture has one explicitly known first dispatch. A replay isn't another one.
    sent = dict(system_id="cu111", attempt=1, state=adopted["scheduler_state"], submitted=True,
                scheduler_accepted=True)
    matrix = server.invoke_mcp_tool("compute", "chem_compute_campaign_evidence_matrix", tools, {
        "tasks": [sent, dict(sent), dict(system_id="preview", attempt=1, state="PLANNED", submitted=False),
                  dict(system_id="unconfirmed", attempt=1, state="UNKNOWN", submitted=True, scheduler_accepted=None)],
        "efficiency": {"closed": True},
    }, execution_mode="assist")
    assert matrix["call_status"] == "ok", matrix.get("error")
    report = matrix["payload"]["efficiency"]
    received = report["first_scheduler_acceptance"]
    assert (received["n"], received["yes"], received["pending"], received["final_rate"]) == (2, 1, 1, None)
    assert report["first_scientific_acceptance"]["pending"] == 2 and report["unique_valid"] == 0
