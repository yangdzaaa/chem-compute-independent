"""Offline task selection and verified retry with the original collection scope."""
import hashlib
from pathlib import Path

import pytest
from chem_compute_ops.project_task_store import latest_task, save_task_event

from chem_compute_ops import project_execution

pytest_plugins = ["test_project_execution_flow"]


def test_mixed_results_select_failed_partial_and_conflicting_then_retry_only_missing(project, monkeypatch):
    server, base, _ = project
    tools = server.build_tools("compute")
    root = base["project_root"]
    keys = ["failure", "absent", "good", "pending", "conflict", "live"]
    findings = ["partial_collection", "scheduler_failed", "reconcile"]

    def select(**kw):
        query = dict(project_root=root, view="results", task_ids=keys, fields=["review", "next_call"],
                     review_filter={"findings": findings})
        response = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                          dict(query, **kw), execution_mode="assist")
        assert response["call_status"] == "ok"
        return response["payload"]

    contexts = {}
    for idx, name in enumerate(keys):
        if name == "absent":
            continue
        args = contexts[name] = dict(base, task_id=name, workdir=str(Path(root) / name),
                                     remote_workdir=base["remote_root"] + "/" + name)
        Path(args["workdir"]).mkdir()
        state = {"failure": "failed", "live": "running"}.get(name, "completed")
        save_task_event(args, action="status", result={
            "status": state, "job_id": str(200 + idx), "scheduler_terminal_confirmed": state != "running",
        })
    for name in ("failure", "good"):
        save_task_event(contexts[name], action="collect", result={
            "status": "collected", "output_origin": "collected",
            "output_identity": {"OUTCAR": {"sha256": "f" * 64, "bytes": 100}},
        })
    good = latest_task(contexts["good"])["event_id"]
    save_task_event(contexts["conflict"], action="reconcile", result={
        "status": "observed", "job_ids": ["204"], "scheduler_terminal_confirmed": False,
        "scheduler_exit_conflicts": {"204": {"reason": "completed_exit_not_zero", "exit_code": "0:9"}},
    })
    args = contexts["pending"]
    payload = {"OUTCAR": b"diagnostic", "CONTCAR": b"geometry"}
    transfers = []

    def transfer(**kw):
        files = [Path(path) for path in kw["expected_outputs"]]
        transfers.append([path.name for path in files])
        for path in files:
            if path.name == "CONTCAR" and len(transfers) == 1:
                continue
            path.write_bytes(payload[path.name])
        return {"status": "completed", "exit_code": 0}

    def manifest(_, names, *unused, **kwargs):
        return {k: (hashlib.sha256(payload[k]).hexdigest(), len(payload[k])) for k in names}

    runtime = project_execution.ProjectExecutionRuntime(executor=lambda **kw: pytest.fail("remote"), transfer=transfer)
    monkeypatch.setattr(runtime, "_manifest", manifest)
    monkeypatch.setattr(runtime, "observe", lambda *_: {"scheduler_terminal_confirmed": True})
    monkeypatch.setattr(project_execution, "local_command_path", lambda _: "offline")

    def collect(names):
        receipt = runtime.collect(dict(args, execute=True), names)
        save_task_event(args, action="collect", result=receipt)
        return receipt

    assert collect(list(payload))["status"] == "partial"
    assert collect(["OUTCAR"])["status"] == "collected"
    # Reopen without known task IDs. A result-event window alone would miss
    # interrupted jobs with no collection or analysis event.
    save_task_event(contexts["live"], action="status", result={
        "job_ids": ["205"], "status": "unknown", "blockers": ["remote_unreachable"],
    })
    question = "我只想把上周那批断掉的作业接着做\uff0c哪些已经有结果\uff0c不需要重算\uff1f"
    catalog = server.chem_compute_list_tools(dict(server="compute", query=question, detail="index"))
    lookup, = [row["name"] for row in catalog["tools"] if "view=results" in row["description"]]
    query = dict(project_root=root, view="results", limit=2, fields=["review", "next_call"])
    cards = {}
    while True:
        response = server.invoke_mcp_tool("compute", lookup, tools, query, execution_mode="assist")
        assert response["call_status"] == "ok"
        batch = response["payload"]
        for row in batch["tasks"]:
            assert row["task_id"] not in cards
            cards[row["task_id"]] = row
        if not batch["has_more"]:
            break
        query["cursor"] = batch["next_cursor"]
    assert cards["good"]["next_action"] == "analyze"
    assert cards["live"]["blockers"] == ["remote_unreachable"]
    assert cards["live"]["next_action"] == "monitor"
    assert cards["pending"]["next_action"] == "collect"
    assert cards["conflict"]["next_action"] == "reconcile"
    assert "scheduler_failed" in cards["failure"]["review"]["findings"]
    assert len(transfers) == 1

    page = select()
    assert page["missing_task_ids"] == ["absent"]
    assert page["selection"]["task_ids"] == ["failure", "pending", "conflict"]
    failed, pending, conflict = page["tasks"]
    assert failed["stage"] == "collected" and failed["scheduler_failure_stage"] == "failed"
    assert conflict["next_action"] == "reconcile"
    assert conflict["next_call"]["tool"] == "chem_compute_project_reconcile"
    assert conflict["next_call"]["arguments"]["task_id"] == "conflict"
    assert "next_call" not in pending
    scope = pending["review"]["collection"]
    assert scope["without_recorded_identity"] == ["CONTCAR"]
    assert scope["expected_names"] == sorted(payload)
    assert select(if_task_version=page["task_version"])["not_modified"]
    save_task_event(contexts["failure"], action="status", result={
        "status": "completed", "job_id": "200", "scheduler_terminal_confirmed": True,
    })
    updated = select(if_task_version=page["task_version"])
    assert updated["selection"]["task_ids"] == ["pending", "conflict"]
    assert collect(scope["expected_names"])["transfer_summary"]["reused_files"] == 1
    assert transfers == [["OUTCAR", "CONTCAR"], ["CONTCAR"]]
    assert select()["selection"]["task_ids"] == ["conflict"]
    assert latest_task(contexts["good"])["event_id"] == good


def test_native_projection_agrees_with_mcp_without_rejoining_latest_job(project, monkeypatch):
    from chem_compute_ops.project_application import ProjectApplication

    server, args, _ = project
    tools = server.build_tools("compute")
    root = args["project_root"]
    app = ProjectApplication(root, executor=lambda **kw: pytest.fail("remote"))
    ref = save_task_event(args, action="status", result={
        "status": "completed", "scheduler_terminal_confirmed": True, "job_id": "123",
    })
    save_task_event(args, action="status", result={
        "status": "running", "scheduler_terminal_confirmed": False, "job_id": "124",
        "scheduler_identity": {"job_id": "124"},
        "logs": [{"name": "fixture", "status": "observed", "text": "later-task" * 1024}],
    })
    current = app.call("tasks", {"view": "summary"})["tasks"][0]
    assert current["job_id"] == "124" and "cancel" in current["available_actions"]

    def compare(**query):
        response = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                          dict(query, project_root=root), execution_mode="assist")
        assert response["call_status"] == "ok"
        native = app.call("tasks", query)
        assert native == response["payload"]
        return native

    monkeypatch.setattr(app, "task", lambda *_: pytest.fail("redundant latest-task lookup"))
    for view in ("summary", "results", "full"):
        old = compare(view=view, record_ref=ref)["task"]
        assert old["job_ids"] == ["123"] and "available_actions" not in old
        if view != "full":
            assert old["stage"] == "completed"
            assert old["next_call"]["tool"] == "chem_compute_project_tasks"
    for view in ("summary", "results"):
        query = dict(view=view, task_ids=[args["task_id"]], fields=["stage"])
        first = compare(**query)
        row = first["tasks"][0]
        assert row["job_ids"] == ["124"] and row["stage"] == "running"
        assert "logs" not in row and "missing_fields" not in row
        assert compare(**query, if_task_version=first["task_version"])["not_modified"]


def test_submission_window_keeps_current_cards_and_distinguishes_queue_and_results(project, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from chem_compute_ops import project_task_events

    server, base, _ = project
    tools = server.build_tools("compute")
    root = base["project_root"]
    window = dict(start="2035-06-04T00:00:00+08:00", end="2035-06-11T00:00:00+08:00")
    start, end = (int(datetime.fromisoformat(s).timestamp()) * 10**9 for s in window.values())
    monkeypatch.setattr(project_task_events, "time", SimpleNamespace(time_ns=lambda: now))

    def tasks(**kw):
        result = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                        dict(project_root=root, **kw), execution_mode="assist")
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    for i, name in enumerate(("older", "uncollected", "offline", "another", "undated", "later")):
        args = dict(base, task_id=name, remote_workdir=base["remote_root"] + "/" + name)
        job = str(401 + i)
        now = {"older": start - 10**12, "uncollected": start, "later": end}.get(name, start + 60 * 10**9)
        # Receipt at local midnight, but scheduler SubmitTime one second earlier.
        submitted = {"older": "2035-06-03T15:43:19", "uncollected": "2035-06-03T15:59:59",
                     "later": "2035-06-10T15:59:59"}.get(name, "2035-06-03T16:01:00")
        if name == "undated":
            save_task_event(args, action="status", result=dict(status="running", job_id=job))
        else:
            save_task_event(args, action="submit", result=dict(
                status="submitted", job_id=job,
                scheduler_identity=dict(job_id=job, submit_time=submitted, submit_time_clock="UTC"),
            ))
        if name == "older":
            now = start + 10
            save_task_event(args, action="collect", result=dict(status="collected"))
            save_task_event(args, action="analyze", result=dict(status="ok"))
        now = end + 1000
        assert tasks(task_id=name, view="annotate", note="batch",
                     labels={"batch_id": "B" if name == "another" else "A"})["status"] == "recorded"
        if name == "offline":
            save_task_event(args, action="status", result=dict(status="unknown", job_ids=[job],
                                                               blockers=["remote_unreachable"]))
        if name == "uncollected":
            save_task_event(args, action="status", result=dict(status="completed", job_ids=[job],
                                                               scheduler_terminal_confirmed=True))

    def selected(clock):
        query = dict(view="results", limit=2, fields=["review", "next_call"],
                     review_filter={"labels": {"batch_id": ["A"]}, "submission_window": dict(window, clock=clock)})
        cards, missing = {}, []
        while True:
            page = tasks(**query)
            assert page["status"] == "ok", page
            missing.extend(page["selection"]["unverified_submission_time_task_ids"])
            for row in page["tasks"]:
                assert row["task_id"] not in cards
                cards[row["task_id"]] = row
            if not page["has_more"]:
                break
            query["cursor"] = page["next_cursor"]
        assert missing == ["undated"]
        return cards

    received = selected("first_submit_record")
    assert set(received) == {"uncollected", "offline"}
    assert received["uncollected"]["review"]["submission_time_ns"] == start
    assert received["uncollected"]["next_action"] == "collect"
    assert received["offline"]["next_action"] == "monitor"
    assert received["offline"]["blockers"] == ["remote_unreachable"]
    assert set(selected("scheduler_submit")) == {"offline", "later"}
    events = tasks(view="results", result_window=window)["tasks"]
    assert [event["last_action"] for event in events] == ["analyze", "collect"]
    assert all(event["task_id"] == "older" and event["historical"] for event in events)
    invalid = dict(window, clock="scheduler_submit", end=window["start"])
    assert tasks(view="results", review_filter={"submission_window": invalid})["status"] == "blocked"


def test_history_pages_reopen_week_boundary_failures_before_requeue_and_collection(project, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from chem_compute_ops import project_task_events

    server, base, _ = project
    tools = server.build_tools("compute")
    start, end = (int(datetime.fromisoformat(s).timestamp()) * 10**9
                  for s in ("2035-06-04T00:00:00+08:00", "2035-06-11T00:00:00+08:00"))
    monkeypatch.setattr(project_task_events, "time", SimpleNamespace(time_ns=lambda: now))

    def history(task, **kwargs):
        args = dict(project_root=base["project_root"], task_id=task, view="history", limit=100, **kwargs)
        result = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, args, execution_mode="assist")
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    for task, stamp in (("outside", end), ("received", end - 1), ("requeued", start)):
        args = dict(base, task_id=task, remote_workdir=base["remote_root"] + "/" + task)
        job = {"outside": "101", "received": "102", "requeued": "103"}[task]
        now = start - 1
        save_task_event(args, action="submit", result=dict(status="submitted", job_id=job))
        now = stamp
        save_task_event(args, action="status", result=dict(
            status="failed", job_ids=[job], scheduler_terminal_confirmed=True, scheduler_states=["FAILED"],
        ))
        now = end + 1
        if task == "received":
            save_task_event(args, action="collect", result=dict(
                status="collected", output_origin="collected", output_identity={"OUTCAR": dict(sha256="f"*64, bytes=10)},
            ))
        elif task == "requeued":
            submit = "2035-06-11T01:00:00"
            save_task_event(args, action="reconcile", result=dict(
                status="observed", job_ids=[job], scheduler_terminal_confirmed=False,
                scheduler_identity=dict(job_id=job, submit_time=submit, restarts="1"),
                verified_requeue_submit_times={job: submit},
            ))
            for _ in range(100):
                save_task_event(args, action="monitor", result=dict(status="running", job_ids=[job]))

    def failures(events):
        return [e for e in events if e["status"] == "failed" and start <= e["recorded_at_ns"] < end]

    recent = history("requeued")
    assert recent["total"] == 103 and not failures(recent["events"])
    assert recent["has_more"] and len(recent["events"]) == 100
    tools = server.build_tools("compute")
    cursor = recent["next_cursor"]
    older = history("requeued", cursor=cursor)
    assert not older["has_more"] and older["next_cursor"] is None
    events = older["events"] + recent["events"]
    assert len({e["event_id"] for e in events}) == len(events) == recent["total"]
    assert [e["action"] for e in failures(events)] == ["status"]
    assert events[2]["action"] == "reconcile" and events[-1]["status"] == "running"
    received = history("received")["events"]
    assert len(failures(received)) == 1 and received[-1]["action"] == "collect"
    assert not failures(history("outside")["events"])
    assert history("received", cursor=cursor)["status"] == "blocked"
    save_task_event(args, action="monitor", result=dict(status="completed", job_ids=[job]))
    assert history("requeued", cursor=cursor)["status"] == "blocked"
