from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
from chem_compute_ops.workbench_monitor import _legacy_worker_is_live, observe_projects
from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService


def test_workbench_follows_task_cursors_and_marks_truncated_results():
    from chem_compute_ops.workbench_service import list_project_tasks

    def call(project, action, args):
        assert action == "tasks" and args["limit"] == 100
        start = int(args.get("cursor", "0"))
        end = min(start + 100, 1079)
        return dict(status="ok", total=1079, has_more=end < 1079,
                    next_cursor=str(end) if end < 1079 else None,
                    tasks=[{"task_id": str(i)} for i in range(start, end)])

    result = list_project_tasks(SimpleNamespace(call=call), None)
    assert [t["task_id"] for t in result["tasks"]] == list(map(str, range(1079)))
    assert not result["has_more"] and result["next_cursor"] is None
    for token in (None, "stuck"):
        page = dict(status="ok", total=2, tasks=[{"task_id": "x"}],
                    has_more=True, next_cursor=token)
        result = list_project_tasks(SimpleNamespace(call=lambda *args, page=page: page), None)
        assert result["status"] == "partial" and result["has_more"]
        assert result["tasks"] == [{"task_id": "x"}]


def test_known_jobs_round_robin_reuse_and_deadline_do_not_submit(tmp_path):
    class Application:
        def __init__(self):
            self.observed = []

        def call(self, action, arguments):
            if action == "tasks":
                return {
                    "tasks": [
                        {"task_id": f"t{i}", "job_ids": [str(i)], "status": "running"}
                        for i in range(20)
                    ]
                    + [
                        {"task_id": "no-job"},
                        {
                            "task_id": "legacy",
                            "job_ids": ["999"],
                            "status": "running",
                            "background_monitor": {
                                "monitor_id": "legacy.monitor",
                                "status": "registered",
                            },
                        },
                    ]
                }
            assert action == "status"
            self.observed.append(arguments["task_id"])
            return {"status": "ok", "scheduler_state": "RUNNING"}

    project_root = tmp_path / "project"
    project_root.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    backend = SqliteDurableStateStore(database_path=evidence / "authority.sqlite3")
    application = Application()
    files = ProjectFileStore(project_root, evidence, durable_store=backend)
    project = WorkbenchProject(project_root, files, application)
    service = WorkbenchService(
        [project],
        stores={project.id: backend},
        evidence_root=evidence,
        static_root=project_root,
        monitor_seconds=30,
    )
    observe_projects(service)
    assert len(application.observed) == 16
    observe_projects(service)
    assert len(application.observed) == 21
    assert set(application.observed) == {f"t{i}" for i in range(20)} | {"legacy"}
    deferred = backend.read(
        DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":legacy")
    )
    assert deferred.payload["status"] == "observing"
    # Another service instance shares the existing receipt and does not double SSH traffic.
    service2 = WorkbenchService(
        [project], stores={project.id: backend}, evidence_root=evidence, static_root=project_root
    )
    observe_projects(service2)
    assert len(application.observed) == 21
    key = DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":t0")
    previous = backend.read(key)
    backend.compare_and_set(
        DurableStateWriteRequest(
            key=key,
            schema_ref=previous.schema_ref,
            expected_revision=previous.revision,
            payload={
                **previous.payload,
                "next_poll_at": datetime.now(UTC).isoformat(),
                "deadline": (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
            },
            recorded_at=datetime.now(UTC),
        )
    )
    service._monitor_offset = 0
    observe_projects(service)
    assert backend.read(key).payload["status"] == "paused_deadline"
    assert len(application.observed) == 21
    service.close()
    service2.close()


def test_monitor_polls_bound_local_and_skips_terminal_runs_without_claiming_uncertain_success(tmp_path):
    calls = []

    def call(action, arguments):
        if action == "tasks":
            return {"tasks": [
                {"task_id": "active", "backend": "local", "local_run_id": "r1", "stage": "submitted"},
                {"task_id": "ended", "backend": "local", "local_run_id": "r2", "local_terminal_confirmed": True},
                {"task_id": "not-bound", "backend": "local", "stage": "submitted"},
                {"task_id": "timed-out", "job_ids": ["45"], "stage": "timeout",
                 "scheduler_terminal_confirmed": True},
                {"task_id": "failed-job", "job_ids": ["46"], "stage": "running"},
            ]}
        assert action == "status"
        calls.append(arguments["task_id"])
        if arguments["task_id"] == "failed-job":
            return {"status": "failed", "scheduler_terminal_confirmed": True}
        return {"status": "uncertain", "submission_uncertain": True, "blockers": ["missing_receipt"]}

    root, evidence = tmp_path / "project", tmp_path / "evidence"
    root.mkdir()
    evidence.mkdir()
    store = SqliteDurableStateStore(database_path=evidence / "test.sqlite3")
    project = WorkbenchProject(root, ProjectFileStore(root, evidence, durable_store=store),
                               SimpleNamespace(call=call))
    service = WorkbenchService([project], stores={project.id: store}, evidence_root=evidence, static_root=root)
    observe_projects(service)
    assert calls == ["active", "failed-job"]
    rows = service.operations[project.id].monitor_records(calls)
    uncertain = rows["active"].payload
    assert uncertain["stale"] and uncertain["failures"] == 1 and uncertain["error"] == ["missing_receipt"]
    assert "last_success_at" not in uncertain
    assert rows["failed-job"].payload["last_success_at"]
    assert not rows["failed-job"].payload["stale"]
    service.close()


def test_only_fresh_heartbeat_and_live_pid_defer_to_existing_worker(tmp_path):
    project = SimpleNamespace(application=SimpleNamespace(
        authority_context={"evidence_root": str(tmp_path)}))
    monitor_id = "legacy.monitor"
    directory = tmp_path / "background-monitors" / monitor_id
    directory.mkdir(parents=True)
    assert not _legacy_worker_is_live(project, monitor_id)
    heartbeat = {"monitor_id": monitor_id, "pid": os.getpid(),
                 "heartbeat_at": datetime.now(UTC).isoformat()}
    path = directory / "heartbeat.json"
    path.write_text(json.dumps(heartbeat))
    assert _legacy_worker_is_live(project, monitor_id)
    heartbeat["heartbeat_at"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    path.write_text(json.dumps(heartbeat))
    assert not _legacy_worker_is_live(project, monitor_id)


def test_background_polling_uses_same_mixed_project_scope_as_reopened_list(tmp_path):
    tasks = {
        "array": {"task_id": "array", "job_ids": ["123_4"], "context": {"engine": "vasp", "target": "alpha"}},
        "other": {"task_id": "other", "job_ids": ["134"], "context": {"engine": "orca", "target": "beta"}},
    }
    calls = []

    def call(action, arguments):
        if action == "tasks":
            engine = arguments.get("engine")
            return {"tasks": [task for task in tasks.values() if not engine or task["context"]["engine"] == engine]}
        assert action == "status"
        calls.append((arguments["task_id"], arguments["engine"], arguments["target"]))
        return {"status": "running", "scheduler_terminal_confirmed": False}

    root, evidence = tmp_path / "project", tmp_path / "evidence"
    root.mkdir()
    evidence.mkdir()
    store = SqliteDurableStateStore(database_path=evidence / "test.sqlite3")
    project = WorkbenchProject(root, ProjectFileStore(root, evidence, durable_store=store),
                               SimpleNamespace(call=call, task=tasks.get), defaults={"engine": "orca", "target": "beta"})
    service = WorkbenchService([project], stores={project.id: store}, evidence_root=evidence, static_root=root)
    try:
        assert len(service.call(project, "tasks", {"view": "full"})["tasks"]) == 2
        assert service.call(project, "tasks", {"engine": "vasp"})["tasks"] == [tasks["array"]]
        observe_projects(service)
        assert calls == [("array", "vasp", "alpha"), ("other", "orca", "beta")]
    finally:
        service.close()


def test_reopen_skips_offline_backoff_before_spending_monitor_slots(tmp_path):
    root, evidence = tmp_path / "project", tmp_path / "evidence"
    root.mkdir()
    evidence.mkdir()
    store = SqliteDurableStateStore(database_path=evidence / "test.sqlite3")
    tasks = {f"offline{i:02}": {"task_id": f"offline{i:02}", "job_ids": [str(100 + i)]} for i in range(16)}
    calls = []

    def call(action, arguments):
        if action == "tasks":
            return {"tasks": list(tasks.values())}
        assert action == "status"
        name = arguments["task_id"]
        calls.append(name)
        if name.startswith("offline"):
            return {"status": "unknown", "blockers": ["ssh_timeout"]}
        return {"status": "running", "scheduler_terminal_confirmed": False}

    project = WorkbenchProject(root, ProjectFileStore(root, evidence, durable_store=store),
                               SimpleNamespace(call=call, task=tasks.get))

    def restart():
        service = WorkbenchService([project], stores={project.id: store}, evidence_root=evidence,
                                   static_root=root, monitor_seconds=120)
        try:
            observe_projects(service)
            return service.operations[project.id].monitor_records(list(tasks))
        finally:
            service.close()

    records = restart()
    assert calls == list(tasks)
    assert all(r.payload["stale"] and r.payload["failures"] == 1 for r in records.values())
    calls.clear()
    tasks["ready"] = {"task_id": "ready", "job_ids": ["300_1", "300_2"], "stage": "running"}
    tasks["saved"] = {"task_id": "saved", "job_ids": ["400"], "stage": "collected"}
    reopened = restart()
    assert calls == ["ready"]
    assert all(reopened[name].revision == record.revision for name, record in records.items())
    calls.clear()
    restart()
    assert calls == []
    # The same task ID with a replacement allocation must not inherit the old delay.
    tasks["offline00"]["job_ids"] = ["501"]
    restart()
    assert calls == ["offline00"]
