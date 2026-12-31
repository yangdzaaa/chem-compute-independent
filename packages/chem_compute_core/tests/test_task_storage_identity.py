"""Correctly checksummed payloads must also belong to the selected task."""

import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from chem_compute_core.durable_state import DurableStateWriteRequest
from test_database_task_records import database_project as database_project

pytest_plugins = ["test_project_execution_flow"]


def _replace(tasks, args, *, payload=None, history_payload=None):
    backend = tasks._task_authority_store(args)
    key = tasks._task_authority_key(args)
    current = backend.read(key)
    result = backend.compare_and_set(
        DurableStateWriteRequest(
            key=key, expected_revision=current.revision,
            schema_ref=current.schema_ref, recorded_at=current.recorded_at,
            payload=payload or {**current.payload, "observation": "advanced"},
        ),
        history_payload=history_payload,
    )
    assert result.status.value == "updated"
    return current.payload


@pytest.mark.parametrize("field", [
    "task_id", "event_id", "recorded_at_ns", "project_root_sha256", "action", "status",
])
def test_wrong_full_record_fails_all_current_views(database_project, field):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "55"})
    old = tasks.read_task_authority(args)["payload"]
    edited = deepcopy(old)
    edited["record"][field] = {
        "task_id": "another-task", "event_id": "f" * 32,
        "recorded_at_ns": 1, "project_root_sha256": "a" * 64,
        "action": "collect", "status": "completed",
    }[field]
    _replace(tasks, args, payload=edited)
    for read in (
        tasks.latest_task, tasks.read_task_authority, tasks.read_task_authority_scope,
        tasks.read_task_authority_page, tasks.selected_latest_tasks,
    ):
        with pytest.raises(ValueError, match="task_authority_event_identity_invalid"):
            read({**args, "task_ids": [args["task_id"]]})
    _replace(tasks, args, payload=old)
    assert tasks.latest_task(args)["job_ids"] == ["55"]


def test_misaddressed_task_write_cannot_replace_current(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "33"})
    old = tasks.latest_task(args)
    with pytest.raises(ValueError, match="task_authority_event_identity_invalid"):
        tasks._persist_task_authority(args, {**old, "task_id": "other-task"})
    assert tasks.latest_task(args) == old


def test_missing_legacy_predecessor_does_not_recurse(database_project, monkeypatch):
    from chem_compute_ops.task_record_storage import task_event

    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    current = tasks.latest_task(args)
    old_id = "f" * 32
    ref = f"chem-task://{current['project_root_sha256']}/{current['task_id']}/{old_id}"
    _replace(tasks, args, history_payload=task_event(current, {**current, "event_id": old_id}))
    backend = tasks._task_authority_store(args)
    read_history = backend.read_history
    calls = []

    def only_delta(key):
        calls.append(key)
        assert len(calls) == 1
        return read_history(key)[-1:]

    monkeypatch.setattr(type(backend), "read_history", lambda self, key: only_delta(key))
    with pytest.raises(ValueError, match="task_record_missing"):
        tasks.read_task_record(ref, args)
    assert len(calls) == 1


@pytest.mark.parametrize("drift", ["previous", "action", "status", "project", "clock", "event_id"])
def test_replayed_event_requires_the_same_predecessor_and_snapshot(database_project, drift):
    from chem_compute_ops.task_record_storage import task_event

    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    current = tasks.latest_task(args)
    new_id = "d" * 32
    updated = {**current, "event_id": new_id, "recorded_at_ns": current["recorded_at_ns"] + 1}
    if drift == "project":
        updated["project_root_sha256"] = "e" * 64
    if drift == "clock":
        updated["recorded_at_ns"] -= 2
    event = task_event(updated, current)
    if drift == "previous":
        event["previous_event_id"] = "e" * 32
    elif drift in ("action", "status"):
        event[drift] = "unrelated"
    elif drift == "event_id":
        event["event_id"] = "f" * 32
    _replace(tasks, args, history_payload=event)
    ref = f"chem-task://{current['project_root_sha256']}/{current['task_id']}/{new_id}"
    with pytest.raises(ValueError, match="task_authority_event_identity_invalid"):
        tasks.read_task_record(ref, args)
    assert tasks.latest_task(args)["event_id"] == current["event_id"]


def test_aimd_binding_on_cold_project_is_read_only(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    selected = {**args, "aimd_run_id": "aimd.one"}
    assert tasks.aimd_task_binding(selected) is None
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    payload = deepcopy(tasks.read_task_authority(args)["payload"])
    payload["record"]["context"]["aimd_run_id"] = selected["aimd_run_id"]
    _replace(tasks, args, payload=payload)
    assert tasks.aimd_task_binding(selected) == args["task_id"]
    assert tasks.aimd_task_binding({**selected, "aimd_run_id": "other"}) is None


def test_compact_recovery_rejects_inconsistent_or_missing_event(database_project):
    from chem_compute_ops.task_record_storage import task_event

    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    payload = tasks.read_task_authority(args)["payload"]
    previous = payload.pop("record")
    event_id = "d" * 32
    timestamp = previous["recorded_at_ns"] + 1
    compact = {**payload, "event_id": event_id, "event_recorded_at_ns": timestamp}
    _replace(tasks, args, payload=compact)
    with pytest.raises(ValueError, match="event_missing"):
        tasks.latest_task(args)
    updated = {**previous, "event_id": event_id, "recorded_at_ns": timestamp}
    delta = task_event(updated, previous)
    delta["action"] = "analyze"
    _replace(tasks, args, payload={**compact, "next": True}, history_payload=delta)
    with pytest.raises(ValueError, match="event_identity_invalid"):
        tasks.latest_task(args)


def test_reference_to_unknown_event_does_not_return_latest_task(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    current = tasks.latest_task(args)
    reference = f"chem-task://{current['project_root_sha256']}/{args['task_id']}/{'d' * 32}"
    with pytest.raises(ValueError, match="task_record_missing"):
        tasks.read_task_record(reference, args)


def test_unindexed_legacy_file_cannot_bind_another_task_or_event(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    directory, root = tasks.task_directory(args)
    directory.mkdir(parents=True)
    event = {"project_root": str(root), "task_id": args["task_id"], "event_id": "a" * 32,
             "recorded_at_ns": 3, "job_ids": ["5"], "action": "status", "status": "running"}
    path = directory / f"{3:020d}-{'a' * 32}.json"
    for changed in ({"task_id": "other"}, {"recorded_at_ns": 4},
                    {"event_id": "b" * 32}, {"project_root_sha256": "c" * 64}):
        path.write_text(json.dumps({**event, **changed}))
        with pytest.raises(ValueError, match="event_identity_invalid"):
            tasks.latest_task(args)
    path.write_text(json.dumps({**event, "authority_schema": "v1"}))
    with pytest.raises(ValueError, match="write_incomplete"):
        tasks.latest_task(args)
    path.write_text(json.dumps(event))
    assert tasks.latest_task(args)["job_ids"] == ["5"]


def test_legacy_authority_rechecks_archived_bytes_and_task_scope(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    payload = tasks.read_task_authority(args)["payload"]
    original = payload.pop("record")
    directory, _ = tasks.task_directory(args)
    directory.mkdir(parents=True, exist_ok=True)
    event = {**original, "event_id": "b" * 32, "recorded_at_ns": 5, "authority_schema": "v1"}
    path = directory / f"{5:020d}-{'b' * 32}.json"
    path.write_text(json.dumps(event))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    compact = dict(payload, event_id="b" * 32, event_recorded_at_ns=5, event_sha256=digest)
    for changed, reason in (
        ({"event_sha256": "bad"}, "integrity"), ({"event_sha256": ""}, "integrity"),
        ({"event_sha256": "0" * 64}, "integrity"), ({"event_id": "bad"}, "identity_invalid"),
        ({"event_recorded_at_ns": True}, "identity_invalid"), ({"action": "collect"}, "identity_invalid"),
    ):
        _replace(tasks, args, payload={**compact, **changed})
        with pytest.raises(ValueError, match=reason):
            tasks.latest_task(args)
    _replace(tasks, args, payload=compact)
    assert tasks.latest_task(args)["event_id"] == event["event_id"]
    assert tasks.read_task_record(str(path), args) == event
    path.write_text("[]")
    with pytest.raises(ValueError, match="task_record_invalid"):
        tasks.read_task_record(str(path), args)
    path.write_text(json.dumps({**event, "project_root": str(directory)}))
    with pytest.raises(ValueError, match="task_record_project_mismatch"):
        tasks.read_task_record(str(path), args)


def test_selected_task_ids_must_not_fall_back_to_the_context_task(database_project):
    from chem_compute_ops import project_task_store as tasks

    _, args, _ = database_project
    tasks.save_task_event(args, action="status", result={"status": "running", "job_id": "44"})
    for invalid in ([""], [None], [4], ["../other"], [], ["x"] * 101):
        with pytest.raises(ValueError, match=r"task_ids?_invalid"):
            tasks.selected_latest_tasks({**args, "task_ids": invalid})
    for cursor in ("x" * 2049, 4):
        with pytest.raises(ValueError, match="task_cursor_invalid"):
            tasks.read_task_authority_page({**args, "cursor": cursor})


def test_workbench_reopens_worker_storage_and_respects_stop_after_two_days(database_project, monkeypatch):
    import monitor_storage
    from chem_compute_core.durable_state import DurableStateKey
    from test_storage_recovery_mcp import _workbench

    from chem_compute_ops import project_task_store as tasks
    from chem_compute_ops import workbench_monitor as observer

    _, args, _ = database_project
    root = Path(args["project_root"])
    registration = {"monitor_id": "m1", "status": "registered"}
    tasks.save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "41", "background_monitor": registration,
    })
    original = tasks.latest_task(args)
    issued = datetime.now(UTC)
    advance = timedelta()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return issued.astimezone(tz) + advance

    monkeypatch.setattr(observer, "datetime", Clock)
    monkeypatch.setattr("chem_compute_ops.workbench_service.datetime", Clock)
    observed = []
    for days in [0, 2, 3]:
        advance = timedelta(days=days)
        project, service = _workbench(root)
        try:
            app = project.application
            directory = Path(app.authority_context["evidence_root"]) / "background-monitors/m1"
            if days == 0:
                directory.mkdir(parents=True)
                monitor_storage.write(directory, "state.json", {
                    "schema_version": "chem.compute.background-monitor.v1", "project_root": str(root),
                    "settings": {"target": args["target"], "monitor_kind": "vasp",
                                 "workdirs": [args["remote_workdir"]], "job_ids": ["41"]},
                    "monitor_id": "m1", "status": "monitoring", "settings_revision": 1,
                    "last_sampled_at": issued.isoformat(),
                    "deadline": (issued + timedelta(days=4)).timestamp(),
                    "last_summary": {"observed_at": issued.isoformat(), "status": "completed",
                                     "scientific_progress": [{
                        "workdir": args["remote_workdir"], "job_id": "41", "max_force_ev_per_ang": 0.42,
                        "max_force_atom_1based": 1, "active_max_force_atom_1based": 2,
                        "latest_force_block_complete": True,
                        "active_max_force_ev_per_ang": 0.019, "force_threshold_ev_per_ang": 0.02,
                        "force_to_threshold_ratio": 0.95, "force_criterion_status": "below_threshold",
                    }]},
                })
            elif days == 3:
                monitor_storage.write(directory, "settings.json", {"revision": 1, "stop_requested": True})
            assert not (directory / "state.json").exists()
            native_call = app.call

            def local_only(action, arguments, native=native_call):
                if action == "tasks":
                    return native(action, arguments)
                assert action == "status"
                observed.append(arguments["task_id"])
                return {"status": "running"}

            monkeypatch.setattr(app, "call", local_only)
            observer.observe_projects(service)
            row, = service.task_overview()["tasks"]
            listed, = service.call(project, "tasks", {"view": "full"})["tasks"]
            detail = service.call(project, "tasks", {"view": "full", "task_id": args["task_id"]})["task"]
            force = row["scientific_progress"]
            assert listed["scientific_progress"] == detail["scientific_progress"] == force
            assert force["active_max_force_ev_per_ang"] == 0.019
            assert force["active_max_force_atom_1based"] == 2
            assert force["stale"] is bool(days)
            assert force["force_criterion_status"] == ("unknown" if days else "below_threshold")
            assert force["sampled_at"] == issued.isoformat()
            assert not row["scientific_qualification_passed"]
            assert app.task(args["task_id"]) == original
            monitor = app.durable_store.read(DurableStateKey(
                scope="workbench_monitor", entity_id=project.id + ":" + args["task_id"],
            ))
            assert monitor.revision == (1 if days == 0 else 2)
            assert monitor.payload["run"] == {"job_ids": ["41"], "target": args["target"]}
            assert monitor.payload["started_at"] == issued.isoformat()
        finally:
            service.close()
    assert observed == [args["task_id"], args["task_id"]]


def test_selected_task_page_resolves_shared_roots_once_but_rechecks_every_path(project, monkeypatch):
    from chem_compute_ops import project_task_store as tasks

    server, args, evidence = project
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    ids = [f"case-{i}" for i in range(65)]
    for key, state in [(ids[0], "completed"), (ids[-1], "failed")]:
        tasks.save_task_event(dict(args, task_id=key), action="status", result={"status": state})
    resolve = tasks.configured_authorization_context
    roots = []

    def counted(*a, **kwargs):
        result = resolve(*a, **kwargs)
        roots.append(result["evidence_root"])
        return result

    monkeypatch.setattr(tasks, "configured_authorization_context", counted)
    query = server.build_tools("compute")["chem_compute_project_tasks"].handler
    params = {"project_root": args["project_root"], "view": "results"}
    single = query(dict(params, task_ids=ids[:1]))
    single_roots = roots.copy()
    roots.clear()
    batch = query(dict(params, task_ids=ids))
    assert roots == single_roots and roots
    assert batch["tasks"][0] == single["tasks"][0]
    assert batch["missing_task_ids"] == ids[1:-1]
    assert batch["tasks"][-1]["task_id"] == ids[-1] and batch["tasks"][-1]["last_status"] == "failed"

    other = evidence.parent / "second"
    other.mkdir()
    with monkeypatch.context() as switch:
        switch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(other))
        assert query(dict(params, task_ids=ids))["missing_task_ids"] == ids
    # Even a directory with no matching database row must be checked on every read.
    directory, _ = tasks.task_directory(args, task_id=ids[-2])
    try:
        directory.symlink_to(other, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    assert query(dict(params, task_ids=ids))["blockers"] == ["authorization_ticket_path_reparse_forbidden"]
