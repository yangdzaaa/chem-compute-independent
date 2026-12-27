"""Correctly checksummed payloads must also belong to the selected task."""

from copy import deepcopy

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
